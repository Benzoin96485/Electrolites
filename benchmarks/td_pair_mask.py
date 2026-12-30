"""First-principles checks for singles pair masks and rectangular doubles sums."""
import argparse
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
from pyscf import gto

from benchmarks.td_df_control import AUX, JFIT, JKFIT, NH2, WATER, explicit
from benchmarks.td_window_fci import determinants
from electrolites import cis_d, dh_td
from electrolites._population import array_module, host


PARENTS = {'conventional': {}, 'ri-j': dict(jfit=JFIT), 'ri-jk': dict(jkfit=JKFIT)}


def selection(spin):
    """Lists in nonsorted absolute MO order and local nonrectangular masks."""
    if not spin:
        return dict(occupied=[4, 2, 1], virtual=[5, 9, 8, 7, 10],
                    pair_mask=np.array([[1, 1, 0, 1, 1],
                                        [0, 1, 1, 0, 1],
                                        [1, 1, 0, 1, 1]], dtype=bool))
    return dict(occupied=([4, 2, 1], [3, 1]), virtual=([5, 9, 8, 7], [6, 7, 11, 4, 10]),
                pair_mask=(np.array([[1, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 0]], dtype=bool),
                           np.array([[0, 1, 1, 1, 0], [1, 0, 1, 1, 0]], dtype=bool)))


def _control(mf, opts, singlet, tda, fit, count):
    """Project an independent spin-AO matrix and embed its right eigenvectors.

    No production mask handling, parent response action or solver is used.
    X and Y embedded into the original rectangles feed the determinant
    control, including excitations through excluded rows and columns.
    """
    spin = mf.mol.spin
    ctrl = SimpleNamespace(_scf=SimpleNamespace(mo_coeff=host(mf.mo_coeff),
                                                mo_energy=host(mf.mo_energy)),
                           mol=mf.mol, occupied=opts['occupied'], virtual=opts['virtual'],
                           singlet=singlet, xy=[])
    # Construct a full rectangular A/B *first*, before applying either mask.
    ao = SimpleNamespace(_scf=mf, mol=mf.mol, occupied=ctrl.occupied, virtual=ctrl.virtual,
                         singlet=singlet)
    basis = {'ri-j': JFIT, 'ri-jk': JKFIT, 'conventional': None}[fit]
    fock, matrix = explicit(ao, basis, only_j=fit == 'ri-j', tda=tda)
    mask = opts['pair_mask']
    masks = mask if spin else (mask,)
    selector = np.concatenate([m.ravel() for m in masks])
    n = int(selector.sum())
    keep = selector if tda else np.tile(selector, 2)
    sub = matrix[keep][:, keep]
    energies, right = np.linalg.eig(sub)
    np.testing.assert_allclose(energies.imag, 0., rtol=0, atol=1e-10)
    pos = np.flatnonzero(energies.real > 0.)
    if len(pos) != n:
        raise ValueError('unstable or singular principal block')
    indices = pos[np.argsort(energies[pos].real)[:count]]
    ctrl.e = energies[indices].real

    def embed(v):
        blocks = []
        for m in masks:
            a = np.zeros(m.shape)
            k = np.count_nonzero(m)
            a[m], v = v[:k], v[k:]
            blocks.append(a)
        return tuple(blocks) if spin else blocks[0]

    for j in indices:
        v = right[:, j].real
        metric = np.sum(v[:n]**2) - np.sum(v[n:]**2)
        if metric <= 0:
            raise ValueError('nonpositive metric for a positive root')
        v = v*np.sqrt((1. if spin else .5)/metric)
        ctrl.xy.append((embed(v[:n]), ((0, 0) if spin else 0) if tda else embed(v[n:])))
    return ctrl, fock, matrix, keep


def check(model, singlet, tda, fit, *, gpu=False):
    """Check two roots against independent AO and CI operators on one reference."""
    spin = int(singlet is None)
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    api, args = (dh_td, (model,)) if model else (cis_d, ())
    mf = api.reference(mol, *args, gpu=gpu, **PARENTS[fit])
    if model:
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)
    td = (mf.TDA() if tda else mf.TDDFT()).set(nstates=2, conv_tol=1e-9, lindep=1e-20)
    if not spin:
        td.singlet = singlet
    opts = selection(spin)
    ctrl, fock, matrix, keep = _control(mf, opts, singlet, tda, fit, td.nstates)
    principal = matrix[keep][:, keep]
    refs = {p: np.array([determinants(ctrl, k, AUX, nonunit=not tda, projection=p)
                         for k in range(td.nstates)]) for p in (('x+y',) if tda else ('x+y', 'x'))}
    xp = array_module(mf.mo_coeff[0])
    errors = dict(fock=fock)
    omitted = []

    def record(name, values):
        errors[name] = max(errors.get(name, 0.), float(np.max(np.abs(values))))

    def flatten(pair):
        return xp.concatenate([v.ravel() for v in (pair if spin else (pair,))])

    for solver in ('dense', 'iterative'):
        sol = api.solve_window(td, solver=solver, **opts)
        act, diagonal = sol.gen_vind()
        if (sol.solver_used != solver or array_module(diagonal) is not xp
                or len(diagonal) != len(principal) or td.xy is not None or (xp is np) == gpu):
            raise AssertionError('wrong solver, dimension or backend')
        if solver == 'dense':
            record('matrix', host(act(xp.eye(len(principal)))).T - principal)
        record('bare', sol.e-ctrl.e)
        z = xp.stack([flatten(x) if tda else xp.hstack((flatten(x), flatten(y)))
                      for x, y in sol.xy])
        packed = sol.pack(z)
        if array_module(packed) is not xp:
            raise AssertionError('packed trial vectors moved to a different device')
        raw = host(z)
        np.testing.assert_array_equal(raw[:, ~keep], 0.)
        np.testing.assert_array_equal(host(packed), raw[:, keep])
        record('action', host(act(packed))-raw[:, keep] @ principal.T)
        residual = raw @ matrix.T - sol.e[:, None]*raw
        record('principal_residual', residual[:, keep])
        omitted.append(float(abs(residual[:, ~keep]).max()))
        for proj, exact in refs.items():
            param = dict(projection=proj) if model else {}
            result = api.analyze(sol, *args, auxbasis=AUX, block_size=2, **param)
            if (result['parent_fit'] != fit or result['backend'] != ('gpu' if gpu else 'cpu')
                    or result['pair_count'] != int(keep.sum())//(1 if tda else 2)):
                raise AssertionError('unexpected projection metadata')
            record('residual', result['root_residual'])
            record(proj, result['components']-exact)
    return errors, max(omitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    maxima = {}
    for model, fit, singlet in product((None, 'B2PLYP', 'WB2PLYP'), PARENTS, (True, False, None)):
        for tda in ([True, False] if model else [True]):
            errors, outside = check(model, singlet, tda, fit, gpu=args.gpu)
            print(json.dumps(dict(model=model, singlet=singlet, tda=tda, fit=fit,
                                  errors=errors, excluded_residual=outside),
                             allow_nan=False), flush=True)
            for key, value in errors.items():
                maxima[key] = max(maxima.get(key, 0.), value)
    print(json.dumps(dict(maxima=maxima), allow_nan=False))


if __name__ == '__main__':
    main()
