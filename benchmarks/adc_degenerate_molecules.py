"""Larger orbital spaces for degenerate ADC slopes against PySCF and adcc.

    python -m benchmarks.adc_degenerate_molecules --name NH3
    python -m benchmarks.adc_degenerate_molecules --name CH3 --fit
    python -m benchmarks.adc_degenerate_molecules --name NH3 --sector cvs-ip
    python -m benchmarks.adc_degenerate_molecules --name NH3 --audit-cvs
"""
import argparse
import json
from multiprocessing import get_context
import warnings

import numpy as np

from electrolites import adc_degenerate
from .adc_degenerate import Model, ORIGIN, first_group, molecule, probe
from .adc_df import ao_fit, fitted_reference
from .radc_cvs import AdccConvergenceError, external_states, independent as spin_projected

DEFAULT = ('ip', 'ea', 'ee', 'cvs-ee')
CVS_IP = ('cvs-ip',)
CORE_ROOTS = 16


def audit_cvs(fit=False):
    """Compare PySCF Ritz windows with the entire physical NH3 IP-CVS spectrum."""
    from pyscf import lib
    from pyscf.adc import radc

    mol = molecule('NH3', 'cc-pvdz')
    mf = Model('NH3', 'cvs-ip').reference(mol)[0]
    eri = ao_fit(mol) if fit else None
    base = fitted_reference(mf, eri) if fit else mf
    ref = spin_projected(mf, 'ip', eri=eri, approximate=True)
    for n in (6, 8, 12, CORE_ROOTS):
        parent = radc.RADC(base)
        parent.method_type, parent.ncvs, parent.if_heri_eris = 'ip', 1, True
        parent.compute_properties, parent.approx_trans_moments = False, True
        parent.conv_tol, parent.tol_residual = 1.e-12, 1.e-9
        parent.max_cycle, parent.max_space = 160, 80
        *_, eris = parent.kernel(nroots=n)
        es = parent._adc_es
        sigma, diag = es.gen_matvec(eris=eris)
        if n == 6:
            matrix = np.column_stack([sigma(u.copy()) for u in np.eye(len(diag))])
            w = np.linalg.eigvals(matrix)
            np.testing.assert_allclose(w.imag, 0., atol=1.e-10, rtol=0.)
            diff = abs(np.sort(w.real)-ref.energy).max()
            if diff > 1.e-9:
                raise AssertionError('PySCF action and spin-projected determinant roots disagree')
            print(json.dumps(dict(roots=ref.energy[:20].tolist(), dim=len(diag), error=diff)))

        def diagnostics(e, u):
            if len(e) != n:
                return dict(returned=len(e))
            r = np.linalg.norm(matrix @ u-u*e, axis=0)/np.linalg.norm(u, axis=0)
            return dict(error=abs(np.sort(e)-ref.energy[:n]).max(), residual=r.max(),
                        rank=int(np.linalg.matrix_rank(u)))

        conv, values, vectors = lib.linalg_helper.davidson_nosym1(
            lambda xs: [sigma(x.copy()) for x in xs], list(es.U.T.copy()), diag,
            nroots=n, tol=1.e-13, tol_residual=1.e-10, lindep=1.e-26,
            max_cycle=160, max_space=80, verbose=0)
        print(json.dumps(dict(n=n, native=diagnostics(es.E, es.U),
                              refined=diagnostics(values, np.asarray(vectors).T),
                              converged=int(np.sum(conv)))), flush=True)


def _point(name, fit, sectors, h):
    """Reoptimize the displaced HF and diagonalize the external ADC operators."""
    mol = molecule(name, 'cc-pvdz')
    d, field, op = probe(mol)
    geom = mol.set_geom_(mol.atom_coords()+h*d, unit='Bohr', inplace=False)
    mf, shift = Model(name, 'ip').reference(geom, field=h*field, potential=h*op)
    eri = ao_fit(geom) if fit else None
    base = fitted_reference(mf, eri) if fit else mf
    rows = []
    for label in sectors:
        if label == 'cvs-ip':
            # Diagonalize a spin-orbital matrix, filtering S=3/2 partners
            # by explicit spin raising at the restricted reference.
            if name == 'NH3':
                result = spin_projected(mf, 'ip', eri=eri, nroots=CORE_ROOTS, approximate=True)
                energy, w = mf.e_tot+result.mp2, result.energy
            else:
                energy, w = Model(name, label).independent(mf, eri=eri, nroots=CORE_ROOTS)
        elif label in ('ip', 'ea'):
            a = Model(name, label).solve(base, nroots=6)
            energy, w = mf.e_tot+a.e_corr, a._adc_es.E
        else:
            core = int(label == 'cvs-ee')
            try:
                state = external_states(mf, core=core, nroots=6, eri=eri)
            except AdccConvergenceError:
                # Retain the same residual target, model, integrals and guesses.
                # adcc can reject *all* the preconditioned corrections before
                # the unpreconditioned residuals meet the requested tolerance.
                warnings.warn(f'{name} {label} fit={fit} at h={h}: adcc did not converge, '
                              'retrying with residual_min_norm=1e-13', RuntimeWarning)
                state = external_states(mf, core=core, nroots=6, eri=eri,
                                        residual_min_norm=1.e-13)
            gs = state.ground_state
            emp = (-.25*gs.reference_state.oovv.dot(gs.t2oo) if core
                   else gs.energy_correction(2))
            energy, w = mf.e_tot+emp, state.excitation_energy
        rows.append(np.r_[energy+shift, np.sort(w)])
    return np.stack(rows)


def check(name, fit=False, workers=1, sectors=DEFAULT, step=3.e-4):
    """Compare a combined Cartesian, electric and one-electron perturbation."""
    if 'cvs-ip' in sectors and sectors != CVS_IP:
        raise ValueError('run the larger CVS-IP root window separately')
    if not np.isfinite(step) or step <= 0:
        raise ValueError('use a positive finite step')
    radii, weights = (1., 2.), (4/3, -1/3)
    if sectors == CVS_IP:
        # Allow a quartet to retain a twofold degeneracy to first order.
        radii, weights = (.5, 1., 1.5, 2.), (4., -6., 4., -1.)
    points = [0.] + [sign*radius*step for radius in radii for sign in (1, -1)]
    jobs = [(name, fit, sectors, t) for t in points]
    if workers == 1:
        rows = [_point(*args) for args in jobs]
    else:
        with get_context('spawn').Pool(min(len(jobs), workers)) as pool:
            rows = pool.starmap(_point, jobs)
    mol = molecule(name, 'cc-pvdz')
    mf = Model(name, 'ip').reference(mol)[0]
    d, field, op = probe(mol)
    for n, label in enumerate(sectors):
        e = np.stack(rows)[:, n]
        ids = first_group(e[0, 1:])
        a = Model(name, label, fit).solve(mf, gpu=True, nroots=e.shape[1]-1)
        r = adc_degenerate.kernel(a, ids, origin=ORIGIN)
        np.testing.assert_allclose(r.reference_energy, e[0, 0], atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(r.omega, e[0, np.asarray(ids)+1], atol=2.e-9, rtol=0.)
        p = np.asarray(ids)+1
        rel = e[:, p].copy()
        rel[2::2] = rel[2::2, ::-1]
        errors = []
        for offset in (False, True):
            states = rel if offset else rel+e[:, :1]
            quotients = (states[1::2]-states[2::2])/(2*step*np.asarray(radii)[:, None])
            fd = np.asarray(weights) @ quotients
            slopes = r.slopes(d, field=field, potential=op, relative=offset)
            if sectors != CVS_IP and np.min(np.diff(slopes)) < 1.e-4:
                raise ValueError('this four-point check requires fully split slopes')
            errors.append(abs(fd-slopes).max())
        print(json.dumps(dict(name=name, sector=label, fit=fit, basis='cc-pvdz', step=step,
                              indices=ids, omega=r.omega, gap=r.gap, spread=r.spread,
                              reference=e[0, 0], slopes=r.slopes(d, field=field, potential=op).tolist(),
                              residual=r.centroid.root_residual, errors=errors)), flush=True)
        if max(errors) > 5.e-7:
            raise AssertionError('displaced molecular slopes disagree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, choices=('NH3', 'CH3'))
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--sector', choices=DEFAULT+CVS_IP)
    parser.add_argument('--step', type=float, default=3.e-4)
    parser.add_argument('--audit-cvs', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.audit_cvs:
        if args.name != 'NH3' or args.sector:
            parser.error('the IP-CVS audit uses --name NH3 without --sector')
        audit_cvs(args.fit)
    else:
        check(args.name, args.fit, args.workers, (args.sector,) if args.sector else DEFAULT,
              step=args.step)
