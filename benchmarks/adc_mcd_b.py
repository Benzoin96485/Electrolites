"""Independent Faraday B terms by complete determinant sums and magnetic fields.

python -m benchmarks.adc_mcd_b --determinants
python -m benchmarks.adc_mcd_b --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_mcd_b --respondo
python -m benchmarks.adc_mcd_b --augmented
"""
import argparse
from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_ee, adc_mcd_b as mcd
from . import adc_df, adc_polarizability as ap, adc_two_photon as tpa, radc_cvs, uadc_xas
from .adc_polarizability import _max


def operators(mf, frozen, fit, origin):
    """Complete excited-state basis built with determinant bit operations."""
    occ = tuple(i for i in range(mf.mol.nelec[0]) if i not in frozen)
    n = len(occ)*(len(mf.mo_occ)-len(frozen)-len(occ))
    dim = n+n*(n+1)//2
    i, j = np.nonzero(~np.eye(dim, dtype=bool))
    d = uadc_xas.determinants(
        mf.to_uhf(), (occ, occ), nroots=None, frozen=(frozen, frozen),
        correlate_core=True, include_double_core=True, spin_basis=radc_cvs._highest_weight,
        ao_eri=adc_df.ao_fit(mf.mol) if fit else None, state_pairs=np.column_stack((i, j)))
    with mf.mol.with_common_orig(origin):
        r = -mf.mol.intor_symmetric('int1e_r', comp=3)
        m = .5*mf.mol.intor('int1e_cg_irxp', comp=3, hermi=2)

    def matrix(op, sign):
        a = np.zeros((dim+1, dim+1, 3))
        a[0, 1:] = np.einsum('snqp,xpq->nx', d.transition, op)
        a[1:, 0] = sign*a[0, 1:]
        a[i+1, j+1] = np.einsum('snqp,xpq->nx', d.state_pairs, op)
        k = np.arange(1, dim+1)
        a[k, k] = np.einsum('snqp,xpq->nx', d.isr_diagonal, op)
        assert_allclose(a, sign*a.swapaxes(0, 1), atol=2.e-11, rtol=0.)
        return a
    return d.energy, matrix(r, 1), matrix(m, -1)


def sos(groups, levels, dipole, magnetic):
    """Explicit complete sum. The ground reference is row 0."""
    epsilon = np.zeros((3, 3, 3))
    epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1.
    epsilon -= epsilon.swapaxes(1, 2).copy()
    rows = []
    for group in groups:
        e = levels[list(group)].mean()
        mask = np.ones(len(levels), dtype=bool)
        mask[list(group)] = False
        weights = np.divide(1., levels-e, where=mask, out=np.zeros(len(mask)))
        a = b = 0.
        for f in np.array(group)+1:
            common = np.einsum('abc,a->bc', epsilon, dipole[0, f])
            a -= np.einsum('bc,kb,kc,k->', common, dipole[f, 1:], magnetic[0, 1:], 1./levels)
            b += np.einsum('bc,kb,kc,k->', common, dipole[0, 1:], magnetic[f, 1:], weights)
        rows.append((a, b))
    return np.array(rows).T


def finite(groups, levels, dipole, magnetic):
    """Differentiate circular intensities after full Zeeman diagonalization."""
    def value(field):
        total = np.zeros(len(levels))
        for axis in range(3):
            h = np.diag(np.r_[0., levels])-1j*field*magnetic[:, :, axis]
            _, v = np.linalg.eigh(h)
            r = np.einsum('i,ija,jk->ka', v[:, 0].conj(), dipole, v[:, 1:])
            x, y = r[:, (axis+1) % 3], r[:, (axis+2) % 3]
            total += (abs(x-1j*y)**2-abs(x+1j*y)**2)/6.
        return np.array([total[list(g)].sum() for g in groups])

    def central(h):
        return (value(h)-value(-h))/(2*h)
    return -1.5*(4*central(2.5e-5)-central(5.e-5))/3.


def determinants(name, fit=False, gpu=False):
    mf, frozen = ap.molecule(name)
    origin = np.array([.37, -.61, .42])
    op = operators(mf, frozen, fit, origin)
    a = adc_ee.solve(mf, tpa.CASES[name], gpu=gpu, frozen=frozen,
                     auxbasis=adc_df.RI if fit else None)
    r = mcd.analyze(a, origin=origin, block_size=1, batch_size=2)
    g, e = sos(r.groups, *op)
    errors = dict(ground=_max(g-r.ground_mixing), excited=_max(e-r.excited_mixing),
                  finite=_max(finite(r.groups, *op)-r.b_term))
    assert max(errors['ground'], errors['excited']) < 2.e-8, errors
    assert errors['finite'] < 2.e-7, errors
    return dict(name=name, fit=fit, gpu=gpu, final=len(a.E), intermediate=len(op[0]),
                overlap=_max(r.overlap), residual=_max(r.projected_residual), **errors)


def archive(path, gpu=False):
    """The Gator archive and original SOS implementation for all 65 final levels."""
    import zarr
    adcc, respondo = ap.author_modules()
    from respondo.sos import sos_mcd_bterm
    raw = zarr.open_group(path, mode='r')
    ex = raw['excitation']
    keys = ('excitation_energy', 'excitation_energy_uncorrected',
            'transition_dipole_moment', 'transition_dipole_moment_s2s',
            'transition_magnetic_dipole_moment', 'transition_magnetic_moment_s2s')
    case = SimpleNamespace(**{k: ex[k][:] for k in keys})
    mf = tpa._water(adcc)
    assert abs(mf.e_tot-raw['reference_state/energy_scf'][()]) < 1.e-11
    r = mcd.analyze(adc_ee.solve(mf, 65, gpu=gpu), origin=np.zeros(3))
    expected = np.array([sos_mcd_bterm(case, k) for k in range(65)])
    error = _max(r.b_term-expected)
    assert error < 1.e-8 and r.retained_doubles.max() > 0
    return dict(name='h2o_sto3g_adc2', gpu=gpu, n=len(expected), error=error,
                energy=_max(r.energy-case.excitation_energy_uncorrected),
                overlap=_max(r.overlap), residual=_max(r.projected_residual),
                promoted=int(np.sum(r.retained_doubles)),
                affected=np.flatnonzero(r.retained_doubles).tolist(),
                adcc=adcc.__version__, respondo=respondo.__version__)


def author(augmented=False, gpu=False):
    """Original, uneliminated projected response on identical orbitals."""
    adcc, respondo = ap.author_modules()
    if augmented:
        mf = tpa._augmented()
        options = dict(conv_tol=2.e-9, output=None)
        short = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=5, **options)
        state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=6, **options)
    else:
        mf = tpa._water(adcc)
        state = adcc.run_adc(mf, method='adc2', n_singlets=5, conv_tol=1.e-10, output=None)
        short = state
    r = mcd.analyze(adc_ee.solve(mf, len(state.excitations), gpu=gpu), origin=np.zeros(3))
    assert_allclose(r.energy, state.excitation_energy_uncorrected, atol=1.e-9, rtol=0.)
    delta = abs(short.excitation_energy_uncorrected[:, None]-r.energy)
    ranks = delta.argmin(axis=1)
    assert _max(delta.min(axis=1)) < 1.e-9
    cls = type(state.matrix.reference_state.operators)
    get, mag = cls.electric_dipole.fget, cls.magnetic_dipole
    with patch.object(cls, 'electric_dipole', property(lambda op: list(get(op)))), \
            patch.object(cls, 'magnetic_dipole', lambda op, point: list(mag(op, point))):
        raw = [respondo.mcd_bterm(e, conv_tol=1.e-9 if augmented else 1.e-10,
                                  fold_doubles=False, callback=lambda *a, **kw: None)
               for e in state.excitations]
    error = _max(raw-r.b_term)
    assert error < (1.e-5 if augmented else 1.e-8), error
    return dict(name='water', gpu=gpu, basis=mf.mol.basis, error=error, scf=mf.e_tot,
                energy=_max(r.energy-state.excitation_energy_uncorrected),
                five_root_indices=ranks.tolist(), unshifted_ev=(r.energy*HARTREE2EV).tolist(),
                raw=r.b_term.tolist(), reference=np.asarray(raw).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for key in ('determinants', 'respondo', 'augmented'):
        modes.add_argument('--'+key, action='store_true')
    modes.add_argument('--archive', metavar='ZARR_PATH')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.determinants:
        rows = (determinants(name, fit, args.gpu) for name, fit in product(tpa.CASES, (False, True)))
    elif args.archive:
        rows = [archive(args.archive, args.gpu)]
    else:
        rows = [author(args.augmented, args.gpu)]
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
