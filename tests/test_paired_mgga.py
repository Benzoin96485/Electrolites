"""Single doubly occupied orbital at the von Weizsäcker limit."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks.paired_mgga import modes
from benchmarks.polar_ri_odd import spectral
from benchmarks.triplet_grad import _polish
from electrolites import multipole as mp
from electrolites._ecp_current import uniform
from test_magnetic_ecp import _run, N, molecule
from test_multipole import _matrix, _moments
from tests.test_nmr_response import Perturbed
from tests.test_ump2_ri_shielding import FittedEnergy


def pair(xc, method, *, small=False, ae=False):
    if ae:
        m = gto.M(atom='He .1 .2 .3; H .2 -.3 1.2', charge=1, basis='6-31g',
                  unit='bohr', verbose=0)
    else:
        m = molecule(small=small)
    mf = _run(m, xc)
    if method != 'exact':
        mf = mf.density_fit(auxbasis='weigend', only_dfj=method == 'j').run()
    assert mf.converged
    return mf


@pytest.mark.parametrize('xc,method,ae', [
    ('tpss', 'exact', False), ('tpssh', 'j', False), ('tpssh', 'jk', False),
    ('r2scan', 'exact', False), ('tpss', 'exact', True)])
@pytest.mark.parametrize('tau', ['canonical', 'dobson'])
def test_energy_modes(xc, method, ae, tau):
    mf = pair(xc, method, small=True, ae=ae)
    mol = mf.mol
    p = mol.intor('int1e_ipovlp')
    if not ae:
        p += uniform(mol)[0]
    baseline = mf.mo_coeff.copy(), mf.mo_energy.copy(), mf.make_rdm1().copy()
    # HeH+ has a narrower finite-difference plateau in the tail.
    data, _, _ = modes(mf, dobson=tau == 'dobson', velocity=p, step=.000375 if ae else .003)
    opts = dict(velocity=True, tau=tau, ecp_velocity=None if ae else 'nonlocal')
    largest = 0.
    for w in (0., .04, .12j, 1.e-12j):
        r = mp.polarizability(mf, w, **opts)
        ref = spectral(data, w)
        ref['length_velocity'] = ref['length_velocity'][:3]
        expected = ref.pop('dipole_dipole')
        largest = max(largest, abs(expected-_matrix(r)).max())
        assert_allclose(_matrix(r), expected, rtol=1.e-7, atol=3.e-7)
        for k, v in ref.items():
            largest = max(largest, abs(v-r[k]).max())
            assert_allclose(r[k], v, rtol=1.e-7, atol=3.e-7, err_msg=k)
    print('modes', xc, method, ae, tau, largest)
    for x, y in zip(baseline, (mf.mo_coeff, mf.mo_energy, mf.make_rdm1())):
        np.testing.assert_array_equal(x, y)
    assert not hasattr(mf, '_pair_mgga')


@pytest.mark.parametrize('xc,method,ae', [
    ('tpss', 'exact', False), ('tpssh', 'j', False), ('tpssh', 'jk', False),
    ('r2scan', 'exact', False), ('tpss', 'exact', True)])
def test_finite_fields(xc, method, ae):
    mf = pair(xc, method, ae=ae)
    _polish(mf)
    alpha = _matrix(mp.polarizability(mf, velocity=False))
    beta = mp.hyperpolarizability(mf)
    opts = dict(tau='dobson', ecp_velocity=None if ae else 'nonlocal')
    v = mp.velocity_polarizability(mf, **opts)
    p = mf.mol.intor('int1e_ipovlp')
    if not ae:
        p += uniform(mf.mol)[0]

    def trial(t):
        z = mp.with_field(mf, efield=t*N).run(dm0=mf.make_rdm1())
        assert z.converged
        _polish(z)
        a = mp.polarizability(z, velocity=False)['dipole_dipole']
        return np.r_[_moments(z), a.ravel()]

    # Fresh scalar-field SCF for each sign. The second derivative of the
    # dipole uses no XC derivative above first order.
    slopes, curvatures = [], []
    for h in ((.000125, .0000625) if ae else (.001, .0005)):
        plus, minus = trial(h), trial(-h)
        slopes.append((plus-minus)/(2*h))
        curvatures.append((plus[:3]+minus[:3]-2*_moments(mf)[:3])/h**2)
    d = (4*slopes[1]-slopes[0])/3
    dd = (4*curvatures[1]-curvatures[0])/3
    print('electric', xc, method, ae, abs(d[:9]-alpha[:, :3] @ N).max(),
          abs(d[9:]-(beta @ N).ravel()).max(), abs(dd-beta @ N @ N).max())
    assert_allclose(d[:9], alpha[:, :3] @ N, rtol=0., atol=3.e-7)
    assert_allclose(d[9:], (beta @ N).ravel(), rtol=0., atol=3.e-6)
    assert_allclose(dd, beta @ N @ N, rtol=0., atol=4.e-5)

    # Independent unrestricted complex SCF including tau - j^2/(2 rho).
    solver = Perturbed(mf) if method == 'exact' else FittedEnergy(mf)

    def perturbed(t):
        dm = solver.density(operator=1j*t*np.einsum('i,ipq->pq', N, p)).sum(axis=0)
        return -np.einsum('ipq,qp->i', 1j*p, dm).real/t

    ref = (4*perturbed(.00125)-perturbed(.0025))/3
    print('complex', xc, method, ae, ref-v['velocity_static'] @ N)
    assert_allclose(ref, v['velocity_static'] @ N, rtol=0., atol=2.e-7)


def test_single_pair_selection():
    from test_mp2_ecp_magnetizability import cluster

    ae = gto.M(atom='He 0 0 0; H .45 -.18 1.', charge=2, spin=1, basis='6-31g', verbose=0)
    for mol, xc in [(cluster(), 'tpss'), (molecule(spin=1), 'tpssh'), (ae, 'tpss'),
                    (molecule(), 'pbe'), (molecule(), None)]:
        mf = _run(mol, xc)
        obj, correction = mp._prepare(mf, np, 'canonical')
        assert obj is mf and correction is None
        if xc in ('tpss', 'tpssh'):
            obj, correction = mp._prepare(mf, np, 'dobson')
            assert obj is mf and correction is not None


@pytest.mark.parametrize('xc', ['tpss', 'tpssh', 'r2scan'])
def test_right_limit(xc):
    from benchmarks.paired_mgga import right_limit

    errors = right_limit(pair(xc, 'exact', small=True))
    print(xc, errors)
    assert max(v for k, v in errors.items() if k >= 16) < 5.e-8
