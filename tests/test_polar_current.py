"""Time-odd meta-GGA current response in momentum and electric multipoles."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.polar_current import CASES, check, mp, solve, system
from tests.test_nmr_response import Perturbed
from tests.test_ump2_ri_shielding import AXIS, FittedEnergy


METHODS = ('exact', 'ri-j', 'ri-jk')
TENSORS = ('dipole_dipole', 'dipole_quadrupole', 'quadrupole_dipole', 'quadrupole_quadrupole',
           'velocity_static', 'velocity', 'length_velocity', 'modified_velocity')


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('xc,spin', CASES)
def test_casida(method, xc, spin):
    r = check(method, xc, spin)
    for key in (*TENSORS, 'residual'):
        assert r[key] < 2.e-8
    assert r['momentum_change'] > 1.e-3


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('xc,spin', CASES)
def test_finite_momentum(method, xc, spin):
    mf = solve(method, xc, spin)
    solver = Perturbed(mf) if method == 'exact' else FittedEnergy(mf)
    p = 1j*mf.mol.intor('int1e_ipovlp', comp=3)

    def moment(t):
        d = solver.density(operator=t*np.einsum('a,aij->ij', AXIS, p)).sum(0)
        return -np.einsum('xij,ji->x', p, d).real/t

    expected = (4*moment(.0005)-moment(.001))/3
    x = mp.velocity_polarizability(mf, tau='dobson')
    assert_allclose(x['velocity_static'] @ AXIS, expected, atol=1.e-7, rtol=0.)
    y = mp.polarizability(mf, tau='dobson')
    assert_allclose(x['velocity_static'], y['velocity'], atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('xc,spin', CASES)
def test_opt_in(xc, spin):
    mf = solve('ri-jk', xc, spin)
    a, b = (mp.polarizability(mf, tau=tau) for tau in ('canonical', 'dobson'))
    assert abs(a['velocity']-b['velocity']).max() > 1.e-3
    for key in TENSORS[:4]:
        assert_allclose(a[key], b[key], atol=1.e-10, rtol=0.)
    for freq in (-.04, .11j):
        old = mp.polarizability(mf, freq, velocity=True)
        exact = mp.polarizability(mf, freq, velocity=True, tau='canonical')
        result = mp.polarizability(mf, freq, velocity=True, tau='dobson')
        assert abs(result['dipole_dipole']-old['dipole_dipole']).max() > 1.e-6
        for key in TENSORS:
            assert_allclose(old[key], exact[key], atol=1.e-11, rtol=0.)
        v = mp.velocity_polarizability(mf, freq, tau='dobson', origin=[.2, -.7, 1.])
        for key in TENSORS[4:]:
            assert_allclose(v[key], result[key], atol=1.e-8, rtol=0.)
        assert_allclose(v['velocity'], v['velocity_static']+freq**2*v['modified_velocity'],
                        atol=1.e-8, rtol=0.)
        d = mp.polarizability(mf, freq, velocity=False, tau='dobson')
        assert 'velocity' not in d
        for key in TENSORS[:4]:
            assert_allclose(d[key], result[key], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('fn', [mp.polarizability, mp.velocity_polarizability])
def test_limits(fn, monkeypatch):
    from pyscf.dft import libxc

    mf = system(xc='pbe')
    for value in (None, 1, 'gi', 'ms'):
        with pytest.raises(ValueError, match='tau'):
            fn(mf, tau=value)
    with pytest.raises(ValueError, match='meta-GGA'):
        fn(mf, tau='dobson')
    mf = solve('exact', 'tpss', 0)
    monkeypatch.setattr(libxc, 'needs_laplacian', lambda xc: True)
    with pytest.raises(NotImplementedError, match='density'):
        fn(mf, tau='dobson')
