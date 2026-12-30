"""CC2 orbital MCD against a full spectral sum and finite magnetic fields."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from pyscf import scf

from benchmarks import cc2_mcd as bench
from electrolites.cc2_mcd import mcd
from electrolites.cc2_response import CC2


@pytest.fixture(scope='module')
def tiny():
    return bench.cases('h4')


@pytest.mark.parametrize('name,fit', [('h4', None), ('water', 'def2-svp-ri')])
def test_finite_field(tiny, name, fit):
    q, d = tiny if name == 'h4' else bench.cases(name, fit)
    r = bench.finite(q, d)
    assert r['maximum'] > .04 and r['residual'] < 1.e-9
    assert r['energy'] < 1.e-10 and r['alpha'] < 1.e-9
    e, f, ext = r['errors']
    assert f < .26*e and ext < 1.e-9


def test_uhf_field_and_fixed_ms():
    mf = bench.reference('nh2')
    with pytest.raises(ValueError, match='fixed-M_S'):
        mcd(mf, .05)
    q, d = bench.cases('nh2', 'def2-svp-ri')
    with pytest.raises(ValueError, match='fixed-M_S'):
        mcd(q, .05)
    r = bench.finite(q, d, shifts=[.102+.021j], steps=(.0001, .00005))
    e, f, ext = r['errors']
    assert r['maximum'] > 1. and f < .26*e
    assert ext < 1.e-7


def test_full_spectrum_and_derivative():
    mf = bench.atom_pair()
    old = mf.mo_coeff.copy()
    q = CC2(mf, tol=1.e-10)
    out = mcd(q, bench.FREQ, origin=bench.ORIGIN, allow_unrestricted=True, derivatives=True)
    assert out['unrestricted'] and out['magnetic_residual'] < 1.e-10
    assert abs(out['alpha']-q.polarizability(bench.FREQ)['alpha']).max() < 1.e-11
    for i, z in enumerate(bench.FREQ):
        t, dt = bench.spectrum(mf, z)
        assert abs(out['dalpha_dB'][i]-t).max() < 2.e-10
        assert abs(out['d2alpha_dB_dz'][i]-dt).max() < 2.e-10
    assert np.array_equal(old, mf.mo_coeff)


def test_faraday_and_poles():
    h = bench.hydrogen()
    tri = bench.triangle()
    for mf, center in [(h, np.zeros(3)), (bench.atom_pair(), bench.ORIGIN), (tri, bench.ORIGIN)]:
        for r in bench.poles(mf, center):
            assert r['tensor_error'] < 1.e-8
            assert r['slope_error'] < 1.e-8
            assert r['raw_error'] < 1.e-8
    pure_b = bench.faraday(tri, bench.ORIGIN)
    assert abs(pure_b[:, 1]).max() < 1.e-12 and abs(pure_b[:, 2]).max() > .01
    terms = bench.faraday(h, np.zeros(3))
    root = terms[np.argmax(abs(terms[:, 1])), 0]
    assert (abs(terms[:, 0]-root) < 1.e-11).sum() == 3
    assert abs(terms[:, 2]).max() < 1.e-12
    with pytest.raises(RuntimeError, match='pole'):
        mcd(h, root, allow_unrestricted=True)
    # For degenerate p_x,p_y,p_z the Zeeman term has H_xy = -i/2.
    # This controls the sign independently of AO magnetic integrals.
    z = root-.003+.004j
    d = h.mo_coeff[0].T @ h.mol.intor('int1e_r') @ h.mo_coeff[0]
    exact = .5j*sum(d[0, 0, 1:]**2)*((root-z)**-2-(root+z)**-2)
    out = mcd(h, z, allow_unrestricted=True)
    assert abs(out['dalpha_dB'][0, 1, 2]/exact-1.) < 1.e-9
    assert abs(out['raw_mcd']/(-6*exact.real)-1.) < 1.e-9


def test_signs_parity_and_cache(tiny):
    q, _ = tiny
    z = .11+.017j
    points = [z, -z.conjugate(), .11, .1j, 0., z]
    r = mcd(q, points, derivatives=True)
    assert r['unique_frequencies'] == 4 and not r['unrestricted']
    t, dt = r['dalpha_dB'], r['d2alpha_dB_dz']
    assert np.array_equal(t[0], t[-1])
    assert np.array_equal(t, -t.swapaxes(1, 2))
    assert np.array_equal(dt, -dt.swapaxes(1, 2))
    assert np.array_equal(t[1], t[0].conj())
    assert np.array_equal(dt[1], -dt[0].conj())
    assert not t[2].real.any() and not t[3].imag.any() and not t[4].any()
    assert not dt[3:5].real.any()
    np.testing.assert_allclose(r['raw_mcd'], -np.einsum('ijk,nijk->n', bench._epsilon(), t).real,
                               rtol=1.e-13, atol=1.e-13)
    assert np.array_equal(r['theta_mcd'], -np.real(points)*r['raw_mcd'])
    assert r['theta_mcd'][0] == -r['theta_mcd'][1]
    assert r['dtheta_domega'][0] == r['dtheta_domega'][1]
    assert not r['theta_mcd'][2:5].any()
    # Circular vectors e+/-=(x+/-iy)/sqrt(2), field along z.
    e = np.array([1., 1j, 0.])/np.sqrt(2.)
    a = t[0, :, :, 2]
    diff = (e.conj() @ a @ e-e @ a @ e.conj()).imag
    assert diff == pytest.approx((a[0, 1]-a[1, 0]).real, abs=1.e-13)


def test_fixed_width_and_complex_derivative(tiny):
    q, _ = tiny
    z = .09+.012j
    for w in (z, 0.):
        a = mcd(q, w, derivatives=True)
        for h in ([1.e-5, 1.e-5j] if w else [1.e-5]):
            p = mcd(q, [w+h, w-h])
            delta = (p['dalpha_dB'][0]-p['dalpha_dB'][1])/(2*h)
            assert abs(delta-a['d2alpha_dB_dz']).max() < 2.e-8
            if not h.imag:
                slope = (p['theta_mcd'][0]-p['theta_mcd'][1])/(2*h)
                assert abs(slope-a['dtheta_domega']) < 2.e-8


def test_common_origin_and_reflection():
    mf = bench.reference('water')
    z = .10+.017j
    point = bench.ORIGIN
    out = mcd(mf, z, frozen=1, origin=point)
    # Origin dependence in this finite common-origin basis is real. Linear
    # magnetic coupling implies exact affine dependence on the origin.
    q = CC2(mf, frozen=1)
    charge = mcd(q, z)
    mass = mcd(q, z, origin='mass')
    assert abs(out['raw_mcd']-charge['raw_mcd']) > 1.e-4
    assert abs(mass['raw_mcd']-charge['raw_mcd']) > 1.e-5
    avg = mcd(q, z, origin=.5*(point+charge['origin']))
    assert abs(out['dalpha_dB']+charge['dalpha_dB']-2*avg['dalpha_dB']).max() < 1.e-10
    rot = Rotation.from_rotvec([.15, -.35, .54]).as_matrix()
    shift = np.array([.38, .45, -.93])
    for det in (1, -1):
        r = det*rot
        mol = mf.mol.set_geom_(mf.mol.atom_coords() @ r.T+shift, unit='Bohr', inplace=False)
        other = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        t = mcd(other, z, frozen=1, origin=r @ point+shift)
        expect = det*np.einsum('ia,jb,kc,abc->ijk', r, r, r, out['dalpha_dB'])
        assert abs(t['dalpha_dB']-expect).max() < 5.e-8
        assert abs(t['raw_mcd']-out['raw_mcd']) < 5.e-8


def test_krylov_and_closed_shell_limit():
    mf = bench.reference('water')
    freq = [.06+.012j, .1]
    a = mcd(mf, freq, frozen=1, derivatives=True)
    b = mcd(mf.to_uhf(), freq, frozen=1, derivatives=True, allow_unrestricted=True,
            solver='krylov', tol=1.e-10)
    for key in ('alpha', 'dalpha_dB', 'd2alpha_dB_dz'):
        assert abs(a[key]-b[key]).max() < 5.e-8
    assert b['residual'] < 1.e-10 and b['solver'] == 'krylov'


def test_inputs_and_isolation(tiny):
    q, _ = tiny
    out = mcd(q, [.02])
    assert out['dalpha_dB'].shape == (1, 3, 3, 3) and 'dtheta_domega' not in out
    for v in ([], np.nan, True, '1', [[1.]], .1-.01j):
        with pytest.raises(ValueError):
            mcd(q, v)
    for key, v in (('derivatives', 1), ('allow_unrestricted', 'yes'), ('origin', 2),
                   ('origin', [0, 0, np.inf]), ('origin', [0, 1, 2j]), ('frozen', 1)):
        with pytest.raises(ValueError):
            mcd(q, .1, **{key: v})
    mf = bench.reference('h4')
    solved = CC2(mf)
    mf.mol.set_geom_(mf.mol.atom_coords()+1., unit='Bohr')
    assert abs(mcd(solved, .1)['origin']-out['origin']).max() < 1.e-10
    solved.cc.max_memory = .00001
    with pytest.raises(MemoryError, match='CC2 quadratic'):
        mcd(solved, .01j)
