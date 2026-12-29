"""57Fe line strengths, polarization, field and Doppler conventions."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import wofz

from electrolites import efg_hfc
from electrolites import mossbauer as mb


ZERO = np.zeros((3, 3))
V = np.diag([-.37, -1.13, 1.5])
FIELD = np.array([2., 7., -9.])


def test_nuclear_units():
    assert mb.FE57.mhz_per_mm_s == pytest.approx(11.6245, abs=5.e-5)
    assert mb.MU_N_MHZ_T == pytest.approx(7.6225932, abs=2.e-6)
    assert efg_hfc.AU_BARN_TO_MHZ == pytest.approx(234.965, abs=.001)
    assert mb.FE57.g_ground == pytest.approx(.18124)
    assert mb.FE57.g_excited == pytest.approx(-.1549/1.5)


@pytest.mark.parametrize('scale', [1., -1., 2.])
def test_doublet_sign_and_axes(scale):
    rot = Rotation.from_rotvec([.5, 1., -.4]).as_matrix()
    v = scale*rot @ V @ rot.T
    p = mb.quadrupole(v)
    axes = p['axes']
    assert np.linalg.det(axes) == pytest.approx(1.)
    np.testing.assert_allclose(axes @ np.diag(p['principal']) @ axes.T, v, atol=1.e-14)
    assert p['eta'] == pytest.approx(.76/1.5)
    # Frobenius norm gives an invariant independent of principal axes.
    splitting = np.sqrt(np.trace(v@v)/6)*.16*efg_hfc.AU_BARN_TO_MHZ
    assert p['dEQ_MHz'] == pytest.approx(np.sign(scale)*splitting)
    r = mb.lines(v, shift_mm_s=.31)
    np.testing.assert_allclose(r['strength'], [.5, .5])
    np.testing.assert_allclose(r['velocity_mm_s'], .31+np.array([-.5, .5])*p['abs_dEQ_mm_s'])
    np.testing.assert_allclose(r['excited_MHz'], np.array([-1, -1, 1, 1])*splitting/2)


def test_zero_and_axial():
    r = mb.lines(ZERO, shift_mm_s=-.441)
    np.testing.assert_allclose(r['velocity_mm_s'], [-.441])
    np.testing.assert_allclose(r['strength'], [1.])
    v = np.diag([-1., -1., 2.])
    # Propagation along Vzz samples q=+/-1 only.
    np.testing.assert_allclose(mb.lines(v, direction=[0, 0, 1])['strength'], [.25, .75])
    np.testing.assert_allclose(mb.lines(-v, direction=[0, 0, 1])['strength'], [.75, .25])
    # Electric polarization along y, magnetic polarization along z.
    r = mb.lines(v, direction=[1, 0, 0], polarization=[0, 1, 0])
    np.testing.assert_allclose(r['strength'], [1.])
    np.testing.assert_allclose(r['velocity_mm_s'], [-.5*r['dEQ_mm_s']])


def test_iron_foil_sextet():
    # NBS SRM 1541, certificate revised 1981, Table on p. 1, mm/s relative
    # to sodium nitroprusside. Compare spacings at the nominal 33 T.
    obs = np.array([-5.0494, -2.8167, -.5800, 1.1007, 3.3376, 5.5754])
    r = mb.lines(ZERO, field_t=[0, 0, 33], temperature=298.35)
    np.testing.assert_allclose(r['velocity_mm_s'], obs-obs.mean(), atol=.0045, rtol=0.)
    np.testing.assert_allclose(r['strength']*12, [3, 2, 1, 1, 2, 3], atol=2.e-5)
    for n, ratio in (([0, 0, 1], [3, 1, 1, 3]), ([1, 0, 0], [3, 4, 1, 1, 4, 3])):
        p = mb.lines(ZERO, field_t=[0, 0, 33], direction=n)
        np.testing.assert_allclose(p['strength']*sum(ratio), ratio)


def test_circular_selection_and_populations():
    k, pol = [0, 0, 1], np.array([1., 1j, 0.])/np.sqrt(2.)
    p = mb.lines(ZERO, field_t=[0, 0, 33], direction=k, polarization=pol)
    np.testing.assert_allclose(p['velocity_mm_s'], [-.843645, 5.312887], atol=1.e-6)
    np.testing.assert_allclose(p['strength'], [.25, .75])
    for sign in (-1, 1):
        r = mb.lines(ZERO, field_t=[0, 0, 33*sign], direction=k,
                     polarization=pol.real-1j*sign*pol.imag)
        np.testing.assert_allclose(r['velocity_mm_s'], -p['velocity_mm_s'][::-1])
        np.testing.assert_allclose(r['strength'], p['strength'][::-1])
    cold = mb.lines(ZERO, field_t=[0, 0, 33], temperature=0.)
    assert len(cold['strength']) == 3
    np.testing.assert_allclose(cold['populations'], [1., 0.])
    t = .003
    warm = mb.lines(ZERO, field_t=[0, 0, 33], temperature=t)
    ratio = np.exp(-2*.09062*33*5.0507837e-27/(1.380649e-23*t))
    assert warm['populations'][1]/warm['populations'][0] == pytest.approx(ratio, rel=2.e-6)


def test_exact_mixed_hamiltonian_and_powder():
    r = mb.lines(V, field_t=FIELD)
    assert len(r['strength']) == 8
    # Direct PAS expression in the descending m basis. Eta couples states
    # differing by two, and oblique B mixes adjacent states.
    hq = np.diag([1., -1., -1., 1.])
    hq += (np.eye(4, k=2)+np.eye(4, k=-2))*(.76/1.5)/np.sqrt(3)
    b = np.diag(np.array([1.5, .5, -.5, -1.5])*FIELD[2])
    up = np.diag([np.sqrt(3.), 2., np.sqrt(3.)], k=1)*(FIELD[0]-1j*FIELD[1])/2
    h = hq*r['coupling_MHz']/4 - mb.MU_N_MHZ_T*mb.FE57.g_excited*(b+up+up.conj().T)
    np.testing.assert_allclose(r['excited_MHz'], np.linalg.eigvalsh(h), atol=1.e-11)
    grid = np.linspace(-8., 8., 257)
    # The second moment of the three Cartesian transverse projectors is exact.
    avg = np.mean([mb.spectrum(mb.lines(V, field_t=FIELD, direction=n), grid)
                   for n in np.eye(3)], axis=0)
    np.testing.assert_allclose(avg, mb.spectrum(r, grid), atol=1.e-12)
    assert abs(r['strength'] @ r['velocity_mm_s']) < 2.e-14


def test_covariance_and_origin():
    rot = Rotation.from_rotvec([.6, -.5, 1.4]).as_matrix()
    k = np.array([1., 2., 3.])/np.sqrt(14.)
    eps = np.array([2., -1., 0.])/np.sqrt(5.)
    eps = (eps+1j*np.cross(k, eps))/np.sqrt(2.)
    r = mb.lines(V, field_t=FIELD, direction=k, polarization=eps, temperature=.002)
    s = mb.lines(rot @ V @ rot.T, field_t=rot @ FIELD, direction=rot @ k,
                 polarization=rot @ eps, temperature=.002, shift_mm_s=-1.7)
    np.testing.assert_allclose(r['velocity_mm_s']-1.7, s['velocity_mm_s'], atol=1.e-12)
    np.testing.assert_allclose(r['strength'], s['strength'], atol=1.e-12)


def test_broadening_and_site_areas():
    a, b = mb.lines(ZERO), mb.lines(V, field_t=FIELD)
    x = np.linspace(-10., 10., 2001)
    g = .194/2
    np.testing.assert_allclose(mb.spectrum(a, x), g/np.pi/(x*x+g*g))
    sigma = .3
    f = sigma*np.sqrt(8*np.log(2.))
    y = mb.spectrum(a, x, gaussian_fwhm_mm_s=f)
    ref = wofz((x+1j*g)/(sigma*np.sqrt(2.))).real/(sigma*np.sqrt(2*np.pi))
    np.testing.assert_allclose(y, ref)
    mix = mb.spectrum([a, b], x, weights=[1, 3], fwhm_mm_s=0., gaussian_fwhm_mm_s=f)
    assert mix.sum()*(x[1]-x[0]) == pytest.approx(1., abs=1.e-12)
    np.testing.assert_allclose(mb.spectrum([a, b], x, weights=[1, 3]),
                               .25*mb.spectrum(a, x)+.75*mb.spectrum(b, x))


def test_hyperfine_conversion_and_nuclear_choices():
    a = np.arange(9.).reshape(3, 3)
    field = mb.field_from_hfc(a, [.5, 0, 0])
    np.testing.assert_allclose(field, -.5*a[0]/(mb.FE57.g_ground*mb.MU_N_MHZ_T))
    # Nuclear g cancels out of the electronic field.
    iso = mb.Fe57(q_barn=.08, mu_ground=2*mb.FE57.mu_ground)
    np.testing.assert_allclose(mb.field_from_hfc(2*a, [.5, 0, 0], isotope=iso), field)
    np.testing.assert_allclose(mb.lines(V, isotope=iso)['velocity_mm_s'],
                               mb.lines(V)['velocity_mm_s']*.5)


@pytest.mark.parametrize('kw', [dict(temperature=-1.), dict(field_t=33), dict(direction=[0, 0, 0]),
                                dict(polarization=[1, 0, 0]), dict(shift_mm_s=np.inf),
                                dict(direction=[0, 1, 0], polarization=[0, 1, 0])])
def test_invalid_sticks(kw):
    with pytest.raises(ValueError):
        mb.lines(V, **kw)


def test_invalid_data():
    for v in (np.eye(3), np.triu(np.ones((3, 3)), 1), [1, 2, 3], V*1j):
        with pytest.raises(ValueError):
            mb.quadrupole(v)
    for kw in (dict(fwhm_mm_s=0.), dict(weights=[0]), dict(gaussian_fwhm_mm_s=-1.)):
        with pytest.raises(ValueError):
            mb.spectrum(mb.lines(V), [0.], **kw)
    with pytest.raises(ValueError):
        mb.Fe57(gamma_kev=-1.)


def test_powder_limits():
    static = mb.lines(V, field_t=FIELD)
    p = mb.powder(V, [0, 0, 0], internal_field_t=FIELD)
    np.testing.assert_allclose(p['velocity_mm_s'], static['velocity_mm_s'])
    np.testing.assert_allclose(p['strength'], static['strength'])
    for pol in (None, [1., 0., 0.], np.array([1., -1j, 0.])/np.sqrt(2.)):
        beam = dict(direction=[0., 0., 1.], polarization=pol, temperature=.002)
        r = mb.lines(ZERO, field_t=FIELD, **beam)
        p = mb.powder(ZERO, FIELD, **beam)
        np.testing.assert_allclose(p['velocity_mm_s'], r['velocity_mm_s'], atol=1.e-13)
        np.testing.assert_allclose(p['strength'], r['strength'], atol=1.e-12)
        assert p['area'] == pytest.approx(r['area'])
    with pytest.raises(ValueError, match='order'):
        mb.powder(V, FIELD, order=1)


def test_powder_roll_average_against_explicit_euler_angles():
    # Independent lab-frame sum over Euler angles. The magnetic field
    # and circular polarization are fixed in the laboratory.
    points = np.linspace(-3., 3., 101)
    order = 4
    internal = np.array([4., -1., 3.])
    external = np.array([0., 0., 10.])
    opt = dict(temperature=.001, direction=[0., 0., 1.],
               polarization=np.array([1., 1j, 0.])/np.sqrt(2.))
    p = mb.powder(V, external, internal_field_t=internal, order=order, **opt)
    ref = np.zeros_like(points)
    area = 0.
    z, w = np.polynomial.legendre.leggauss(order)
    for c, wc in zip(z, w):
        for alpha in np.arange(2*order)*np.pi/order:
            for gamma in np.arange(4)*np.pi/2:
                r = Rotation.from_euler('ZYZ', [gamma, -np.arccos(c), -alpha]).as_matrix()
                sticks = mb.lines(r @ V @ r.T, field_t=external+r @ internal, **opt)
                wt = wc*sticks['area']/(16*order)
                ref += wt*mb.spectrum(sticks, points)
                area += wt
    assert p['area'] == pytest.approx(area, abs=1.e-13)
    np.testing.assert_allclose(mb.spectrum(p, points), ref/area, atol=1.e-12)
