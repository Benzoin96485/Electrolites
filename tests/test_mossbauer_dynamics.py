"""Frozen, random-telegraph and noncommuting time-domain controls for 57Fe."""
import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from benchmarks.mossbauer import DATA
from electrolites import magrelax as mr
from electrolites import mossbauer as mb
from electrolites import mossbauer_dynamics as md
from electrolites.efg_hfc import AU_BARN_TO_MHZ

ZERO = np.zeros((3, 3))
ALPHA = md.angular_per_mm_s()
AXIAL = np.diag([-.2, -.2, .4])
CIRCULAR = dict(direction=np.array([0., 0., 1.]), polarization=np.array([1., 1j, 0.])/np.sqrt(2.))
SITES = [dict(V=AXIAL, field_t=[2., -3., 10.], shift_mm_s=.41),
         dict(V=[[.26, .13, .02], [.13, .2, -.36], [.02, -.36, -.46]],
              field_t=[-5., 8., -4.], shift_mm_s=-.36),
         dict(V=ZERO, field_t=[1., 7., .5], shift_mm_s=.09)]


@pytest.mark.parametrize('beam', [{}, CIRCULAR, dict(direction=[0., 1., 0.])])
def test_frozen_mixture(beam):
    x = np.linspace(-3., 3., 81)
    p = [.25, .6, .15]
    chain = md.Switching(SITES, np.zeros((3, 3)), p, memory_mb=.08)
    ref = mb.spectrum([mb.lines(site, **beam) for site in SITES], x, weights=p)
    np.testing.assert_allclose(chain.spectrum(x, **beam), ref, atol=2.e-14)
    assert chain.coherence(0., **beam) == pytest.approx(1.)
    b = [.1, .4, 3.]
    powder = [mb.powder(s, b, order=3, **beam) for s in SITES]
    np.testing.assert_allclose(chain.powder(x, b, order=3, **beam),
                               mb.spectrum(powder, x, weights=p), atol=2.e-14)


@pytest.mark.parametrize('rate', [0., .31, .97, 3.21, 1500.])
def test_telegraph_including_defective_pole(rate):
    delta, center = .97, .218
    sites = [dict(V=ZERO, shift_mm_s=center+a) for a in (delta, -delta)]
    k = ALPHA*rate
    pop = mr.population([0., 0.], [[0., k], [0., 0.]], 5.)
    chain = md.Switching.from_population(sites, pop)
    x = np.linspace(-2., 3., 531)
    z = .113-1j*(x-center)
    exact = ((z+2*rate)/(z*(z+2*rate)+delta**2)).real/np.pi
    np.testing.assert_allclose(chain.spectrum(x, fwhm_mm_s=.226), exact, atol=1.e-11)
    t = np.linspace(0., 5., 15)
    d = np.sqrt(rate**2-delta**2+0j)
    if d == 0:
        u = (1+rate*t)*np.exp(-rate*t)
    else:
        u = ((1+rate/d)*np.exp((d-rate)*t)+(1-rate/d)*np.exp((-d-rate)*t))/2
    np.testing.assert_allclose(chain.coherence(t/ALPHA), u*np.exp(-1j*center*t), atol=2.e-11)


def cycle():
    rate = np.array([.4, 1.6, .7])
    p = 1/rate
    q = np.roll(np.diag(rate), 1, axis=0)-np.diag(rate)
    return q*ALPHA, p/p.sum()


def test_direct_nuclear_ode():
    # Propagate a single circular mode, keeping explicit excited and ground
    # indices. The electronic cycle has stationary current, no detailed balance.
    q, p = cycle()
    chain = md.Switching(SITES, q, p)
    spin = []
    for j in (.5, 1.5):
        m = np.arange(j, -j-1, -1)
        up = np.diag(np.sqrt((j-m[1:])*(j+m[1:]+1)), 1)
        spin.append(np.array([(up+up.T)/2, (up-up.T)/(2j), np.diag(m)]))
    g, e = spin
    iso = mb.FE57
    b = chain.field_t
    hg = -iso.g_ground*mb.MU_N_MHZ_T*np.einsum('na,aij->nij', b, g)
    he = -iso.g_excited*mb.MU_N_MHZ_T*np.einsum('na,aij->nij', b, e)
    for i in range(3):
        for j in range(3):
            he += (iso.q_barn*AU_BARN_TO_MHZ/6*chain.efg_au[:, i, j, None, None])*(e[i] @ e[j])
    t = np.linspace(0., 44., 221)
    x = np.array([-1.12, -.7, 1.83])
    gamma = .72
    plus = np.array([[1., 0.], [0., 1/np.sqrt(3)], [0., 0.], [0., 0.]])

    def derivative(u, state):
        rho = state[:-len(x)].reshape(3, 4, 2)
        rhs = np.einsum('nm,mij->nij', q/ALPHA, rho)
        rhs -= 1j*((he @ rho-rho @ hg)/iso.mhz_per_mm_s + chain.shifts_mm_s[:, None, None]*rho)
        measure = .75*np.sum(plus*rho)*np.exp((1j*x-gamma)*u)
        return np.r_[rhs.ravel(), measure]

    start = np.r_[(p[:, None, None]*plus).ravel(), x*0.].astype(complex)
    sol = solve_ivp(derivative, (0., t[-1]), start, t_eval=t, method='DOP853',
                    rtol=1.e-12, atol=1.e-14)
    assert sol.success
    coherence = .75*np.einsum('ij,nijt->t', plus, sol.y[:-len(x)].reshape(3, 4, 2, -1))
    np.testing.assert_allclose(chain.coherence(t/ALPHA, **CIRCULAR), coherence, atol=1.e-11)
    profile = chain.spectrum(x, fwhm_mm_s=2*gamma, **CIRCULAR)
    np.testing.assert_allclose(profile, sol.y[-len(x):, -1].real/np.pi, rtol=1.e-10)


def test_rotation_and_fast_limit():
    q, p = cycle()
    x = np.linspace(-3., 3., 161)
    base = md.Switching(SITES, q, p)
    rot = Rotation.from_rotvec([.2, .7, -1.1]).as_matrix()
    rotated = [dict(s, V=rot @ s['V'] @ rot.T, field_t=rot @ s['field_t']) for s in SITES]
    perm = [2, 0, 1]
    other = md.Switching([rotated[i] for i in perm], q[np.ix_(perm, perm)], p[perm])
    beam = {k: rot @ v for k, v in CIRCULAR.items()}
    np.testing.assert_allclose(other.spectrum(x, **beam), base.spectrum(x, **CIRCULAR), atol=1.e-14)
    frozen = mb.lines(np.einsum('n,nij->ij', p, base.efg_au), field_t=p @ base.field_t,
                      shift_mm_s=p @ base.shifts_mm_s, **CIRCULAR)
    ref = mb.spectrum(frozen, x, fwhm_mm_s=.8)
    deviations = []
    for factor in (1.e3, 1.e5):
        y = md.Switching(SITES, factor*q, p).spectrum(x, fwhm_mm_s=.8, **CIRCULAR)
        assert y.min() >= 0.
        deviations.append(max(abs(y-ref)))
    assert deviations[1] < deviations[0]/90


def test_orca_orbital_tensor_bridge():
    row = json.loads(DATA.read_text())['fe3cl4.nr']['shared']
    a = np.array(row['A_MHz'])*mb.FE57.g_ground/.1809
    pop = mr.population([0., .12], [[0., 3.2e6], [0., 0.]], 30.)
    model = md.Switching.from_hyperfine(dict(V=row['V'], field_t=[1., 1., 0.], shift_mm_s=.3),
                                        pop, [[0., 0., 2.5], [0., 0., -2.5]], a_mhz=a,
                                        applied_field_t=[3., 2., 1.])
    assert abs(np.linalg.norm(row['field_t'])-30.138) < .001
    np.testing.assert_allclose(model.field_t, [np.array([3., 2., 1.])+s*np.array(row['field_t'])
                                              for s in [1., -1.]])
    np.testing.assert_allclose(model.shifts_mm_s, .3)
    np.testing.assert_allclose(model.stationary, pop.equilibrium)
    live = dict(V=row['V'], hfc={'A': a}, isomer_shift_mm_s=None)
    other = md.Switching.from_hyperfine(live, pop, [[0., 0., 2.5], [0., 0., -2.5]],
                                        shift_mm_s=.3, applied_field_t=[3., 2., 1.])
    np.testing.assert_allclose(other.field_t, model.field_t)
    with pytest.raises(ValueError, match='isotope'):
        md.Switching.from_hyperfine(live, pop, np.zeros((2, 3)), shift_mm_s=0.,
                                     isotope=mb.Fe57(mu_ground=.09))


def test_validation():
    q, p = cycle()
    for bad_q, bad_p in ((q.T, p), (-q, p), (q, p[::-1]), (q, p*2), (q, [-1., 1., 1.]),
                         (q+1j, p), (q, p*np.nan)):
        with pytest.raises(ValueError):
            md.Switching(SITES, bad_q, bad_p)
    with pytest.raises(ValueError, match='isotope'):
        md.Switching([dict(SITES[0], isotope=mb.Fe57(q_barn=.18)), *SITES[1:]], q, p)
    with pytest.raises(ValueError, match='uncalibrated'):
        md.Switching([dict(V=ZERO)], [[0.]], [1.])
    with pytest.raises(MemoryError):
        md.Switching(SITES, q, p, memory_mb=.01)
    chain = md.Switching(SITES, q, p)
    with pytest.raises(ValueError):
        chain.spectrum([2.], fwhm_mm_s=0.)
    with pytest.raises(ValueError):
        chain.coherence(-2.e-9)
    with pytest.raises(ValueError):
        chain.spectrum([2.], polarization=[1., 0., 0.])
    with pytest.raises(TypeError):
        md.Switching.from_population(SITES, q)


def test_six_line_magnetic_reversal_with_quadrupole():
    # At B || Vzz each allowed M1 coherence sees a two-state telegraph.
    # Compute every splitting, displacement and intensity without a matrix solver.
    b = 43.1
    center, qs, w = .36, -.127, .78
    iso = mb.FE57
    vzz = 2*qs*iso.mhz_per_mm_s/(iso.q_barn*AU_BARN_TO_MHZ)
    f = mb.MU_N_MHZ_T*b/iso.mhz_per_mm_s
    x = np.linspace(-9., 9., 1501)
    exact = np.zeros_like(x)
    # Ground m = +1/2. Its time-reverse gives the other three lines.
    for m, weight in [(1.5, 3/6), (.5, 2/6), (-.5, 1/6)]:
        a = f*(iso.g_ground*.5-iso.g_excited*m)
        z = .1-1j*(x-center-np.sign(m*m-1.)*qs/2)
        exact += weight*((z+2*w)/(z*(z+2*w)+a*a)).real/np.pi
    sites = [dict(V=np.diag([-.5, -.5, 1.])*vzz, field_t=[0., 0., sign*b], shift_mm_s=center)
             for sign in [1., -1.]]
    chain = md.Switching(sites, ALPHA*w*np.array([[-1., 1.], [1., -1.]]), [.5, .5])
    np.testing.assert_allclose(chain.spectrum(x, fwhm_mm_s=.2), exact, atol=1.e-13, rtol=1.e-13)


def test_infinite_range_area_and_conserved_classes():
    q, p = cycle()
    rates = np.zeros((4, 4))
    rates[:3, :3] = q
    chain = md.Switching([*SITES, ZERO], rates, np.r_[.68*p, .32])
    a, w = np.polynomial.legendre.leggauss(192)
    v = np.tan(np.pi*a/2)
    y = chain.spectrum(v, fwhm_mm_s=1., **CIRCULAR)
    assert np.min(y) > 0
    assert (w @ (y*(1+v*v)))*np.pi/2 == pytest.approx(1., abs=2.e-12)
    active = md.Switching(SITES, q, p).spectrum(v, fwhm_mm_s=1., **CIRCULAR)
    np.testing.assert_allclose(y, .68*active+.32*.5/np.pi/(.25+v*v), atol=1.e-13)
