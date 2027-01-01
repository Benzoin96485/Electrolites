"""Analytic spectra and independent Q-space integrations."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf.data import nist
import pytest
from scipy.spatial.transform import Rotation

from benchmarks import aniso_ins as bench
from electrolites import aniso, aniso_ins as ins, aniso_virtual


def test_copper_analytical_and_experimental_splitting():
    s = bench.copper()
    assert_allclose(s.levels_cm, [0., 298.])
    assert_array_equal(s.sizes, [1, 3])
    q = np.array([0., .5, 1.2, 2.5, 3.9])
    f = s.powder(q, 0.)
    assert_allclose(f.transfer_mev, [-37., 37.], atol=.06)
    assert_allclose(f.intensity_mu_b2[:, 0], 0.)
    assert_allclose(f.intensity_mu_b2[:, 1], 4*(1-np.sinc(q*bench.SEPARATION/np.pi)), atol=1.e-13)
    # Avoid cancellation in 1 - sin(z)/z at long wavelength.
    tiny = s.powder(1.e-9, 0.)
    assert_allclose(tiny.intensity_mu_b2[0, 1], 4*(1.e-9*bench.SEPARATION)**2/6, rtol=1.e-10)
    vectors = np.array([[0., 0., 1.], [1., 0., 0.], [.4, -.2, .12]])
    f = s.crystal(vectors, 0.)
    assert_allclose(f.intensity_mu_b2[:, 1], 4*(1-np.cos(vectors[:, 2]*bench.SEPARATION)), atol=1.e-13)
    for t, fraction in [(77., .012), (300., .418)]:
        p = s.powder(q, t)
        assert_allclose(p.populations[1], fraction, atol=.001)
        ratio = np.exp(-298./(aniso.KB_CM*t))
        assert_allclose(p.intensity_mu_b2[:, 0], p.intensity_mu_b2[:, 1]*ratio, atol=1.e-13)
        elastic = s.powder(0., t, elastic=True)
        assert_allclose(elastic.intensity_mu_b2.sum(), 16/3*p.populations[1])


def test_form_factor_kinematic_window_and_binned_spectrum():
    s = bench.copper()
    q = np.array([.01, 2.5, 8., 21.])
    lines = s.powder(q, 0., factors=bench.radial)
    raw = s.powder(q, 0.)
    assert_allclose(lines.intensity_mu_b2, raw.intensity_mu_b2*bench.radial(q)**2)
    assert_allclose(bench.radial([0.]), 1.)
    assert_allclose(ins.NEUTRON_MEV_A2, 2.07212, atol=1.e-5)
    assert_allclose(ins.BARN_PER_MU_B2, .07263025)
    assert_allclose(lines.cross_section(30.), 0.)
    section = lines.cross_section(80.)
    assert_allclose(section[[0, 3]], 0.)
    k = np.sqrt(1-lines.transfer_mev[-1]/80.)
    assert_allclose(section[1:3, -1], .07263025*k*lines.intensity_mu_b2[1:3, -1])
    sticks = lines.bins([-50., 0., 50.], incident_mev=80.)
    assert_allclose(sticks, section, atol=1.e-15)
    broadened = lines.bins([-50., lines.transfer_mev[-1], 50.], fwhm_mev=.5)
    assert_allclose(broadened, np.repeat(lines.intensity_mu_b2[:, 1:]/2, 2, axis=1))


def test_polarized_single_spin_in_a_field():
    mu = aniso._spin(.5)
    m = aniso.SpinOrbitModel([0., 0.], mu, (2.-aniso.GE)*mu)
    z = [0., 0., 1.]
    s = ins.Scattering.from_model(m, field=z)
    r = s.crystal(z, 0., polarization=z)
    assert_allclose(r.transfer_mev[-1], 2*aniso.MUB_CM*ins.MEV_PER_CM)
    assert_allclose(r.nonflip_mu_b2, 0.)
    assert_allclose(r.plus_minus_mu_b2, [[0., 4.]])
    assert_allclose(r.minus_plus_mu_b2, 0.)
    assert_allclose(r.intensity_mu_b2, [[0., 2.]])
    r = s.crystal([1., 0., 0.], 0., polarization=[0., 1., 0.])
    assert_allclose(r.intensity_mu_b2, [[0., 1.]])
    assert_allclose(r.nonflip_mu_b2, r.intensity_mu_b2)
    assert_allclose(r.plus_minus_mu_b2, 0.)
    assert_allclose(r.minus_plus_mu_b2, 0.)
    with pytest.raises(ValueError, match='zero field'):
        s.powder(1., 7.)


def random_scatterer():
    rng = np.random.default_rng(15)
    w = rng.normal(size=(3, 3, 6, 6))+1j*rng.normal(size=(3, 3, 6, 6))
    w = (w+w.swapaxes(-1, -2).conj())/2
    pos = np.array([[.1, .4, 2.5], [3., 2., -1.], [-.2, 1.6, -4.]])
    return ins.Scattering([0., 0., 1., 3., 3., 3.], w, pos)


def sphere():
    z, w = np.polynomial.legendre.leggauss(27)
    phi = np.arange(64)*2*np.pi/64
    theta = np.sqrt(1-z*z)
    vectors = np.stack([theta[:, None]*np.cos(phi), theta[:, None]*np.sin(phi),
                        z[:, None]*np.ones_like(phi)], axis=-1)
    return vectors.reshape(-1, 3), np.repeat(w/128, 64)


def test_anisotropic_powder_against_orientational_quadrature():
    s = random_scatterer()
    directions, weights = sphere()
    factors = [1., -.7, .3]
    for q in [.03, 1.3, 3.5]:
        r = s.powder(q, 6., elastic=True, factors=factors)
        raw = s.crystal(q*directions, 6., elastic=True, factors=factors)
        assert_allclose(weights @ raw.intensity_mu_b2, r.intensity_mu_b2[0], atol=2.e-12)
    r = s.powder(0., 6., elastic=True, factors=factors)
    total = np.einsum('s,saij->aij', factors, s.moment_mu_b)
    p = np.repeat(r.populations/r.sizes, r.sizes)
    expected = 2/3*np.sum(abs(total)**2*p)
    assert_allclose(r.intensity_mu_b2.sum(), expected)


def test_detailed_balance_and_polarization():
    s = random_scatterer()
    q = np.array([[1., -.3, .1], [2., 1., .6]])
    axis = [1., -.1, .3]
    a = s.crystal(q, 4., polarization=axis, elastic=True)
    b = s.crystal(-q, 4., polarization=axis, elastic=True)
    assert_allclose(a.intensity_mu_b2, a.nonflip_mu_b2+.5*(a.plus_minus_mu_b2+a.minus_plus_mu_b2))
    for k, (i, f) in enumerate(zip(a.initial, a.final)):
        rev, = np.flatnonzero((b.initial == f) & (b.final == i))
        ratio = np.exp(-(s.levels_cm[f]-s.levels_cm[i])/(aniso.KB_CM*4.))
        assert_allclose(a.intensity_mu_b2[:, k]*ratio, b.intensity_mu_b2[:, rev])
        assert_allclose(a.plus_minus_mu_b2[:, k]*ratio, b.minus_plus_mu_b2[:, rev])


def test_gauge_rotation_translation_and_permutation():
    s = random_scatterer()
    rng = np.random.default_rng(28)
    u = np.eye(6, dtype=complex)
    for sl in [slice(0, 2), slice(3, 6)]:
        m = len(u[sl])
        u[sl, sl] = np.linalg.qr(rng.normal(size=(m, m))+1j*rng.normal(size=(m, m)))[0]
    rot = Rotation.from_rotvec([-.3, .1, .4]).as_matrix()
    pos = s.positions_bohr @ rot.T + [7., -2., .5]
    mu = np.einsum('ab,sbij->saij', rot, u.conj().T @ s.moment_mu_b @ u)
    test = ins.Scattering(s.energies_cm, mu[::-1], pos[::-1])
    q = np.array([.7, .3, 2.4])
    pol = np.array([.4, -.3, .1])
    opts = dict(elastic=True)
    a = s.crystal(q, 9., polarization=pol, factors=[1., .8, .5], **opts)
    b = test.crystal(rot @ q, 9., polarization=rot @ pol, factors=[.5, .8, 1.], **opts)
    for key in ('intensity_mu_b2', 'nonflip_mu_b2', 'plus_minus_mu_b2', 'minus_plus_mu_b2'):
        assert_allclose(getattr(a, key), getattr(b, key), rtol=5.e-13)
    assert_allclose(s.powder([1., 2.], 9., **opts).intensity_mu_b2,
                    test.powder([1., 2.], 9., **opts).intensity_mu_b2)


def test_downfolded_local_moments():
    spin = aniso._spin(1)
    order = [0, 2, 1]
    m = aniso.SpinOrbitModel([0., 0., 30.], spin[:, order][:, :, order], spin*0.)
    sites = [aniso.Center(m, 3, [0., 0., z]) for z in (0., 6.)]
    edges = [(0, 1, -.3)]
    reduction = aniso_virtual.downfold(sites, [2, 2], edges)
    eff = ins.Scattering.from_effective(reduction, [s.position for s in sites])
    assert_allclose(eff.energies_cm, reduction.levels_cm-reduction.levels_cm[0])
    direct = ins.Scattering.from_model(reduction.model())
    assert_allclose(eff.powder(0., 5., elastic=True).intensity_mu_b2,
                    direct.powder(0., 5., elastic=True).intensity_mu_b2, atol=1.e-13)


def test_native_dimer_columns():
    results = list(bench.compare())
    assert len(results) == 5
    assert max(err for _, err, _ in results) < 1.e-11
    assert max(err for _, _, err in results) < 4.e-9


def test_co_cluster_limit_and_anisotropic_interference():
    from benchmarks import aniso_virtual as virtual

    sites, exchange, dip = virtual.setup(virtual._models(), virtual.CASES['bb44d'])
    pair = ins.Scattering.from_centers(sites, exchange, dipolar=dip)
    single = ins.Scattering.from_model(aniso.couple(sites, exchange, dipolar=dip, excited=False))
    options = dict(elastic=True)
    a = pair.powder([0., 1.8], 8., **options)
    b = single.powder(0., 8., **options)
    assert_allclose(a.intensity_mu_b2[0], b.intensity_mu_b2[0], atol=2.e-11)
    assert abs(a.intensity_mu_b2[1]-a.intensity_mu_b2[0]).max() > .5
    directions, weights = sphere()
    sampled = pair.crystal(1.8*directions, 8., **options)
    assert_allclose(weights @ sampled.intensity_mu_b2, a.intensity_mu_b2[1], atol=2.e-12)


@pytest.mark.parametrize('pressure,cold', [(0., .55325), (17., .571188)])
def test_mn_dimer_pressure(pressure, cold):
    s = bench.manganese(pressure)
    assert len(s.energies_cm) == 100
    # Independent fixed-total-M Hamiltonian. Work directly in micro-eV.
    m = np.arange(-4.5, 5.)
    j = 7.3+.20*pressure
    d = -62.2-.037*pressure
    b = -.0071+.000022*pressure
    ss = 4.5*5.5

    def axial(x):
        return d*x*x + b*(35*x**4+(25-30*ss)*x*x)

    def ground(total):
        a = m[abs(total-m) <= 4.5]
        z = total-a
        diag = axial(a)+axial(z)+j*a*z
        off = .5*j*np.sqrt((ss-a[:-1]*(a[:-1]+1))*(ss-z[:-1]*(z[:-1]-1)))
        return np.linalg.eigvalsh(np.diag(diag)+np.diag(off, 1)+np.diag(off, -1))[0]

    loss, weights = bench.self_lines(s, 0.)
    assert_allclose(loss[weights.argmax()], cold, atol=1.e-6)
    assert_allclose(loss[weights.argmax()], (ground(1)-ground(0))*.001, atol=1.e-9)
    if pressure == 0.:
        assert abs(loss[weights.argmax()]-.55) < .005
    hot_loss, hot_weight = bench.self_lines(s, 3.5)
    # The M = 9 to M = 8 transitions have exact exchange shifts 0
    # and -9J for the symmetric and antisymmetric final state.
    bare = axial(4.5-1)-axial(4.5)
    for shift in (0., -9*j):
        mask = abs(hot_loss-.001*(bare+shift)) < 1.e-9
        assert hot_weight[mask].sum() > 1.


def test_limiting_degeneracy_and_validation():
    one = bench.copper(0.)
    assert_array_equal(one.sizes, [4])
    empty = one.powder([0., 1.], 0.)
    assert empty.intensity_mu_b2.shape == (2, 0)
    assert_allclose(empty.bins([-1., 1.]), 0.)
    assert_allclose(empty.bins([-1., 1.], fwhm_mev=.2), 0.)
    assert_allclose(one.powder(0., 0., elastic=True).intensity_mu_b2, [[4.]])
    for bad in ([-1., 1.], [np.nan], [[1.]], []):
        with pytest.raises(ValueError):
            one.powder(bad, 10.)
    for bad in ([0., 0., 0.], [1., 2.], [[1., 0., 0.], [0., 0., 0.]]):
        with pytest.raises(ValueError):
            one.crystal(bad, 4.)
    with pytest.raises(ValueError):
        one.crystal([1., 0., 0.], 0., polarization=[0., 0., 0.])
    with pytest.raises(ValueError):
        one.powder(1., -2.)
    with pytest.raises(ValueError):
        one.powder([0., 1.], 0., factors=[1., 1., 1.])
    with pytest.raises(ValueError):
        empty.cross_section(2., channel='plus_minus')
    with pytest.raises(ValueError):
        empty.cross_section(0.)
    with pytest.raises(ValueError):
        empty.bins([0., 0., 1.])
    with pytest.raises(ValueError):
        ins.form_factor(2., [1., 2.])
    with pytest.raises(ValueError):
        ins.Scattering([2., 1.], np.zeros((1, 3, 2, 2)), [[0., 0., 0.]])
    with pytest.raises(ValueError):
        ins.Scattering([1., 2.], np.zeros((1, 3, 2, 2)), [[0., 0.]])


def test_bins_preserve_weak_lines_and_include_last_endpoint():
    a = bench.copper().powder(1., 0.)
    x, y = a.transfer_mev
    synthetic = replace(a, intensity_mu_b2=np.array([[1., 1.e-25]]))
    assert_array_equal(synthetic.bins([x, 0., y]), [[1., 1.e-25]])
    assert_array_equal(synthetic.bins([x, 0., y, y+1.]), [[1., 0., 1.e-25]])
    assert_array_equal(synthetic.bins([0., y+1.]), [[1.e-25]])
    assert_array_equal(synthetic.bins([x+1., y-1.]), [[0.]])
    for cap in [0, np.nan, False, 3.5, 3]:
        with pytest.raises(ValueError, match='max_states'):
            ins.Scattering.from_centers(bench.copper_sites(), max_states=cap)


def test_polarization_with_explicit_neutron_spinor():
    # Compute <out|sigma.M_perp|in> without building a transverse frame.
    s = random_scatterer()
    q = np.array([.7, -.6, .5])
    axis = np.array([.1, -.8, .4])
    r = s.crystal(q, 2., polarization=axis, elastic=True)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    _, spinors = np.linalg.eigh(np.einsum('a,aij->ij', axis, pauli))
    phase = np.exp(1j*nist.BOHR*(s.positions_bohr @ q))
    tensor = np.eye(3)-np.outer(q, q)/(q @ q)
    amplitudes = np.einsum('aij,ab,k,kbmn->ijmn', spinors.conj().T @ pauli @ spinors,
                            tensor, phase, s.moment_mu_b)
    offsets = np.r_[0, np.cumsum(s.sizes)]
    for n, (i, f) in enumerate(zip(r.initial, r.final, strict=True)):
        fi = amplitudes[:, :, offsets[f]:offsets[f+1], offsets[i]:offsets[i+1]]
        weights = (abs(fi)**2).sum(axis=(2, 3))*r.populations[i]/r.sizes[i]
        assert_allclose(weights, [[r.nonflip_mu_b2[0, n], r.plus_minus_mu_b2[0, n]],
                                  [r.minus_plus_mu_b2[0, n], r.nonflip_mu_b2[0, n]]])
