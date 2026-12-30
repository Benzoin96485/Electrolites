"""Finite-field, determinant and exact free-spin tests of the projected manifold."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf
from pyscf.data import nist

from benchmarks.soc_magnetism import CHOICE, MU, RADICAL, SCALE, compare, reference
from electrolites import qdpt, soc_magnetism, soc_response, somf


@pytest.fixture(scope='module')
def triplet():
    return soc_response.multiplet_space(reference())


@pytest.fixture(scope='module')
def doublet():
    return soc_response.multiplet_space(reference(True))


@pytest.mark.parametrize('model', ['tda', 'projected_hf'])
def test_signed_determinants_and_matrix_exponential(triplet, doublet, model):
    for space, opts in ((triplet, CHOICE), (doublet, RADICAL)):
        kw = dict(**opts, somf_device='cpu', energy_model=model)
        plain = space.project(**kw)
        out = space.project(**kw, magnetic=True)
        assert isinstance(out, soc_magnetism.MagneticMultiplets)
        assert not hasattr(plain, 'spin')
        assert_allclose(out.soc, plain.soc, atol=1.e-16)
        assert_allclose(out.energies, plain.energies, atol=1.e-15)
        errors = compare(space, out)
        assert max(errors.values()) < 1.e-9
        assert max(errors[k] for k in ('spin', 'orbital', 'momentum', 'zeeman')) < 1.e-11
        assert_allclose(out.weights.sum(0), 1., atol=2.e-14)
        assert_allclose(out.weights.sum(1), np.sqrt(1+4*out.s2), atol=2.e-13)
        assert_allclose(out.spin[0] @ out.spin[1]-out.spin[1] @ out.spin[0],
                        1j*out.spin[2], atol=1.e-14)
        assert_allclose(out.zeeman(), out.zeeman().conj().transpose(0, 2, 1), atol=1.e-14)


def test_spin_one_closed_form(triplet):
    """An uncoupled triplet and excited singlet include the dark-state weight."""
    out = triplet.project(lower=2, method='zeff', zeff=[0.]*3, magnetic=True)
    assert_allclose(out.orbital, 0., atol=1.e-15)
    assert_allclose(out.soc, 0.)
    e1 = out.spin_free[-1]
    assert e1 > 0.
    g = nist.G_ELECTRON
    b = 4.1
    for t in (1.7, 8.e4):
        kt = nist.BOLTZMANN*t/nist.HARTREE2J
        r = out.magnetic_response(t, [0., 0., b])
        x = MU*g*b/kt
        z = 1.+2.*np.cosh(x)+np.exp(-e1/kt)
        m = 2.*np.sinh(x)/z
        chi_long = SCALE*MU*g*g/kt*(2.*np.cosh(x)/z-m*m)
        chi_trans = SCALE*g*m/b
        assert_allclose(r.free_energy_eh, -kt*np.log(z), atol=3.e-16)
        assert_allclose(r.moment_mu_b, [0., 0., g*m], atol=1.e-15)
        assert_allclose(r.susceptibility_cm3_mol, np.diag([chi_trans, chi_trans, chi_long]),
                        atol=1.e-14, rtol=0.)
        r = out.magnetic_response(t)
        chi = SCALE*MU*g*g/kt*2./(3.+np.exp(-e1/kt))
        assert_allclose(r.susceptibility_cm3_mol, chi*np.eye(3), atol=1.e-14)
        assert_allclose(out.powder_moment(t, b, 3), g*m, atol=2.e-15)
    fit = out.spin_hamiltonian()
    assert_allclose(fit.g, g*np.eye(3), atol=1.e-14)
    assert_allclose(fit.zfs.tensor_cm, 0.)
    # Saturation still has a nonzero transverse response.
    r = out.magnetic_response(.005, [0., 0., b])
    assert_allclose(r.moment_mu_b, [0., 0., g], atol=1.e-14)
    assert_allclose(r.susceptibility_cm3_mol, np.diag([SCALE*g/b]*2+[0.]), atol=1.e-14)


def test_cartesian_response_and_derivatives(triplet):
    out = triplet.project(**CHOICE, magnetic=True, energy_model='projected_hf')
    b = np.array([1.4, -.5, .83])
    t = 3.7
    r = out.magnetic_response(t, b)
    old = qdpt._magnetic_response(out.energies, out.zeeman(), t, b)
    assert_allclose(old.susceptibility_cm3_mol, r.susceptibility_cm3_mol, atol=5.e-14)
    assert_allclose(r.susceptibility_cm3_mol, r.susceptibility_cm3_mol.T, atol=2.e-15)
    assert np.linalg.eigvalsh(r.susceptibility_cm3_mol).min() > 0.
    assert_allclose(r.populations.sum(), 1., atol=2.e-15)
    step = 2.e-3
    directions = np.eye(3)
    fields = np.vstack([b+h*step*directions for h in (1., -1., 2., -2.)])
    scan = out.field_scan([t, 2*t], fields, batch_size=5)

    def derivative(x):
        p, m, pp, mm = np.split(x[0], 4)
        return (8*(p-m)-(pp-mm))/(12*step)

    assert_allclose(-derivative(scan.free_energy_eh)/MU, r.moment_mu_b, atol=5.e-7)
    assert_allclose(derivative(scan.moment_mu_b).T*SCALE, r.susceptibility_cm3_mol,
                    atol=2.e-7, rtol=0.)
    reversed_field = out.magnetic_response(t, -b)
    assert_allclose(reversed_field.moment_mu_b, -r.moment_mu_b, atol=3.e-10)
    assert_allclose(reversed_field.susceptibility_cm3_mol, r.susceptibility_cm3_mol, atol=1.e-10)


def test_kramers_slopes_and_unitary_freedom(doublet):
    out = doublet.project(**RADICAL, magnetic=True, energy_model='projected_hf')
    g, axes = out.kramers_g()
    fit = out.spin_hamiltonian()
    assert_allclose(g, fit.principal_g, atol=1.e-12)
    assert fit.min_weight > .999 and fit.zfs is None and fit.g_residual < 1.e-11
    assert_allclose(fit.g @ fit.g.T, (axes*g**2) @ axes.T, atol=2.e-13)
    assert_allclose(np.linalg.det(axes), 1., atol=1.e-14)
    slopes = out.field_scan([4.], .005*axes.T)
    assert_allclose(np.diff(slopes.levels_eh[:, :2]).ravel()/(MU*.005), g, atol=2.e-7, rtol=0.)
    rng = np.random.default_rng(154)
    u = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
    changed = out.vectors.copy()
    changed[:, :2] = changed[:, :2] @ u
    rot = replace(out, vectors=changed)
    assert_allclose(rot.kramers_g()[0], g, atol=2.e-13)
    assert_allclose(rot.spin_hamiltonian().g, fit.g, atol=2.e-13)


def test_triplet_fit_and_polar_map(triplet):
    out = triplet.project(**CHOICE, magnetic=True)
    fit = out.spin_hamiltonian()
    zfs = out.zfs()
    assert fit.min_weight > .999 and zfs.min_weight == fit.min_weight
    assert fit.isolation_eh > .01 and fit.g_residual < 1.e-10
    assert_allclose(np.trace(zfs.tensor_cm), 0., atol=1.e-14)
    assert_allclose(np.linalg.det(zfs.axes), 1., atol=1.e-14)
    assert_allclose(zfs.tensor_cm, fit.zfs.tensor_cm)
    assert_allclose(np.linalg.eigvalsh(zfs.effective_cm),
                    out.levels_cm[:3]-out.levels_cm[:3].mean(), atol=1.e-13)
    a = out.vectors[:3, :3]
    w, u = np.linalg.eigh(a @ a.conj().T)
    q = (u/np.sqrt(w)) @ u.conj().T @ a
    assert_allclose(fit.zeeman, q @ out.zeeman()[:, :3, :3] @ q.conj().T, atol=1.e-13)
    # First-order Zeeman and quadratic splitting reproduce the isolated manifold.
    assert_allclose(fit.zeeman, np.einsum('ab,bij->aij', fit.g, out.spin[:, :3, :3]), atol=1.e-11)
    assert zfs.residual_cm < 2.e-10


def test_powder_and_rigid_rotation(triplet):
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_rotvec([.21, .5, -.66]).as_matrix()
    orig = triplet._mol
    coords = orig.atom_coords() @ rotation.T+np.array([.2, -.1, 2.])
    mol = orig.set_geom_(coords, unit='Bohr', inplace=False)
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    kw = dict(**CHOICE, magnetic=True, energy_model='projected_hf', somf_device='cpu')
    a = triplet.project(**kw)
    b = soc_response.projected_multiplets(mf, **kw)
    t, f = 1.2, np.array([1.3, -.8, 2.1])
    r1, r2 = a.magnetic_response(t, f), b.magnetic_response(t, rotation @ f)
    assert_allclose(r2.moment_mu_b, rotation @ r1.moment_mu_b, atol=2.e-8)
    assert_allclose(r2.susceptibility_cm3_mol,
                    rotation @ r1.susceptibility_cm3_mol @ rotation.T, atol=2.e-8)
    h1, h2 = a.spin_hamiltonian(), b.spin_hamiltonian()
    assert_allclose(h2.g, rotation @ h1.g @ rotation.T, atol=2.e-8)
    assert_allclose(h2.zfs.tensor_cm, rotation @ h1.zfs.tensor_cm @ rotation.T, atol=1.e-8)
    p = a.powder_response([t, 4.], [0., 7.], order=7)
    assert_allclose(p.susceptibility_cm3_mol[0, 0], a.magnetic_response(t).isotropic_cm3_mol,
                    atol=5.e-13)
    assert_allclose(p.moment_mu_b[0, 1], b.powder_moment(t, 7., order=9), atol=2.e-8)


def test_two_singlet_van_vleck_term():
    """Temperature-independent response survives at T→0 despite no diagonal moment."""
    energy = np.array([0., .01])
    z = np.zeros((3, 2, 2), complex)
    z[0] = [[0., 1.j], [-1.j, 0.]]
    t = np.array([.001, 100., 1.e6])
    result = soc_magnetism._scan(np, energy, z, t, np.zeros((1, 3)), 1)
    kt = t*nist.BOLTZMANN/nist.HARTREE2J
    exact = 2.*SCALE*MU*np.tanh(.5*energy[1]/kt)/energy[1]
    assert_allclose(result.moment_mu_b, 0., atol=1.e-15)
    assert_allclose(result.susceptibility_cm3_mol[:, 0, 0, 0], exact, atol=1.e-15)
    assert_allclose(result.susceptibility_cm3_mol[:, 0, 1:], 0., atol=1.e-15)


def test_higher_rank_terms_visible_in_residual(triplet):
    raw = triplet.project(lower=2, method='1e', magnetic=True)
    spin = qdpt._spin(2.)
    m = np.arange(2., -3., -1.)
    h = 1.e-6*(m**4-2*m**2)
    order = np.argsort(h)
    angular = np.zeros_like(spin)
    angular[2] = np.diag(.1*m**3)
    # A synthetic isolated quintet with rank-three Zeeman and rank-four splittings.
    out = replace(raw, labels=tuple((1, 2., x) for x in m), roots=((1, 1),),
                  spin=spin, orbital=angular, momentum=np.zeros_like(spin), energies=h[order],
                  spin_free=np.zeros(5), vectors=np.eye(5)[:, order])
    fit = out.spin_hamiltonian()
    expected = np.diag([0., 0., .1*sum(m**4)/sum(m**2)])+nist.G_ELECTRON*np.eye(3)
    assert_allclose(fit.g, expected, atol=2.e-14)
    assert fit.zfs.residual_cm > .01 and fit.g_residual > .01
    assert fit.min_weight == 1.


def test_guards_and_projection_boundaries(triplet, doublet):
    out = triplet.project(**CHOICE, magnetic=True)
    with pytest.raises(ValueError, match='boolean'):
        triplet.project(lower=2, magnetic='yes')
    with pytest.raises(ValueError, match='Kramers'):
        out.kramers_g(tol=1.e-10)
    with pytest.raises(ValueError, match='isolated'):
        doublet.project(**RADICAL, magnetic=True).kramers_g(first=1)
    with pytest.raises(ValueError, match='S >= 1'):
        doublet.project(**RADICAL, magnetic=True).zfs()
    with pytest.raises(ValueError, match='nonzero spin'):
        out.spin_hamiltonian(parent=3)
    with pytest.raises(ValueError, match='insufficient parent weight'):
        out.spin_hamiltonian(parent=1)
    shifted = out.spin_free.copy()
    shifted[3:6] = shifted[0]
    with pytest.raises(ValueError, match='degenerate group'):
        replace(out, spin_free=shifted).zfs()
    for bad in (dict(parent=20), dict(parent=True), dict(first=-1), dict(first=25), dict(tol=0.),
                dict(tol=np.inf), dict(min_weight=.0), dict(min_weight=1.01)):
        with pytest.raises(ValueError):
            out.spin_hamiltonian(**bad)
    for bad in (1.j, [1., 1., 1.j], [1., np.nan, 1.], 'giao', True):
        with pytest.raises(ValueError):
            out.zeeman(bad)
    for bad in (-1., 0., np.nan, True, [1.]):
        with pytest.raises(ValueError):
            out.magnetic_response(bad)
    for bad in (dict(batch_size=0), dict(batch_size=True), dict(device='x')):
        with pytest.raises(ValueError):
            out.field_scan([1.], [[0., 0., 0.]], **bad)
    for bad in ([[0., 0.]], [], [1., 0., 0.], [[0., 0., np.inf]]):
        with pytest.raises(ValueError):
            out.field_scan([1.], bad)
    for order in (0, 2, 4, 5.5, True):
        with pytest.raises(ValueError):
            out.powder_response([1.], [0.], order=order)


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
@pytest.mark.parametrize('radical', [False, True])
def test_gpu_operators_and_thermal_batch(radical):
    mf = reference(radical)
    opts = RADICAL if radical else CHOICE
    kw = dict(**opts, energy_model='projected_hf', magnetic=True)
    cpu = soc_response.projected_multiplets(mf, **kw, somf_device='cpu')
    space = soc_response.multiplet_space(mf.to_gpu())
    gpu = space.project(**kw, somf_device='gpu')
    assert max(compare(space, gpu).values()) < 1.e-9
    assert_allclose(gpu.spin_hamiltonian().g, cpu.spin_hamiltonian().g, atol=2.e-8)
    if not radical:
        assert_allclose(gpu.zfs().tensor_cm, cpu.zfs().tensor_cm, atol=1.e-8)
    t = np.array([.75, 3., 300.])
    b = np.vstack(([0., 0., 0.], np.random.default_rng(1).normal(size=(20, 3))))
    a = cpu.field_scan(t, b)
    g = gpu.field_scan(t, b, batch_size=8)
    assert g.device == 'gpu'
    assert_allclose(a.levels_eh, g.levels_eh, atol=5.e-10)
    assert_allclose(a.populations, g.populations, atol=2.e-8, rtol=0.)
    assert_allclose(a.moment_mu_b, g.moment_mu_b, atol=2.e-8, rtol=0.)
    assert_allclose(a.susceptibility_cm3_mol, g.susceptibility_cm3_mol, atol=2.e-8, rtol=0.)
    p = gpu.powder_response(t, [0., 1., 7.])
    assert_allclose(p.moment_mu_b, cpu.powder_response(t, [0., 1., 7.]).moment_mu_b, atol=2.e-8)


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
def test_gpu_full_projection_rank():
    space = soc_response.multiplet_space(reference().to_gpu())
    out = space.project(range(1, 23), lower=range(1, 21), higher=range(1, 7), magnetic=True,
                        method='1e', energy_model='projected_hf', drop_linear=True)
    assert len(out.energies) == 118
    b = np.array([[0., 0., 0.], [0., .1, 3.], [2., 1., 5.]])
    a = out.field_scan([1., 10.], b, device='cpu')
    g = out.field_scan([1., 10.], b, device='gpu')
    assert_allclose(g.levels_eh, a.levels_eh, atol=5.e-11, rtol=0.)
    assert_allclose(g.moment_mu_b, a.moment_mu_b, atol=1.e-7, rtol=0.)
    assert_allclose(g.susceptibility_cm3_mol, a.susceptibility_cm3_mol, atol=1.e-7, rtol=0.)


def test_origin_and_reference_weight(doublet):
    out = doublet.project(**RADICAL, magnetic=True)
    center = np.average(doublet._mol.atom_coords(), weights=doublet._mol.atom_charges(), axis=0)
    assert_allclose(out.origin, center)
    assert_allclose(out.angular_momentum(center), out.orbital)
    shifted = center+[1., -2., .5]
    assert np.max(abs(out.angular_momentum(shifted)-out.orbital)) > 1.e-3
    # Directly rebuild the AO angular-momentum matrix about this new origin.
    errors = compare(doublet, out, origin=shifted)
    assert errors['orbital'] < 2.e-13
    assert errors['zeeman'] < 2.e-13
    with pytest.raises(ValueError, match='insufficient parent weight'):
        out.spin_hamiltonian(min_weight=1.)
    with pytest.raises(ValueError, match='spin weight'):
        doublet.project(states=[1, 2, 3], magnetic=True)


@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not somf._have_gpu(), reason='needs a GPU'))])
def test_uks_projected_mcol(gpu):
    from pyscf import dft
    mf = dft.UKS(reference().mol, xc='pbe0')
    mf.grids.level = 0
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    space = soc_response.multiplet_space(mf.to_gpu() if gpu else mf, collinear='mcol')
    out = space.project(states=2, lower=2, higher=1, magnetic=True, somf_device='cpu')
    assert max(compare(space, out).values()) < 1.e-9
    assert out.spin_hamiltonian().min_weight > .99


def test_powder_blocks_cross_field_boundaries(triplet, monkeypatch):
    out = triplet.project(**CHOICE, magnetic=True)
    args = ([3., 300.], [-1., 0., 4., 7.])
    full = out.powder_response(*args, order=5)
    # Three directions per block, smaller than a complete 14-point sphere.
    monkeypatch.setattr(soc_magnetism, '_POWDER_BYTES', 1900)
    small = out.powder_response(*args, order=5)
    assert_allclose(small.moment_mu_b, full.moment_mu_b, atol=2.e-14)
    assert_allclose(small.susceptibility_cm3_mol, full.susceptibility_cm3_mol, atol=2.e-14)
