"""Projected two-electron SSC and the resulting thermal state interaction."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from benchmarks.soc_magnetism import CHOICE, MU, RADICAL, SCALE, reference
from benchmarks.soc_multiplets import pure_model
from benchmarks.soc_projected_ssc import compare, explicit, matched
from benchmarks.soc_projection import CH2
from electrolites import soc_response, somf

GPU = pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')


@pytest.fixture(scope='module')
def triplet():
    return soc_response.multiplet_space(reference())


@pytest.fixture(scope='module')
def doublet():
    return soc_response.multiplet_space(reference(True))


@pytest.mark.parametrize('model', ['tda', 'projected_hf'])
def test_full_fock_and_finite_field(triplet, doublet, model):
    for space, opts in ((triplet, CHOICE), (doublet, RADICAL)):
        out = space.project(**opts, spin_spin='full', magnetic=True,
                            energy_model=model, somf_device='cpu')
        errors = compare(space, out)
        assert errors['ssc'] < 2.e-16 and errors['h'] < 2.e-15
        assert max(errors.values()) < 2.e-9
        assert_allclose(out.ssc, out.ssc.conj().T, atol=1.e-17)
        assert_allclose(out.hamiltonian @ out.vectors, out.vectors*out.energies, atol=1.e-14)
        _, s, m = np.array(out.labels).T
        forbidden = (s[:, None]+s < 2) | (abs(m[:, None]-m) > 2)
        assert_allclose(out.ssc[forbidden], 0., atol=1.e-17)
        if space is doublet:
            assert_allclose(out.energies[::2], out.energies[1::2], atol=1.e-14)
            with pytest.raises(ValueError, match='S >= 1'):
                out.spin_spin_zfs()
        else:
            assert out.spin_spin_zfs().residual_cm < 1.e-13
            assert out.zfs().min_weight > .99
            assert_allclose(np.trace(out.spin_spin_zfs().tensor_cm), 0., atol=1.e-14)


def test_stretched_pairs_and_subspace_rotation():
    space = pure_model()
    kw = dict(states=[1, 2], lower=[1, 2], higher=[1, 2], method='1e')
    full = space.project(**kw, spin_spin='full')
    assert_allclose(full.ssc, explicit(space, full), atol=1.e-16, rtol=0.)
    _, spin, _ = np.array(full.labels).T
    delta = abs(spin[:, None]-spin)
    for k in (0, 1, 2):
        assert abs(full.ssc[delta == k]).max() > 1.e-10
    same = space.project(**kw, spin_spin='same_spin')
    assert_allclose(same.ssc, full.ssc*(delta == 0), atol=1.e-17)
    assert abs(same.ssc[:3, 3:9]).max() > 1.e-10
    # Real phase flips plus orthogonal rotations of independent degenerate groups.
    rng = np.random.default_rng(8123)
    sectors, maps = {}, [np.eye(3)]
    for k, sec in space.sectors.items():
        q = np.linalg.qr(rng.standard_normal((2, 2)))[0]
        sectors[k] = replace(sec, _x=q @ sec._x)
        maps.append(np.kron(q, np.eye(int(2*sec.spin+1))))
    rotated = replace(space, sectors=sectors).project(**kw, spin_spin='full')
    u = block_diag(*maps)
    assert_allclose(rotated.ssc, u @ full.ssc @ u.T, atol=1.e-16)
    assert_allclose(rotated.energies, full.energies, atol=1.e-14)
    with pytest.raises(ValueError, match='degenerate'):
        full.spin_spin_zfs(1)


def test_interaction_modes_and_switches(triplet):
    kw = dict(**CHOICE, method='1e', magnetic=True)
    base = triplet.project(**kw)
    assert base.ssc is None
    with pytest.raises(ValueError, match='spin_spin'):
        base.spin_spin_zfs()
    with pytest.raises(ValueError, match='spin_spin'):
        base.with_interactions('both')
    full = triplet.project(**kw, spin_spin='full')
    scalar = full.with_interactions('ssc')
    assert_allclose(scalar.hamiltonian, np.diag(full.spin_free)+full.ssc)
    assert_allclose(scalar.dipoles, scalar.vectors.conj().T @ full.unmixed_dipoles @ scalar.vectors)
    assert full.metadata['interactions'] == 'both'
    so = scalar.with_interactions('soc')
    assert_allclose(so.hamiltonian, base.hamiltonian, atol=1.e-17)
    assert_allclose(so.energies, base.energies, atol=1.e-15)
    assert_allclose(so.zfs().tensor_cm, base.zfs().tensor_cm, atol=1.e-11)
    assert_allclose(so.lines(100.)['f_length'], base.lines(100.)['f_length'], atol=1.e-13)
    assert_allclose(so.with_interactions('both').energies, full.energies, atol=1.e-15)
    assert_allclose(full.socc_cm, base.socc_cm, atol=1.e-14)
    assert_allclose(scalar.spin_spin_zfs().tensor_cm, full.spin_spin_zfs().tensor_cm)
    g = triplet.project(**kw, spin_spin='full', g_factor=2.)
    assert_allclose(g.ssc, full.ssc*(2./nist.G_ELECTRON)**2, atol=1.e-17)
    assert_allclose(g.soc, full.soc, atol=1.e-17)
    with pytest.raises(ValueError, match='interactions'):
        scalar.with_interactions('ssc+soc')
    for parent in (-1, 88, .1, True):
        with pytest.raises(ValueError, match='parent'):
            scalar.spin_spin_zfs(parent)


def test_blocking_quadrature_and_guards(triplet, doublet):
    kw = dict(**CHOICE, method='1e', spin_spin='full')
    out = triplet.project(**kw)
    more = triplet.project(**kw, ssc_memory_mb=.32, points=7)
    assert more.metadata['ssc_batch'] < 7
    assert more.metadata['ssc_tiles'] > 1
    assert more.metadata['ssc_workspace_mb'] <= .32
    assert_allclose(more.ssc, out.ssc, rtol=0., atol=1.e-16)
    with pytest.raises(MemoryError, match='one shell'):
        triplet.project(**kw, ssc_memory_mb=.001)
    for key, val in [('spin_spin', True), ('spin_spin', 'direct'), ('g_factor', -1.),
                     ('g_factor', True), ('g_factor', np.nan), ('ssc_memory_mb', 0.),
                     ('ssc_memory_mb', np.inf)]:
        with pytest.raises(ValueError, match=key):
            triplet.project(**dict(kw, **{key: val}))
    # No admissible rank-two transition. Do not spend an integral tile.
    dark = doublet.project(states=1, spin_spin='full', method='1e', ssc_memory_mb=.001)
    assert dark.metadata['ssc_tiles'] == 0
    assert_allclose(dark.ssc, 0.)


def test_rank_reduction_and_spin_projection(triplet):
    kw = dict(lower=range(1, 21), method='1e', spin_spin='full', energy_model='projected_hf')
    with pytest.raises(ValueError, match='linear dependence'):
        triplet.project(**kw)
    out = triplet.project(**kw, drop_linear=True)
    assert out.transform.shape == (21, 20)
    assert_allclose(out.ssc, explicit(triplet, out), atol=2.e-16)


def test_rotated_tensor_and_finite_differences(triplet):
    rot = Rotation.from_rotvec([.31, -.75, .22]).as_matrix()
    mol = triplet._mol
    new = mol.set_geom_(mol.atom_coords() @ rot.T+[.2, -.3, 2.], unit='Bohr', inplace=False)
    mf = scf.UHF(new).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    kw = dict(**CHOICE, magnetic=True, spin_spin='full', somf_device='cpu')
    a = triplet.project(**kw)
    b = soc_response.projected_multiplets(mf, **kw)
    for name in ('zfs', 'spin_spin_zfs'):
        d = getattr(a, name)().tensor_cm
        assert_allclose(getattr(b, name)().tensor_cm, rot @ d @ rot.T, atol=2.e-8, rtol=0.)
    t, field = 1.2, np.array([.8, -.5, .3])
    obs = a.magnetic_response(t, field)
    turned = b.magnetic_response(t, rot @ field)
    assert_allclose(turned.moment_mu_b, rot @ obs.moment_mu_b, atol=2.e-8)
    h = .002
    scan = a.field_scan([t], np.vstack([field+i*h*np.eye(3) for i in (1., -1., 2., -2.)]))

    def deriv(x):
        p, m, pp, mm = np.split(x[0], 4)
        return (8*(p-m)-(pp-mm))/(12*h)

    assert_allclose(-deriv(scan.free_energy_eh)/MU, obs.moment_mu_b, atol=5.e-7)
    assert_allclose(deriv(scan.moment_mu_b).T*SCALE, obs.susceptibility_cm3_mol, atol=5.e-7)


@pytest.mark.parametrize('name', ['ch2', 'h2cn'])
def test_orca7_pure_determinants_and_scf(name):
    fit, ref, direct, _ = matched(name)
    assert_allclose(fit.tensor_cm, direct, atol=1.e-10, rtol=0.)
    assert_allclose(fit.D_cm, ref['D_cm'], atol=5.1e-7, rtol=0.)
    assert_allclose(fit.tensor_cm, ref['tensor_cm'], atol=5.1e-7, rtol=0.)


@GPU
@pytest.mark.parametrize('uks', [False, True])
def test_a100(uks):
    if uks:
        mf = dft.UKS(gto.M(atom=CH2, basis='sto-3g', spin=2, verbose=0), xc='pbe0')
        mf.grids.level = 0
        mf.run(conv_tol=1.e-12)
        selection = dict(states=2, lower=2, higher=1)
    else:
        mf = reference()
        selection = CHOICE
    kw = dict(**selection, spin_spin='full', magnetic=True, ssc_memory_mb=.32)
    opt = dict(collinear='mcol' if uks else 'col')
    space = soc_response.multiplet_space(mf.to_gpu(), **opt)
    gpu = space.project(**kw, somf_device='gpu')
    cpu = soc_response.projected_multiplets(mf, **kw, somf_device='cpu', **opt)
    assert gpu.metadata['ssc_backend'] == 'gpu' and gpu.metadata['ssc_tiles'] > 1
    assert_allclose(gpu.ssc, explicit(space, gpu), atol=2.e-16)
    assert_allclose(gpu.energies, cpu.energies, atol=2.e-8, rtol=0.)
    assert_allclose(gpu.spin_spin_zfs().tensor_cm, cpu.spin_spin_zfs().tensor_cm, atol=2.e-8)
    field = [1.2, .33, -.25]
    for key in ('soc', 'ssc', 'both'):
        a = cpu.with_interactions(key).magnetic_response(4., field)
        b = gpu.with_interactions(key).magnetic_response(4., field)
        assert_allclose(a.moment_mu_b, b.moment_mu_b, atol=1.e-7)
        assert_allclose(a.susceptibility_cm3_mol, b.susceptibility_cm3_mol, atol=1.e-7)


def test_isolated_reference(triplet, monkeypatch):
    from electrolites import _soc_multiplets as sm

    def reject(*args, **kwargs):
        raise AssertionError('isolated projection should not solve TDA')

    mf = reference()
    monkeypatch.setattr(sm, '_sector', reject)
    with pytest.raises(ValueError, match='at least one'):
        soc_response.projected_multiplets(mf)
    with pytest.raises(ValueError, match='at least one'):
        triplet.project()
    with pytest.raises(ValueError, match='distinct changes'):
        soc_response.multiplet_space(mf, changes=[])
    opts = dict(method='1e', magnetic=True, spin_spin='full')
    one = soc_response.projected_multiplets(mf, **opts)
    many = triplet.project(lower=2, **opts)
    assert one.roots == ((0, 0),)
    assert_allclose(one.soc, 0., atol=1.e-17)
    assert_allclose(one.ssc, explicit(triplet, one), atol=1.e-17)
    assert_allclose(one.ssc, many.ssc[:3, :3], atol=1.e-17)
    assert_allclose(one.spin_spin_zfs().tensor_cm, one.zfs().tensor_cm, atol=2.e-14)
    # A single real root has no projected orbital angular momentum.
    assert_allclose(one.spin_hamiltonian().principal_g, nist.G_ELECTRON, atol=1.e-14)
    assert_allclose(one.lines(12.)['f_length'], 0., atol=1.e-17)


def test_native_uhf_controls():
    from benchmarks.soc_projected_ssc import scf_ch2

    results = scf_ch2()
    # ORCA 7.0.0, CH2/def2-SVP, DTensor ss. See the input in M3_SOC_PROJECTED_SSC.
    for key, d, diag in [('direct', 1.012870, [-.415363, .675247, -.259884]),
                         ('uno', .794404, [-.329487, .529603, -.200116])]:
        assert_allclose(results[key].D_cm, d, atol=2.e-6, rtol=0.)
        assert_allclose(results[key].tensor_cm, np.diag(diag), atol=1.e-6, rtol=0.)
    # A different two-particle density. This value is an internal regression.
    assert_allclose(results['projected'].D_cm, .8422075745, atol=1.e-7, rtol=0.)


@pytest.mark.parametrize('distance', [.4, 2., 30.])
def test_analytic_gaussian_pair(distance):
    """Two spin-aligned electrons in a minimal basis of displaced s Gaussians."""
    from math import erf, exp, pi, sqrt
    from electrolites import _soc_multiplets as sm

    a = .71
    axis = np.array([2., -3., 6.])/7.
    mol = gto.M(atom=[('H', np.zeros(3)), ('H', distance*axis)], unit='Bohr',
                basis={'H': [[0, [a, 1.]]]}, spin=2, verbose=0)
    c = np.linalg.inv(np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp')).T)
    plus = sm._operator(None, None, np.eye(2)[None], mol.nelec)
    # Pure analytical input to the projection kernel. No TDA solver is used
    # in the empty beta sector, which is outside the public UHF input range.
    space = sm.MultipletSpace({}, 2., dict(reference_spin=1., backend='cpu'), mol, (c, c), plus)
    one = space.project(spin_spin='full', method='1e', magnetic=True)
    # -Hessian of erf(sqrt(a)*R)/R, trace removed. The exchange product is
    # isotropic. Normalize the determinant by 1-S^2 and take D_ij = T_ij/2.
    u = sqrt(a)*distance
    factor = (erf(u)-2*u*exp(-u*u)*(1.+2*u*u/3)/sqrt(pi))/(1.-exp(-u*u))
    g = nist.G_ELECTRON
    tensor = (.5*nist.ALPHA*g)**2*factor*(np.eye(3)-3*np.outer(axis, axis))/(2*distance**3)
    assert_allclose(one.spin_spin_zfs().tensor_cm, tensor*nist.HARTREE2WAVENUMBER,
                    rtol=2.e-11, atol=1.e-16)
    # Closed-form spin-one thermodynamics in a field parallel to the bond.
    d = 1.5*axis @ tensor @ axis
    field, t = 1.2, 2.5
    kt = nist.BOLTZMANN*t/nist.HARTREE2J
    m = np.array([1., 0., -1.])
    p = np.exp(-(d*m**2+g*MU*field*m)/kt)
    p /= p.sum()
    obs = one.magnetic_response(t, field*axis)
    assert_allclose(obs.moment_mu_b, -g*(p @ m)*axis, atol=1.e-13, rtol=0.)
    expected = SCALE*MU*g**2*(p @ m**2-(p @ m)**2)/kt
    assert_allclose(axis @ obs.susceptibility_cm3_mol @ axis, expected, atol=2.e-13, rtol=0.)


def test_doublet_sextet_coupling():
    mol = gto.M(atom='H 0 0 0; H 1.1 .2 0; H .3 1.4 .4; H -.7 .1 1.3; H .8 -.2 1.5',
                spin=3, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=160)
    space = soc_response.multiplet_space(mf)
    out = space.project(states=range(1, 9), lower=range(1, 17), higher=1,
                        energy_model='projected_hf', drop_linear=True,
                        method='1e', spin_spin='full')
    assert out.transform.shape == (26, 25)
    spin = np.array([s for _, s, _ in out.labels])
    assert abs(out.ssc[abs(spin[:, None]-spin) == 2]).max() > 1.e-6
    assert_allclose(out.ssc, explicit(space, out), atol=1.e-16, rtol=0.)
    assert_allclose(out.energies[::2], out.energies[1::2], atol=1.e-14, rtol=0.)
