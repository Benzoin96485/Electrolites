"""Point-potential LR-C-PCM Hessians and independent Coulomb controls."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import libxc

from benchmarks import tda_point_hessian as demo
from benchmarks.tda_cpcm import ATOMS, METHODS
from benchmarks.tda_hessian import flat
from benchmarks.triplet_cpcm import solve
from electrolites import _tda_cpcm, td_cpcm, td_point_potential, tda_hessian


@pytest.fixture(scope='module')
def water():
    return gto.M(atom=ATOMS['water'], basis='sto-3g', verbose=0)


def test_explicit_point_derivatives(water):
    """Isolate integral motion with random densities and fixed charges."""
    model = td_point_potential.attach(scf.RHF(water), lebedev_order=11).with_solvent
    model.build()
    f = _tda_cpcm.Field(model, .9, .4, True)
    f.build()
    rng = np.random.default_rng(345)
    dm = rng.normal(size=(3, water.nao, water.nao))
    f.dm = .5*(dm+dm.transpose(0, 2, 1))
    f.q = rng.normal(size=(3, f.size))
    f.weighted = f.weights @ f.q
    dv, db = f._first_integrals()
    h = flat(f._second_integrals())
    np.testing.assert_allclose(h, h.T, atol=1.e-12, rtol=0)
    direction = rng.normal(size=water.atom_coords().shape)
    direction /= np.linalg.norm(direction)
    d = direction.ravel()

    def values(dx):
        # Translate each retained point with its parent, even for the
        # mixed derivative. Use one independent 1/r AO integral per site.
        atom = water.atom_coords() + dx*direction
        moved = water.set_geom_(atom, unit='Bohr', inplace=False)
        centers = model.surface['grid_coords'].copy()
        for a, (lo, hi) in enumerate(f.slices):
            centers[lo:hi] += dx*direction[a]
        b = []
        for site in centers:
            with moved.with_rinv_origin(site):
                b.append(-moved.intor_symmetric('int1e_rinv'))
        v = np.einsum('gij,kij->kg', b, f.dm)
        v[0] += moved.atom_charges() @ (1./np.linalg.norm(atom[:, None]-centers, axis=2))
        return v, np.einsum('gij,kg->kij', b, f.q)

    v0, _ = values(0.)
    slopes = []
    for step in (.004, .002):
        vp, bp = values(step)
        vm, bm = values(-step)
        curvature = np.sum(f.weighted*((vp-v0)+(vm-v0)))/step**2
        slopes.append(((vp-vm)/(2*step), (bp-bm)/(2*step), curvature))
    v1, b1, curvature = [(4*b-a)/3 for a, b in zip(*slopes)]
    np.testing.assert_allclose(v1, np.einsum('kug,u->kg', dv, d), atol=2.e-10, rtol=0)
    np.testing.assert_allclose(b1, np.einsum('kuij,u->kij', db, d), atol=2.e-10, rtol=0)
    assert abs(curvature-d @ h @ d) < 2.e-7


def test_stationary_solvent_and_response_sources(water):
    """Vary the geometry and AO coefficient frame independently of CP-SCF."""
    from scipy.special import erf

    def cavity(mol):
        model = td_point_potential.attach(scf.RHF(mol), lebedev_order=11, eps=10.,
                                          width_table='jpcb2005', switch_cutoff=1.e-7)
        return model.with_solvent.build()

    field = _tda_cpcm.Field(cavity(water), .9, .4, True)
    field.build()
    rng = np.random.default_rng(482)
    dm = rng.normal(size=(3, water.nao, water.nao))
    dm = .25*(dm+dm.transpose(0, 2, 1))
    field.first(*dm)
    d = rng.normal(size=water.atom_coords().size)
    d /= np.linalg.norm(d)
    t = .1*rng.normal(size=(d.size, water.nao, water.nao))
    h, trans, trans1 = field.second(t)

    def reference(step):
        x = water.atom_coords()+step*d.reshape(-1, 3)
        mol = water.set_geom_(x, unit='Bohr', inplace=False)
        surface = cavity(mol).surface
        assert demo._same_sites(field.surface, surface)
        sites, xi = surface['grid_coords'], surface['charge_exp']
        r = np.linalg.norm(sites[:, None]-sites, axis=2)
        np.fill_diagonal(r, 1.)
        k = erf(r/np.sqrt(xi[:, None]**-2 + xi**-2))/r
        np.fill_diagonal(k, np.sqrt(2/np.pi)*xi/surface['switch_fun'])
        b = -mol.intor('int1e_grids', grids=sites)
        vn = (1./np.linalg.norm(sites[:, None]-x, axis=2)) @ mol.atom_charges()
        # The CP-SCF source has fixed density. The stationary functional
        # and the transition source include variations of the AO frame.
        v0 = vn + np.einsum('gij,ij->g', b, dm[0])
        fock = -.9*np.einsum('gij,g->ij', b, np.linalg.solve(k, v0))
        c = np.eye(mol.nao)+step*np.einsum('u,uij->ij', d, t)
        v = np.einsum('gij,kij->gk', b, c @ dm @ c.T)
        v[:, 0] += vn
        q = np.linalg.solve(k, v)
        energy = -.9*(.5*v[:, 0]+v[:, 1]) @ q[:, 0] - .8*v[:, 2] @ q[:, 2]
        return energy, fock, -.8*np.einsum('gij,g->ij', b, q[:, 2])

    e0, _, t0 = reference(0.)
    np.testing.assert_allclose(t0, trans, atol=1.e-12, rtol=0)
    values = []
    for step in (.002, .001):
        ep, fp, tp = reference(step)
        em, fm, tm = reference(-step)
        values.append((((ep-e0)+(em-e0))/step**2, (fp-fm)/(2*step), (tp-tm)/(2*step)))
    curvature, f1, t1 = [(4*b-a)/3 for a, b in zip(*values)]
    assert abs(curvature-d @ h @ d) < 2.e-7
    np.testing.assert_allclose(f1, np.einsum('u,uij->ij', d, field.fock1()), atol=2.e-9, rtol=0)
    np.testing.assert_allclose(t1, np.einsum('u,uij->ij', d, trans1), atol=2.e-9, rtol=0)


@pytest.mark.parametrize('case,surface,custom', [
    ('water-hf-s1-opt', 'ISWIG', False), ('water-hf-s2-eq', 'SWIG', True),
    ('water-hf-t1-eq', 'ISWIG', True), ('water-hf-t1-opt', 'SWIG', False),
    ('water-lda-s1-eq', 'ISWIG', True), ('water-pbe0-t1-opt', 'ISWIG', False),
    ('water-cam-s1-opt', 'SWIG', True), ('water-tpss-t1-eq', 'SWIG', False),
])
def test_reoptimized_state(case, surface, custom):
    method = case.split('-')[1]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    table, cutoff = ('jpcb2005', 1.e-7) if custom else ('jcp2005', None)
    r = demo.check(case, surface=surface, width_table=table, switch_cutoff=cutoff)
    solvent = r['cpcm']
    assert solvent['solute_potential'] == 'point'
    assert solvent['surface'] == surface
    assert (solvent['width_table'], solvent['switch_cutoff']) == (table, cutoff)
    assert solvent['transition_eps'] == (80.151 if case.endswith('-eq') else 1.3328**2)
    assert (solvent['coupling'] == 0.) == ('-t1-' in case)
    assert r['translation'] < 1.e-8
    for key in ('asymmetry', 'root_residual', 'orbital_residual', 'cpscf_residual', 'cptda_residual'):
        assert r[key] < 1.e-8
    assert r['steps'] == (.001, .0005)
    assert len(r['displaced']) == 4 and r['overlap'] > .999
    assert r['point_count_changes'] == 0
    assert r['gradient_fd'][-1] < 2.e-8
    assert r['diagonal_fd'][-1] < 5.e-6
    assert r['hessian_fd'][-1] < 2.e-8


@pytest.mark.parametrize('singlet', [True, False])
def test_static_and_optical_fields(water, singlet):
    def reference(**kw):
        return solve(water, tda=True, point=True, singlet=singlet, **kw)

    a = reference()
    q = a._scf.with_solvent._intermediates['q'].copy()
    result = tda_hessian.analyze(a)
    np.testing.assert_array_equal(q, a._scf.with_solvent._intermediates['q'])
    np.testing.assert_allclose(result['gradient'], td_cpcm.kernel(a), atol=2.e-10, rtol=0)
    eq = tda_hessian.kernel(reference(equilibrium=True))
    same = tda_hessian.kernel(reference(optical=80.151))
    np.testing.assert_allclose(eq, same, atol=1.e-11, rtol=0)
    delta = abs(result['hessian']-eq).max()
    if singlet:
        assert delta > 1.e-5
    else:
        assert delta < 1.e-11
    vacuum = tda_hessian.kernel(solve(water, tda=True, singlet=singlet, eps=None))
    np.testing.assert_allclose(vacuum, tda_hessian.kernel(reference(eps=1., optical=1.)),
                               atol=1.e-9, rtol=0)
    assert abs(result['hessian']-vacuum).max() > 1.e-3


def test_iterative_reference_and_guards(water):
    td = solve(water, point=True, tda=True, singlet=True, iterative=True)
    dense = solve(water, point=True, tda=True, singlet=True)
    np.testing.assert_allclose(tda_hessian.kernel(td), tda_hessian.kernel(dense),
                               atol=1.e-7, rtol=0)
    with pytest.raises(ValueError, match='isolated'):
        tda_hessian.kernel(td, min_gap=1.)
    with pytest.raises(MemoryError, match='max_memory'):
        tda_hessian.kernel(td, max_memory=.01)
    with pytest.raises(NotImplementedError, match='point-potential'):
        td.Hessian()
    td.with_solvent.switch_cutoff = 1.e-7
    with pytest.raises(ValueError, match='stale'):
        tda_hessian.kernel(td)
    td.with_solvent.build()
    with pytest.raises(ValueError, match='same built'):
        tda_hessian.kernel(td)
    dense.with_solvent.eps = 2.18
    dense.with_solvent.build()
    with pytest.raises(ValueError, match='recompute'):
        tda_hessian.kernel(dense)
    dense._scf.with_solvent.build()
    with pytest.raises(ValueError, match='solve'):
        tda_hessian.kernel(dense)


def test_unrestricted_and_frozen_spaces(water):
    for driver, frozen, message in ((scf.UHF, None, 'restricted'), (scf.RHF, 1, 'frozen TD')):
        mf = td_point_potential.attach(driver(water), lebedev_order=11)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
        td = mf.TDA().set(frozen=frozen)
        td.run(nstates=2, conv_tol=1.e-8, lindep=1.e-16)
        assert td.converged[0]
        with pytest.raises(NotImplementedError, match=message):
            tda_hessian.kernel(td)


def test_same_count_different_site_rejected():
    a = dict(gslice_by_atom=[[0, 2], [2, 3]], norm_vec=np.eye(3))
    b = dict(a, norm_vec=-np.eye(3))
    assert not demo._same_sites(a, b)
    assert not demo._same_sites(a, dict(a, gslice_by_atom=[[0, 1], [1, 3]]))


def test_buried_atoms_and_cartesian_order(water):
    """The only exposed atom changes index, including an empty first slice."""
    def center(mol):
        mf = td_point_potential.attach(scf.RHF(mol), lebedev_order=11, eps=80.,
                                       width_table='jpcb2005', switch_cutoff=1.e-7)
        radii = np.ones(9)
        radii[8] = 6.
        mf.with_solvent.radii_table = radii
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
        td = mf.TDA(equilibrium_solvation=True)
        td.run(nstates=3, conv_tol=1.e-9, lindep=1.e-16)
        slices = mf.with_solvent.surface['gslice_by_atom']
        assert [j-i for i, j in slices] == [50 if z == 8 else 0 for z in mol.atom_charges()]
        return tda_hessian.analyze(td)

    order = [2, 0, 1]
    # A quarter turn leaves the angular quadrature invariant.
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    xyz = water.atom_coords()[order] @ rotation + [.7, -1.2, .3]
    moved = gto.M(atom=[(water.atom_symbol(i), x) for i, x in zip(order, xyz)],
                  unit='Bohr', basis='sto-3g', verbose=0)
    a, b = center(water), center(moved)
    assert abs(a['energy']-b['energy']) < 1.e-10
    np.testing.assert_allclose(a['gradient'][order] @ rotation, b['gradient'], atol=1.e-9, rtol=0)
    h = rotation.T @ a['hessian'][order][:, order] @ rotation
    np.testing.assert_allclose(h, b['hessian'], atol=1.e-9, rtol=0)


def test_orca_two_step_column():
    r = demo.compare_orca('water-hf-s1-opt')
    point = r['point_jpcb_cutoff']
    assert point['overlap_with_gaussian'] > .999
    assert point['points'] == r['orca_points'] == 238
    assert abs(point['energy_delta']) < 1.e-8
    assert point['gradient_delta'] < 1.e-7
    assert point['column_delta'][-1] < 3.e-6
    assert point['NumFreq'] < 2.e-5
    assert r['gaussian']['NumFreq'] > 1.e-4
    assert point['Freq'] > .1


def test_orca_only_matrix_checks():
    from benchmarks import tda_point_hessian_orca as control

    decks = dict(control.inputs())
    assert len(decks) == 20
    for key in (*control.ROOTS, control.SCF):
        freq = decks[key+'-freq']
        num = decks[key+'-num'].replace('%freq\n Increment 0.002\nend\n', '')
        assert num.replace(' NumFreq ', ' Freq ') == freq
        assert ('%tddft' in freq) == (key != control.SCF)
    for r, expected in zip(control.archive(), (-.182786927678, .08822508510), strict=True):
        assert r['worst'] == [1, 1]
        assert abs(r['signed']-expected) < 1.e-11
        for tag in ('freq', 'num'):
            assert r[tag]['skew'] < 1.e-12
            assert r[tag]['translation'] < 5.e-10
        assert r['freq']['rotation'] > .04 and r['num']['rotation'] < .002
        stencil = next(item for item in r['stencils'] if item['step'] == .002)
        assert abs(stencil['grad_yy']-r['num_yy']) < 6.e-9
        assert abs(stencil['energy_yy']-r['num_yy']) < 5.e-6
        assert stencil['column_delta'] < 4.e-6
