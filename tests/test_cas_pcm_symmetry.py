"""Symmetry closure, finite rotations and independent CAS / C-PCM comparisons."""
import numpy as np
import pytest
from pyscf import fci, gto, lib, mcscf, scf
from scipy.linalg import expm

from benchmarks.cas_pcm_symmetry import cavity, mesh_check, molecule
from electrolites import cas_pcm, symmetry


@pytest.fixture(scope='module')
def aligned():
    return scf.RHF(molecule(False)).run(conv_tol=1.e-12)


@pytest.fixture(scope='module')
def rotated():
    return scf.RHF(molecule(True)).run(conv_tol=1.e-12)


def solve(mc, mo=None, order=11, ci=None, **opts):
    s = cas_pcm.SolvatedCAS(mc, cavity(mc.mol, order=order), **opts)
    s.conv_tol, s.conv_tol_grad, s.conv_tol_charge = 1.e-11, 1.e-6, 1.e-7
    s.run(mo, ci)
    assert s.converged
    return s


def without_symmetry(mf):
    mol = mf.mol.set_geom_(mf.mol._atom, unit='Bohr', symmetry=False, inplace=False)
    assert not mol.symmetry
    return scf.RHF(mol).run(conv_tol=1.e-12)


def mixed(mc, constrained=True):
    weights = [.5, .3, .2]
    if constrained:
        return symmetry.set_roots(mc, [(1, 'A1', 1), (1, 'A2', 1), (3, 'A2', 1)], weights)
    singlets = fci.addons.fix_spin_(fci.direct_spin1.FCI(mc.mol), shift=1., ss=0.)
    singlets.spin, singlets.nroots = 0, 2
    triplet = fci.direct_spin1.FCI(mc.mol)
    triplet.spin = 2
    return mcscf.state_average_mix(mc, [singlets, triplet], weights)


@pytest.mark.parametrize('scheme', ['SWIG', 'ISWIG'])
def test_quadrature_is_closed(aligned, rotated, scheme):
    a = mesh_check(aligned, scheme)['lab']
    b = mesh_check(rotated, scheme)
    assert b['lab']['operator'] > 1.e-5 and b['lab']['closure'] > .5
    assert b['aligned']['points'] == a['points']
    assert b['aligned']['g'] == pytest.approx(a['g'], abs=2.e-12)
    assert b['aligned']['operator'] < 1.e-12 and b['aligned']['closure'] < 1.e-12


@pytest.mark.parametrize('cart', [False, True])
def test_direct_input_frame_integrals(cart):
    """Evaluate Gaussian surface integrals in the original AO basis, including d shells."""
    m = molecule(True, '6-31g*', cart=cart)
    mf = scf.RHF(m).run(conv_tol=1.e-11)
    dm = mf.make_rdm1()
    sol = cas_pcm.SolvatedCAS(mcscf.CASCI(mf, 3, 4), cavity(m, order=11))
    field = sol.field
    grid = field.static.surface
    lab = cavity(m, order=11)
    lab.build()
    lab.surface['grid_coords'] = grid['grid_coords'] @ m._symm_axes+m._symm_orig
    lab.surface['charge_exp'] = grid['charge_exp']
    phi = field.potential(dm)
    q = field.charges(phi)
    np.testing.assert_allclose(phi, field.phi_nuc-lab._get_v(dm[None])[0], atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(field.operator(q), lab._get_vmat(q[None])[0], atol=2.e-12, rtol=0.)
    direction = mf.mo_coeff[:, :1] @ mf.mo_coeff[:, :1].T
    exact = np.sum(field.operator(q)*direction)
    for h in (1.e-3, 5.e-4):
        plus = field.energy(field.potential(dm+h*direction))
        minus = field.energy(field.potential(dm-h*direction))
        assert (plus-minus)/(2.*h) == pytest.approx(exact, abs=5.e-10)


@pytest.mark.parametrize('method', ['CI', 'SCF'])
def test_mixed_blocks_against_all_spatial_determinants(aligned, method):
    cls = mcscf.CASCI if method == 'CI' else mcscf.CASSCF
    a = mixed(cls(aligned, 3, 4))
    b = mixed(cls(without_symmetry(aligned), 3, 4), constrained=False)
    x = solve(a)
    y = solve(b, np.array(aligned.mo_coeff))
    assert x.e_tot == pytest.approx(y.e_tot, abs=1.e-9)
    tol = 2.e-8 if method == 'CI' else 2.e-5
    np.testing.assert_allclose(x.e_states, y.e_states, atol=tol, rtol=0.)
    np.testing.assert_allclose(x.dm, y.dm, atol=tol, rtol=0.)
    assert [label['irrep'] for label in x.labels] == ['A1', 'A2', 'A2']
    assert [label['multiplicity'] for label in x.labels] == pytest.approx([1., 1., 3.], abs=1.e-7)
    assert x.e_tot == pytest.approx(x.weights @ x.e_states, abs=1.e-12)
    assert [label['irrep'] for label in symmetry.ci_labels(x.mc)] == ['A1', 'A2', 'A2']
    assert all(s.orbsym is None for s in a.fcisolver.fcisolvers)


def test_excited_irrep_and_state_selection(aligned, rotated):
    other = mcscf.CASCI(without_symmetry(aligned), 3, 4).fix_spin_(ss=0.)
    other.fcisolver.nroots = 2
    y = solve(other, np.asarray(aligned.mo_coeff), state=1)
    for mf in (aligned, rotated):
        mc = symmetry.set_roots(mcscf.CASCI(mf, 3, 4), [(1, 'A2', 1)])
        a = solve(mc)
        assert a.labels[0]['irrep'] == 'A2' and a.labels[0]['multiplicity'] == pytest.approx(1.)
        assert a.e_tot == pytest.approx(y.e_tot, abs=2.e-10)
        if mf is aligned:
            np.testing.assert_allclose(a.dm, y.dm, atol=2.e-8, rtol=0.)
        assert a.energy(a.mo_coeff, a.ci)[0] == pytest.approx(a.e_tot, abs=2.e-10)
        assert np.linalg.norm(a.gradient()['ci'][0]) < 1.e-7


def test_casci_tracks_multiroot_order(rotated):
    mc = mcscf.CASCI(rotated, 3, 4)
    mc.fcisolver.nroots, mc.wfnsym = 2, 'A1'
    a = solve(mc, state=1)
    b = solve(mc, state=0, ci=a.ci[::-1])
    np.testing.assert_allclose(a.e_states, b.e_states[::-1], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(a.dm, b.dm, atol=1.e-8, rtol=0.)
    w = solve(mc, weights=[.6, .4])
    avg = solve(mc.state_average_([.6, .4]))
    assert w.e_tot == pytest.approx(avg.e_tot, abs=1.e-10)
    with pytest.raises(ValueError, match='ambiguous'):
        v, u = a.ci
        a._follow(a.ci, a.e_states, [(v+u)/np.sqrt(2.), (v-u)/np.sqrt(2.)])


def test_casscf_fixed_field_and_gradient(aligned, rotated):
    out = []
    for mf in (aligned, rotated):
        mc = mcscf.CASSCF(mf, 2, 2)
        a = solve(mc, mc.sort_mo([7, 9]))
        out.append(a)
        assert a.labels[0]['irrep'] == 'A1'
        assert np.linalg.norm(a.gradient()['orbital']) < 5.e-6
        assert a.energy(a.mo_coeff, a.ci)[0] == pytest.approx(a.e_tot, abs=1.e-10)
    assert out[0].e_tot == pytest.approx(out[1].e_tot, abs=2.e-10)
    assert out[0].nevpt2()['e_corr'] == pytest.approx(out[1].nevpt2()['e_corr'], abs=1.e-7)


def test_displaced_orbital_and_ci_slopes(rotated):
    """Independent full-integral functional in the point-group frame."""
    from electrolites._petite import _ao_rotation
    from test_cas_pcm import _functional

    mc = mcscf.CASSCF(rotated, 2, 2)
    pcm = cavity(mc.mol, scheme='SWIG', order=11)
    s = cas_pcm.SolvatedCAS(mc, pcm).run(mc.sort_mo([7, 9]))
    assert s.converged
    energy = _functional(s.field.static.mol, pcm, mc.ncore, mc.ncas, mc.nelecas, s.weights)
    u = _ao_rotation(mc.mol, mc.mol._symm_axes)
    rng = np.random.default_rng(91)
    mask = s.mc.uniq_var_indices(len(s.mo_coeff), mc.ncore, mc.ncas, None)

    def rotate(x):
        k = np.zeros(mask.shape)
        k[mask] = x
        return expm(k-k.T)

    # Both active orbitals have the same irrep. Any CI displacement stays in A1.
    mo = s.mo_coeff @ rotate(.02*rng.normal(size=mask.sum()))
    aligned_mo = np.linalg.solve(u, mo)
    ci = s.ci+.02*rng.normal(size=s.ci.shape)
    ci /= np.linalg.norm(ci)
    d = rng.normal(size=ci.shape)
    d -= np.vdot(d, ci)*ci
    x = rng.normal(size=mask.sum())
    g = s.gradient(mo, ci)
    expected = np.array([g['orbital'] @ x, np.vdot(g['ci'][0], d)])
    assert min(abs(expected)) > 1.e-4
    diff = []
    for h in (2.e-3, 1.e-3):
        plus = [energy(aligned_mo @ rotate(h*x), [ci]), energy(aligned_mo, [ci+h*d])]
        minus = [energy(aligned_mo @ rotate(-h*x), [ci]), energy(aligned_mo, [ci-h*d])]
        diff.append(np.subtract(plus, minus)/(2.*h))
    np.testing.assert_allclose((4.*diff[1]-diff[0])/3., expected, atol=1.e-7, rtol=0.)


def test_d2h_irreps():
    xyz = ('C .6695 0 0; C -.6695 0 0; H 1.2321 .9289 0; H 1.2321 -.9289 0; '
           'H -1.2321 .9289 0; H -1.2321 -.9289 0')
    m = gto.M(atom=xyz, basis='sto-3g', symmetry='D2h', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-11)
    mc = symmetry.set_roots(mcscf.CASCI(mf, 2, 2),
                            [(1, 'Ag', 1), (1, 'B3u', 1), (3, 'B3u', 1)])
    s = solve(mc)
    assert [d['irrep'] for d in s.labels] == ['Ag', 'B3u', 'B3u']


def test_guards(aligned):
    m = aligned.mol
    mc = mcscf.CASCI(aligned, 3, 4)
    field = cas_pcm.SolvatedCAS(mc, cavity(m, order=11)).field
    field.static.surface['area'][0] += .02
    with pytest.raises(ValueError, match='area'):
        field._check_surface(field.static.mol.atom_coords())
    with pytest.raises(ValueError, match='density'):
        field.potential(np.diag(np.arange(m.nao)))
    with pytest.raises(ValueError, match='equilibrium'):
        cas_pcm.SolvatedCAS(mc, slow_dm=aligned.make_rdm1())
    with pytest.raises(ValueError, match='frozen'):
        cas_pcm.SolvatedCAS(mc, cavity(m).set(frozen=True))
    with pytest.raises(ValueError, match='state_specific'):
        cas_pcm.SolvatedCAS(mcscf.CASSCF(aligned, 3, 4).state_specific_(1))
    linear = gto.M(atom='H 0 0 0; H 0 0 .75', symmetry=True, verbose=0)
    with pytest.raises(ValueError, match='D2h subgroup'):
        cas_pcm.SolvatedCAS(mcscf.CASCI(scf.RHF(linear), 2, 2))
    raw = mcscf.CASCI(aligned, 3, 4)
    raw.fcisolver = fci.direct_spin1.FCI(m)
    with pytest.raises(ValueError, match='symmetry-adapted'):
        solve(raw)
    mc.get_hcore = lambda: aligned.get_hcore()+.001*m.intor_symmetric('int1e_r')[0]
    with pytest.raises(ValueError, match='hcore'):
        cas_pcm.SolvatedCAS(mc, cavity(m, order=11))


def test_duplicate_irrep_solver_does_not_double_count_a_root(aligned):
    from pyscf.fci.direct_spin1_symm import FCISolver
    solvers = [FCISolver(aligned.mol) for _ in range(2)]
    for solver in solvers:
        solver.wfnsym = 'A1'
    mc = mcscf.state_average_mix(mcscf.CASCI(aligned, 3, 4), solvers, [.5, .5])
    with pytest.raises(ValueError, match='ci_overlap'):
        solve(mc)


def test_orbital_and_root_guards(aligned):
    mc = mcscf.CASCI(aligned, 3, 4)
    mc.wfnsym = 'A2'
    k = np.zeros((aligned.mol.nao,)*2)
    k[6, 7] = .2
    mixed_mo = lib.tag_array(aligned.mo_coeff @ expm(k-k.T), orbsym=aligned.mo_coeff.orbsym)
    with pytest.raises(ValueError):
        solve(mc, mixed_mo)
    wrong = np.eye(3)
    with pytest.raises(ValueError, match='wrong_irrep_weight'):
        solve(mc, ci=wrong/np.linalg.norm(wrong))
    result = solve(mc)
    with pytest.raises(ValueError, match='wrong_irrep_weight'):
        result.energy(result.mo_coeff, wrong/np.linalg.norm(wrong))
    with pytest.raises(ValueError, match='wrong_irrep_weight'):
        result.gradient(ci=wrong/np.linalg.norm(wrong))
    mc.wfnsym = 'B2'
    with pytest.raises(ValueError, match='only 0 exist'):
        solve(mc)


def test_stationarity_check_does_not_accept_wrong_energy(aligned):
    mc = mcscf.CASCI(aligned, 3, 4)
    a = solve(mc)
    h1, eri, core = a._active_hamiltonian(a.mo_coeff)
    v = a.field.operator(a.charges)
    active = a.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas]
    h1 += active.T @ v @ active
    energy = np.array([a.mc.e_tot-core-np.sum(v*a._core_dm(a.mo_coeff))])
    a.field.check_ci_residual(h1, eri, energy, [a.ci])
    with pytest.raises(RuntimeError, match='residual'):
        a.field.check_ci_residual(h1, eri, energy+.01, [a.ci])
