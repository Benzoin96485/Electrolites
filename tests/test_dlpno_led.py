"""Host tests for the LED partition and fp-LED weighting."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import ao2mo, gto, scf

from electrolites.dlpno import led


def close(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol)


def test_boys_saddle_and_origin():
    # A gradient-only test would accept these delocalized orbitals.
    r = np.zeros((3, 2, 2))
    r[0, 0, 1] = r[0, 1, 0] = 2.
    u = led._boys(r)
    close(u.T @ u, np.eye(2))
    close(np.sort(np.diag(u.T @ r[0] @ u)), [-2, 2])
    close(led._boys(r + np.arange(3)[:, None, None]*np.eye(2)), u)


def test_orca_virtual_localization_controls():
    from benchmarks.led_localization import CASES, DATA

    controls = DATA['localization_controls']
    for name, ref in CASES.items():
        tight = controls[name+'_tight_led']
        assert tight['input'].replace('  LocTolLed 1e-12\n', '') == ref['input']
        close(tight['ccsd'], ref['ccsd'])
    for v in controls.values():
        total = v['strong_disp'] + sum(v['strong_intra']) + sum(v['ct'])
        close(total, v['ccsd'], 3.1e-9)  # 5 terms and CCSD rounded to nEh
    water = controls['water_tight_led']
    full = controls['water_nopno_tight_led']
    assert water['input'].replace('TCutPNO 1e-14', 'TCutPNO 0') == full['input']
    assert full['mean_pnos'] == 38 and water['mean_pnos'] == 37
    assert abs(full['ccsd']-water['ccsd']) > 1e-8


@pytest.mark.parametrize('n', [5, 6])
def test_boys_stationarity(n):
    gen = np.random.default_rng(n)
    r = gen.normal(size=(3, n, n))
    r += r.transpose(0, 2, 1)
    u = led._boys(r)
    close(u.T @ u, np.eye(n))
    a = u.T @ r @ u
    # No individual finite rotation should improve the objective appreciably.
    for i in range(n):
        for j in range(i):
            x = np.stack((a[:, i, i]-a[:, j, j], 2*a[:, i, j]), axis=1)
            assert np.linalg.eigvalsh(x.T @ x)[-1]-x[:, 0] @ x[:, 0] < 1e-8


def test_space_assignment_checks_all_linear_combinations():
    # Both diagonal populations on fragment 0 exceed 1/2. A linear
    # combination can nevertheless have its largest population on fragment 1.
    c = np.array([[1., 1.], [1., -1.], [2., 0.]])
    c, _ = np.linalg.qr(c)
    c = c @ np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
    r = np.zeros((3, 3, 3))
    r[0, 2, 2] = 3.
    _, f, _ = led._particle_orbitals(c, np.eye(3), np.array([0, 0, 1]), 2, r)
    assert sorted(f) == [0, 1]
    # Now no combination can leave fragment 0.
    u, f, _ = led._particle_orbitals(np.eye(3)[:, :2], np.eye(3), np.array([0, 0, 1]), 2, r)
    close(u, np.eye(2))
    assert list(f) == [0, 0]


@pytest.mark.parametrize('localizer', ['boys', 'boys_scdm', 'pipek_mezey'])
def test_particle_localization_in_rotated_and_empty_spaces(localizer):
    frag = np.array([0, 0, 1, 1])
    r = np.zeros((3, 4, 4))
    r[0] = np.diag([-2., -1., 1., 2.])
    c, _ = np.linalg.qr(np.random.default_rng(958).normal(size=(4, 4)))
    for space in (c, c[:, :0]):
        u, f, pop = led._particle_orbitals(space, np.eye(4), frag, 2, r, localizer=localizer,
                                           bf_atom=np.arange(4), sqrt_s=np.eye(4))
        close(u.T @ u, np.eye(space.shape[1]))
        close(pop.max(axis=0), np.ones(len(f)))
        if len(f):
            assert sorted(f) == [0, 0, 1, 1]


def test_reference_against_four_index_mo_integrals():
    mol = gto.M(atom='Li 0 0 0; He 0 0 2.55', spin=1, basis='6-31g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff[:, :3]
    # Li 1s is frozen, the remaining DOMO belongs to He and SOMO to Li.
    plan = SimpleNamespace(nfrag=2, atom_fragment=np.arange(2), lmo_fragments=np.array([1, 0]))
    orb = SimpleNamespace(ncore=1, S=mf.get_ovlp(), C_lmo=c[:, 1:])
    bf = np.repeat(np.arange(2), np.diff(mol.aoslice_by_atom()[:, 2:], axis=1).ravel())
    s = SimpleNamespace(fragment_plan=plan, mf=mf, mol=mol, nda=1, n=2, orb=orb, bf_atom=bf)
    ref = led._reference(s, mol.intor_symmetric('int1e_r', comp=3))
    close(ref.electrons, [[2, 1], [1, 1]])
    close(ref.energy, mf.e_tot)
    eri = ao2mo.kernel(mol, c, compact=False).reshape((3,)*4)
    close(ref.coulomb[0, 1], 4*eri[0, 0, 1, 1] + 2*eri[2, 2, 1, 1])
    close(ref.exchange[0, 1], -2*eri[0, 1, 1, 0] - eri[2, 1, 1, 2])
    close(ref.nuclear[0, 1], 6/np.linalg.norm(mol.atom_coord(0)-mol.atom_coord(1)))
    with mol.with_rinv_at_nucleus(0):
        v = mol.intor_symmetric('int1e_rinv')
    close(ref.attraction[1, 0], -6*c[:, 1] @ v @ c[:, 1])


def test_excitation_classes_and_transfer_direction():
    x = led.Excitations({}, np.array([0., 0., .5]))
    x.add((1, 0), [0, 1], [0, 1, 2], np.array([[1., 2., 3.], [4., 5., 6.]]), orbitals=(3, 0))
    p = x.interfragment[0, 3]
    assert p.fragments == (0, 1)
    close([p.local_dipole, p.cross, p.to_a, p.to_b, p.other, p.energy], [4, 2, 1, 5, 9, 21])
    close(x.local_dipole + x.cross, x.dispersion)
    x.add((0, 0), [0, 1], [0, 1], np.array([[7., 8.], [9., 10.]]))
    x.add((0, 0), [1], [2], np.array([[11.]]))
    close(x.intra, [7, 0, 0])
    close(x.dispersion[0, 1], 2+4)
    close(x.charge_transfer[1, 0], 1)
    close(x.charge_transfer[0, 1], 5+8+9+10)
    close(x.charge_transfer[:, 2], 0.)
    close(sum(x.multicenter.values()), 3+6+11)
    close(x.transfers[(0, 0), (1, 2)], 11)
    close(x.pairs.sum(), sum(range(1, 12))+.5)
    close(x.intra.sum()+x.dispersion.sum()+sum(x.transfers.values())+x.singles.sum(), x.pairs.sum())


def interaction(ref, cc=None, triples=None, three=None):
    zeros = np.zeros_like(ref)
    return led.Interaction(ref, zeros if cc is None else cc, zeros if triples is None else triples,
                           three or {}, np.zeros(len(ref)), np.triu(ref, 1), zeros, zeros, ())


def test_fp_published_water_trimer():
    # Altun et al., doi:10.1002/anie.202421922 Fig. 3a, kcal/mol, rounded to 0.1.
    x = interaction(np.array([[30.2, -36.8, -34.2], [0., 31.3, -36.9], [0., 0., 30.0]]))
    fp = x.fp_led(weights='signed')
    close(fp.total.sum(), x.e_int)
    close(fp.total[np.triu_indices(3, 1)], [-5.5, -5.2, -5.6], .15)
    close(fp.total, x.fp_led().total)


@pytest.mark.parametrize('mode', ['absolute', 'signed'])
def test_fp_preparation_and_three_center_terms(mode):
    ref = np.array([[1., -3., 1.], [0., 2., -4.], [0., 0., 3.]])
    cc = np.array([[-.2, -.5, -.1], [0., .3, -.8], [0., 0., -.4]])
    t = np.diag([.01, .03, -.02])
    x = interaction(ref, cc, t, {(0, 1, 2): -.06})
    with pytest.raises(ValueError, match='three_center'):
        x.fp_led()
    fp = x.fp_led(weights=mode, three_center='equal')
    close(fp.triples[np.triu_indices(3, 1)], -.02)
    close(fp.total.sum(), x.e_int)
    close(np.tril(fp.total), 0.)
    for a, result in ((ref, fp.ref_preparation), (ref+cc+t+fp.triples, fp.ref_preparation+fp.corr_preparation)):
        expected = np.zeros_like(a)
        for i in range(3):
            row = [a[min(i, j), max(i, j)] if i != j else 0. for j in range(3)]
            if mode == 'absolute':
                row = [abs(v) for v in row]
            for j in range(3):
                expected[min(i, j), max(i, j)] += a[i, i]*row[j]/sum(row)
        close(result, expected)


def test_no_silent_loss_on_singular_weights():
    ref = np.array([[3., -1., 1.], [0., 0., 0.], [0., 0., 0.]])
    with pytest.raises(ValueError, match='cancelling'):
        interaction(ref).fp_led(weights='signed')
    close(interaction(ref).fp_led().total.sum(), 3.)
    with pytest.raises(ValueError, match='nonzero preparation'):
        interaction(np.eye(3)).fp_led()
    close(interaction(np.zeros((3, 3))).fp_led().total, 0.)
    with pytest.raises(ValueError, match='weights'):
        interaction(ref).fp_led(weights='unknown')


def test_boys_quarter_turn_has_a_deterministic_sign():
    r = np.zeros((3, 2, 2))
    r[0, 0, 1] = r[0, 1, 0] = .5
    r[0, 0, 0] = 2e-16
    first = led._boys(r)
    r[0, 0, 0] *= -1
    close(led._boys(r), first, 1e-14)


def test_projected_monomer_guess_is_invariant_to_canonical_rotations():
    mol = gto.M(atom='O 0 0 0; H 0 0 .96; H .93 0 -.24', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff[:, 1:5].copy()
    plan = SimpleNamespace(lmo_fragments=np.zeros(4, dtype=int))
    s = SimpleNamespace(fragment_plan=plan, mol=mol, n=4, frozen_core=True,
                        orb=SimpleNamespace(C_lmo=c))
    first = led._projected_lmos(s, 0, mf, 1e-12)
    u, _ = np.linalg.qr(np.random.default_rng(13).normal(size=(4, 4)))
    mf.mo_coeff[:, 1:5] = c @ u
    second = led._projected_lmos(s, 0, mf, 1e-12)
    close(first @ first.T, c @ c.T)
    close(second.T @ mf.get_ovlp() @ first, np.eye(4), 1e-8)


def test_zero_and_one_electron_isolated_fragments():
    from pyscf import df, lib
    from electrolites.dlpno.fragments import make_plan
    from electrolites.dlpno.options import make_options

    mol = gto.M(atom='H 0 0 0; H 0 0 5', spin=1, charge=1, basis='def2-svp', verbose=0)
    opt = make_options()
    plan = make_plan(2, opt, {}, [[0], [1]], None, None)
    s = SimpleNamespace(mol=mol, mf=scf.ROHF(mol), fragment_plan=plan, frozen_core=True,
                        localizer='boys_checked', reference='rohf', triples='t0',
                        auxmol=df.addons.make_auxmol(mol, 'def2-svp-ri'))
    reference = SimpleNamespace(electrons=np.array([[1, 0], [0, 0]]))
    driver = SimpleNamespace(solver=s, led=SimpleNamespace(reference=reference))
    with pytest.raises(ValueError, match='scf_threads'):
        led.isolated(driver, [0, 1], scf_threads=0)
    with lib.with_omp_threads(2):
        h, proton = led.isolated(driver, [0, 1])
        assert lib.num_threads() == 2
    close([h.ccsd, h.triples, proton.energy], 0.)
    atom = gto.M(atom='H 0 0 0', spin=1, basis='def2-svp', verbose=0)
    close(h.energy, scf.RHF(atom).kernel())


def test_projection_respects_the_open_shell_frozen_core():
    from electrolites.dlpno.ref_uhf import qro

    mol = gto.M(atom='O 0 0 0; H .8 .4 .4', spin=1, basis='def2-svp', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    ref, nd, ns = qro(mf, qro_fock='spin_blocks')
    n = nd + ns - 1
    occ = ref[:, 1:n+1]
    plan = SimpleNamespace(lmo_fragments=np.zeros(n, dtype=int), cc_convention='default')
    s = SimpleNamespace(fragment_plan=plan, mol=mol, n=n, nda=nd-1, reference='qro',
                        frozen_core=True, localizer='boys_checked', qro_fock='spin_blocks',
                        cc_singles_scale=None, nev_somo='paper',
                        orb=SimpleNamespace(C_lmo=occ))
    projected = led._projected_lmos(s, 0, mf, 1e-11)
    close(projected @ projected.T, occ @ occ.T)
    assert led._method(s, {}, None, 1)[-1] == {'qro_fock': 'spin_blocks'}
    assert led._method(s, {}, None, 0)[-1] == {}
    s.qro_fock = 'average'
    other = led._projected_lmos(s, 0, mf, 1e-11)
    assert np.linalg.norm(other @ other.T - occ @ occ.T) > 1.e-5
    assert led._method(s, {}, None, 1)[-1] == {}
    s._solved_qro_fock = 'spin_blocks'
    with pytest.raises(RuntimeError, match='QRO Fock convention'):
        led._method(s, {}, None, 1)
    plan.cc_convention = 'nev_doublet'
    s.qro_fock, s.nev_somo, s.cc_singles_scale = 'spin_blocks', 'removal', .03
    projected = led._projected_lmos(s, 0, mf, 1e-11)
    close(projected @ projected.T, occ @ occ.T)
    assert led._method(s, {}, None, 1)[-1] == {
        'cc_convention': 'nev_doublet', 'cc_singles_scale': .03,
        'qro_fock': 'spin_blocks', 'nev_somo': 'removal'}
    assert led._method(s, {}, None, 0)[-1] == {
        'cc_convention': 'gross_unordered', 'cc_singles_scale': .03, 'LMP2_MODE': 'iterative'}
