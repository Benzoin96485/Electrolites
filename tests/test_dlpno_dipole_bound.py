"""TCutPre bounds the oriented dipole energy, including orthogonal dipoles."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from electrolites.dlpno import reference_cpu, setup
from electrolites.dlpno.dipole_prescreen import select_dipole_pairs


def _model():
    # The first two dipoles are perpendicular, both with nonzero projection
    # onto the intercenter axis. The third center coincides with the first.
    # A fourth, two-channel domain exercises padded device contractions.
    centers = np.array([[0., 0., 0.], [1., 1., 0.], [0., 0., 0.], [3., -2., 1.]])
    centers[1] /= np.sqrt(2.)
    transitions = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                            [.2, -.3, -.1], [-1., 0., .4]])
    levels = np.array([1., 1., 1., .5, 2.])
    owners = np.array([0, 1, 2, 3, 3])
    channels = [np.flatnonzero(owners == i) for i in range(len(centers))]
    n, m = len(centers), len(transitions)
    r = np.zeros((3, n+m, n+m))
    r[:, np.arange(n), np.arange(n)] = centers.T
    r[:, owners, n+np.arange(m)] = r[:, n+np.arange(m), owners] = transitions.T
    mol = SimpleNamespace(with_common_orig=lambda origin: nullcontext(),
                          intor=lambda *a, **kw: r, intor_symmetric=lambda *a, **kw: r)
    orb = SimpleNamespace(mol=mol, naocc=n, C_lmo=np.eye(n+m)[:, :n], C_pao=np.eye(n+m)[:, n:],
                          S_pao=np.eye(m), F_pao=np.diag(levels), F_lmo=np.zeros((n, n)))
    inputs = (centers, [transitions[a].T for a in channels], [levels[a] for a in channels])
    args = (orb, np.eye(n)[owners].T, .01, 1e-8, owners, channels)
    return args, inputs


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_collinear_bound_ragged_domains_and_explicit_guards(backend):
    if backend == 'gpu' and not pytest.importorskip('cupy').is_available():
        pytest.skip('A CUDA device is required')
    driver = setup if backend == 'gpu' else reference_cpu
    args, inputs = _model()
    energy, bound = driver.dipole_pair_energies(*args)
    np.testing.assert_allclose(energy, energy.T)
    np.testing.assert_allclose(bound, bound.T)
    assert energy[0, 1] == pytest.approx(-4.5, rel=1e-13)
    assert bound[0, 1] == pytest.approx(-8., rel=1e-13)
    assert energy[0, 2] == 0. and bound[0, 2] == -np.inf
    assert np.all(bound <= energy+1e-13)
    for threshold in (1e-6, 1., 9.):
        selected, info = select_dipole_pairs(*inputs, threshold)
        assert info['bound'] == 'collinear_norms'
        assert set(selected) == set(zip(*np.where(np.triu(abs(bound) > threshold, 1))))
        for pair, value in selected.items():
            assert value == pytest.approx(bound[pair], rel=1e-13, abs=0.)
    # A zero or negative denominator cannot support distant-pair screening.
    args[0].F_lmo[1, 1] = 2.
    energy, bound = driver.dipole_pair_energies(*args)
    assert energy[0, 1] == 0. and bound[0, 1] == -np.inf
    assert energy[1, 3] == 0. and bound[1, 3] == -np.inf


@pytest.mark.parametrize('basis,distance', [('sto-3g', 6.), ('6-31g', 7.)])
def test_crossed_hydrogen_keeps_a_significant_interfragment_pair(basis, distance):
    from benchmarks.dlpno_distant_audit import crossing_data, reference, semicanonical
    from electrolites.dlpno.local import LocalDLPNO

    mf = reference('crossed', distance, basis)
    near = reference_cpu.CPUDLPNO(mf, triples=None, verbose=0)
    near.stop_after = 'mp2'
    near.kernel()
    info = crossing_data(near)
    assert info['doi'] < near.opt['T_CUT_DO_IJ']
    assert abs(info['old_bound']) < info['cutoff'] < abs(info['oriented']) <= abs(info['bound'])
    # Full four-center interfragment doubles are also above the nominal cut.
    exact = semicanonical(mf, 2).sum()
    assert abs(exact) > info['cutoff']
    assert abs(info['oriented']/exact-1) < .05
    assert near.e['dipole'] == 0.
    for cut, explicit in ((1.e-6, True), (1.e-5, False)):
        tree = LocalDLPNO(mf, triples=None, verbose=0, dipole_tail_options={},
                          c_lmo=near.orb.C_lmo, T_CUT_PRE=cut)
        tree.stop_after = 'mp2'
        tree.kernel()
        assert bool(tree._initial_pair_mask[0, 1]) == explicit
        expected = 0. if explicit else info['oriented']
        assert tree.e['dipole'] == pytest.approx(expected, abs=1.e-13)


@pytest.mark.parametrize('name,uhf', [('closed', False), ('doublet', False), ('doublet', True)])
def test_gpu_hfld_and_led_take_the_spin_counted_tail_once(name, uhf):
    if not pytest.importorskip('cupy').is_available():
        pytest.skip('A CUDA device is required')
    from benchmarks.dlpno_distant_audit import reference
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.hfld import HFLD

    mf = reference(name, 10., '6-31g', uhf=uhf)
    groups = [list(range(3)), list(range(3, mf.mol.natm))]
    options = dict(fragments=groups, auxbasis='def2-svp-ri', verbose=0, uhf_stability=None,
                   pno='normal', MAXITER=150)
    h = HFLD(mf, led=True, **options)
    h.kernel()
    s = h.solver
    assert s.fragment_plan.weak_only
    # Recompute unweighted spatial pairs on the host. Count actual occupied
    # spin labels and include each fragment-crossing pair exactly once.
    energy, bound = reference_cpu.dipole_pair_energies(
        s.orb, s.doi_iu, s.opt['T_CUT_DO_PRE'], s.opt['S_CUT'], s.bf_atom, s.atom_bfs)
    labels = s.fragment_plan.lmo_fragments
    nclosed = getattr(s, 'nda', s.n)
    spins = [(0, 1) if i < nclosed else (0,) for i in range(s.n)]
    expected = 0.
    for i, j in np.argwhere(np.triu(labels[:, None] != labels[None, :], 1)):
        assert abs(bound[i, j]) < s.opt['T_CUT_PRE']
        assert s.dip_b[i, j] == pytest.approx(bound[i, j], abs=1.e-13)
        for _ in spins[i]:
            for _ in spins[j]:
                expected += energy[i, j]/4
    assert expected < -1.e-8
    assert h.e_corr == pytest.approx(expected, abs=1.e-13)
    assert h.dispersion[0, 1] == pytest.approx(expected, abs=1.e-13)
    method = DLPNO_CCSD_T(mf, led=True, triples=None, c_lmo=s.orb.C_lmo, **options)
    method.kernel()
    assert method.led.dispersion[0, 1] == pytest.approx(expected, abs=1.e-13)
    assert method.fragment_energies.pair_terms['dipole'][0, 1] == pytest.approx(
        expected, abs=1.e-13)


def test_remote_spectator_preserves_closed_fragment_dipole_energy():
    from benchmarks.dlpno_distant_audit import spectator

    bare = spectator(10.)['pairs'][0][1]
    assert bare < -4.e-7
    for atom in ('H', 'He'):
        result = spectator(10., atom, 45.)
        pairs = np.asarray(result['pairs'])
        # Keep the two physical tails to the spectator separate.
        assert np.all(pairs[:2, 2] < 0.)
        assert abs(pairs[0, 1]-bare) < 5.e-14
        assert abs(pairs.sum()-result['dipole']) < 1.e-16
