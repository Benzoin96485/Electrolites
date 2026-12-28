"""Nuclear displacement diagnostics on fixed CC pair ranks."""
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'benchmarks'))
    import dlpno_selection_motion
    return dlpno_selection_motion


def test_nested_contractions_and_ordered_pair_weights(probe):
    t = np.diag([-.1, -.4, -.2])
    k = np.diag([3., 1., 2.])
    a = probe.pair_spectrum(t, k, np.eye(3), True)
    b = probe.pair_spectrum(t, k, np.eye(3), False)
    np.testing.assert_allclose(a.occupations, [.16, .04, .01])
    np.testing.assert_allclose(a.tail, [-.7, -.3, 0.])
    np.testing.assert_allclose(b.occupations, 2*a.occupations)
    np.testing.assert_allclose(b.tail, 2*a.tail)
    np.testing.assert_allclose(abs(b.frame), np.eye(3)[:, [1, 2, 0]])


def test_even_motion_and_gauge_invariance(probe):
    def rotation(theta):
        a, b = np.sin(theta), np.cos(theta)
        return np.array([[b, -a], [a, b]])

    h, mass, theta = .125, 4., .25
    frames = [rotation(-.7), rotation(.3), rotation(.8)]
    samples = []
    for sign, alignment in zip([-1, 0, 1], frames):
        # Both endpoints tilt equally. First differences alone miss this.
        q = alignment.T @ rotation(theta*sign**2) @ np.diag([1. if sign > 0 else -1., 1.])
        samples.append(probe.Pair(q, np.array([.1, .01]), np.array([.5*(sign*h)**2, 0.])))
    a, b = probe.resolved(samples, frames, [1, 2], h, mass)
    assert a['speed_per_bohr'] < 1.e-13
    assert a['excursion'] == pytest.approx(np.sin(theta))
    assert a['bend_per_bohr2'] == pytest.approx(2*np.sin(theta)/h**2)
    assert a['tail_cm2'] == pytest.approx(probe.CM2 / mass)
    assert b['excursion'] < 1.e-14
    assert b['tail_cm2'] == 0.
    assert b['gap'] is None
    with pytest.raises(probe.SelectionError, match='outside'):
        probe.resolved(samples, frames, [3], h, mass)
    samples[0].occupations[1] = .1
    with pytest.raises(probe.SelectionError, match='degenerate'):
        probe.resolved(samples, frames, [1], h, mass)


def test_ties_and_no_other_rank_changes(probe):
    rows = [dict(pair=(0, j), tail_cm2=t) for j, t in enumerate([-2., 1.999, .8])]
    group = probe.leaders(rows[::-1], 'tail_cm2')
    assert group == ((0, 0), (0, 1))
    assert probe.leaders([dict(pair=(0, 0), tail_cm2=0.)], 'tail_cm2') == ()
    choices = {'pno_cc/0,0': 3, 'pno_cc/0,1': 4, 'pno_mp2/0,0': 4,
               'pno_mp2/0,1': 6, 'tno_t0/0,0,1': 8, 'pairs/strong': [True]*4}
    snap = probe.Selection(probe._json(dict(version=1, settings={}, xyz=[], lmo=[], choices=choices)))
    out = probe.increase(snap, group, 1)._decode()['choices']
    assert out == {**choices, 'pno_cc/0,0': 4, 'pno_cc/0,1': 5}
    assert choices == snap._decode()['choices']
    with pytest.raises(probe.SelectionError, match='MP2 space'):
        probe.increase(snap, group, 2)
    with pytest.raises(ValueError, match='unique'):
        probe.increase(snap, group + group, 1)


def test_controls_match_types_and_rank_without_replacement(probe):
    rows = [dict(pair=key, speed_per_bohr=speed, rank=rank, dimension=10)
            for key, rank, speed in [((1, 1), 4, 9.), ((1, 2), 5, 9.), ((0, 1), 4, .1),
                                     ((2, 2), 2, .2), ((1, 3), 10, .3), ((0, 3), 4, 0.)]]
    selected = probe.leaders(rows, 'speed_per_bohr')
    assert probe.controls(rows[::-1], selected) == ((0, 1), (2, 2))
    with pytest.raises(probe.SelectionError, match='Too few'):
        probe.controls(rows, selected, increment=7)


def test_pilot_matches_actual_recompression_and_rank_edit(probe):
    from electrolites.dlpno.selection import evaluate
    from electrolites.dlpno.adaptive_pno import _virtual_spaces

    mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', basis='cc-pvdz', verbose=0)
    mf = probe.reference(mol)
    _, result = probe.local(mf, 'normal')
    snap = result.selection
    z = probe.pilot(mf, 'normal', snap)
    d = snap._decode()['choices']
    spaces = _virtual_spaces(probe._solver(mf, 'normal'), snap, np.eye(4), .98)
    basis = z.virtual.T @ mf.get_ovlp()
    editable = []
    total = 0.
    for k, pair in z.pairs.items():
        r = d['pno_cc/%d,%d' % k]
        if r < len(pair.tail):
            editable.append(k)
        total += pair.tail[r-1]
        q = pair.frame[:, :r]
        direct = basis @ spaces[k]
        np.testing.assert_allclose(q @ q.T, direct @ direct.T, atol=2.e-8)
    base, _, _, _, choices = probe._prepare(probe._solver(mf, 'normal'), snap, 'project', .98)
    base._selection = probe._Decisions(choices, True)
    base.stop_after = 'mp2'
    base.kernel()
    before = base.de_pno_total
    base.recompute_pnos()
    assert base.de_pno_total - before == pytest.approx(total, abs=1.e-12)
    assert editable
    v = np.zeros((3, 3))
    v[1, 0] = 1.
    steps = [.001, .0005]
    records = list(probe.study(mol, v, [16., 1., 1.], steps,
                               anchor=snap, pairs=editable[:1], check=True))
    assert len(records) == 2
    for record in records:
        assert len(record['edited_pairs']) == 1
        assert record['selected_at_bohr'] == steps[0]
        assert record['min_virtual_overlap'] > .999
        assert record['energies']['expanded']['total_cm2'] == pytest.approx(
            record['energies']['original']['total_cm2'] + record['change_cm2'], abs=1.e-7)
        assert record['component_changes_cm2']['hf'] == 0.
    preview, = probe.study(mol, v, [16., 1., 1.], steps[:1], anchor=snap,
                           pairs=[list(editable[0])])
    assert 'energies' not in preview
    assert preview['change_tail_cm2'] == pytest.approx(records[0]['change_tail_cm2'], abs=.01)
    pair = next(q for q in preview['pairs'] if q['pair'] == editable[0])
    assert preview['edited_pairs'][0]['rank'] == pair['rank'] + 1
    assert preview['change_tail_cm2'] == pytest.approx(
        preview['edited_pairs'][0]['tail_cm2'] - pair['tail_cm2'])
    edited = probe.increase(snap, editable[:1], 1)
    direct = [evaluate(probe._solver(probe.reference(mol.set_geom_(
        mol.atom_coords()+sign*steps[0]*v, unit='Bohr', inplace=False)), 'normal'), edited).energy
        for sign in (-1, 0, 1)]
    value = ((direct[0]-direct[1])+(direct[2]-direct[1]))*probe.CM2/steps[0]**2
    assert records[0]['energies']['expanded']['total_cm2'] == pytest.approx(value, abs=20.)
