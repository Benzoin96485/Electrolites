"""AO metric, spin conventions and relaxed populations on exported ORCA densities."""
from dataclasses import replace
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import eom_population as bench
from electrolites import eom_population as pop
from electrolites.eom_tracking import EETracker

ROWS = json.loads(bench.eom_grad.DATA.read_text())


def sample(name='nh2_1'):
    group = name.rsplit('_', 1)[0]
    row = ROWS[name]
    mol = bench._molecule(row)
    with np.load(bench.DATA, allow_pickle=False) as data:
        ground, excited, fixed = data[group], data[name], data[group+'_fixed']
    # Synthetic nonsymmetric transitions with no relation between the
    # two directions. Only the relaxed state densities come from ORCA.
    rng = np.random.default_rng(234)
    forward, reverse = rng.normal(scale=.02, size=(2, *ground.shape))
    return pop.State(mol, row['index'], row['energy'], row['excitation'], 0.,
                     ground, excited, fixed, excited, forward, reverse)


@pytest.mark.parametrize('name', sorted(ROWS))
def test_difference(name):
    state = sample(name)
    s = state.mol.intor_symmetric('int1e_ovlp')
    for spin in (False, True):
        d = state.excited-state.ground
        if not spin:
            d = d.sum(axis=0)
        ndo = state.ndo(spin_resolved=spin)
        c, w = ndo.coefficients, ndo.occupations
        assert_allclose(d @ s @ c, c*w[..., None, :], atol=1e-10)
        assert_allclose(c.swapaxes(-1, -2) @ s @ c,
                        np.broadcast_to(np.eye(len(s)), c.shape), atol=1e-10)
        a, b = ndo.split()
        assert_allclose(a-b, d, atol=1e-10)
        assert_allclose(a @ s @ b, 0., atol=1e-10)
        assert min(np.linalg.eigvalsh(x).min() for x in (a, b)) > -1e-12
        report = state.analyze(spin_resolved=spin)
        assert_allclose(report['weight'], np.sum(abs(w))*.5, atol=2e-8)
        for key in ('mulliken', 'lowdin'):
            p = report[key]
            charge, sz = bench._partition(state.mol, s, state.excited, key)
            assert_allclose(p['charges'], charge, atol=1e-11)
            assert_allclose(p['spin'], sz, atol=1e-11)
            assert_allclose(p['detachment']-p['attachment'], p['delta_charges'], atol=1e-11)
            if spin:
                assert_allclose(p['attachment_spin']-p['detachment_spin'], p['delta_spin'],
                                atol=1e-11)
            else:
                assert 'attachment_spin' not in p


def test_spin_redistribution():
    state = sample()
    # An opposite change of equal magnitude leaves the total charge
    # density invariant, even when attachment in each spin is nonzero.
    d = state.excited-state.ground
    step = np.stack([d[0], -d[0]])
    state = replace(state, excited=state.ground+step)
    assert state.analyze()['weight'] < 1e-12
    result = state.analyze(spin_resolved=True)
    assert result['weight'] > .01
    assert_allclose(result['lowdin']['delta_charges'], 0., atol=1e-12)
    assert abs(result['lowdin']['delta_spin']).max() > .001


@pytest.mark.parametrize('spin', [False, True])
def test_ordered_transitions(spin):
    state = sample()
    s = state.mol.intor_symmetric('int1e_ovlp')
    for direction, dm in (('0k', state.dm_0k), ('k0', state.dm_k0.transpose(0, 2, 1))):
        if not spin:
            dm = dm.sum(axis=0)
        w, h, p = state.nto(direction, spin_resolved=spin)
        assert_allclose((p*w[..., None, :]) @ h.swapaxes(-1, -2), dm, atol=1e-12)
        for c in (p, h):
            assert_allclose(c.swapaxes(-1, -2) @ s @ c,
                            np.broadcast_to(np.eye(len(s)), c.shape), atol=1e-11)
    scaled = replace(state, dm_0k=-3*state.dm_0k, dm_k0=-state.dm_k0/3)
    a, b = state.analyze()['mulliken'], scaled.analyze()['mulliken']
    for k in ('charges', 'spin', 'attachment', 'detachment'):
        assert_allclose(a[k], b[k])
    for k, scale in (('transition_0k', -3), ('transition_k0', -1/3)):
        assert_allclose(scale*a[k], b[k], atol=1e-12)
    triplet = replace(state, dm_0k=np.stack((state.dm_0k[0], -state.dm_0k[0])))
    assert triplet.nto().singular_values.max() == 0
    assert triplet.nto(spin_resolved=True).singular_values.max() > .01


def test_selection_and_errors():
    def window(indices=None, n=None, tracker=None):
        return pop._window(indices, n, tracker, 1e-12, 1e-9)

    assert window() == ((0,), 2)
    assert window([1, 0]) == ((1, 0), 3)
    assert window(None, 3, EETracker()) == (None, 3)
    for args in [([],), ([1, 1],), ([None],), ([0, 1], 1), ([True],), ([-1],),
                 ([0], 2, EETracker()), (None, None, EETracker())]:
        with pytest.raises(ValueError):
            window(*args)
    state = sample()
    for kwargs in (dict(relaxed=1), dict(spin_resolved='both'), dict(methods='mbis'),
                   dict(block_size=0)):
        with pytest.raises(ValueError):
            state.analyze(**kwargs)
    with pytest.raises(ValueError):
        state.nto('unknown')


def test_invalid_state():
    state = sample()
    with pytest.raises(ValueError, match='finite'):
        replace(state, f=np.nan)
    with pytest.raises(ValueError, match='finite'):
        replace(state, fixed_excited=np.full_like(state.excited, np.inf))
    with pytest.raises(ValueError, match='spin pairs'):
        replace(state, dm_k0=state.dm_k0.sum(axis=0))
    with pytest.raises(ValueError, match='real'):
        replace(state, ground=state.ground.astype(complex))
