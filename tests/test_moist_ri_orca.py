"""ORCA RI-J controls, frozen-seed replay and native force convention."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks import moist_ri_orca as ref


@lru_cache(maxsize=1)
def records():
    return ref.read()


def test_inputs_and_seeded_protocol():
    data = records()
    assert data.keys() == ref.CASES.keys()
    assert 4*sum(len(d['rows']) for d in data.values()) == 56
    for name, case in ref.CASES.items():
        assert 'MOREAD' in case.deck('increment')
        assert ' ESP exact\n' in case.deck('exact')
        assert (' ESP ri\n' in case.deck('increment')) == (not case.preset)
        assert 'DirectResetFreq 100 ' in case.deck('increment')
        assert 'DirectResetFreq 1 ' in case.deck('reset')
        for row in data[name]['rows']:
            baseline = np.asarray(row['exact']['values'])
            reset = np.asarray(row['reset']['values'])
            assert abs(baseline-reset).max() < 2.e-9
            assert abs(baseline[0]-row['increment']['values'][0]) > 5.e-6
        r = data[name]['rows'][0]
        diff = np.asarray(r['increment']['surface'])-r['exact']['surface']
        assert abs(diff[:, 4]).max() > 1.e-5
        assert abs(np.asarray(r['seed'])-r['exact']['density']).max() > 1.e-3


@pytest.mark.parametrize('field', ['control', 'cycles', 'seed', 'weight', 'force', 'count'])
def test_corrupt_record(field, tmp_path):
    data = json.loads(ref.DATA.read_text())
    item = data['cases']['cpcm']
    row = item['rows'][0]
    if field == 'control':
        item['inputs']['reset'] = item['inputs']['increment']
    elif field == 'cycles':
        row['increment']['cycles'] = 100
    elif field == 'seed':
        row['seed'][0][0] += .01
    elif field == 'weight':
        row['increment']['surface'][0][5] = np.nan
    elif field == 'force':
        row['reset']['values'].pop()
    else:
        row['exact']['points'] -= 1
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ref.read(path)


def check_case(name, mode, *, gpu=False):
    result = ref.compare(name, records()[name], mode, gpu=gpu)
    assert result['matched'] == min(result['points'], result['native_points'])
    if name.endswith('iswig'):
        assert result['native_points']-result['matched'] <= 3
    else:
        assert result['native_points'] == result['points']
    assert result['missing_area'] < 3.e-9
    assert max(result['distance'], result['area']) < 2.e-9
    assert abs(result['energy']) < 2.e-9
    assert abs(result['medium']) < 2.e-9
    assert result['gradient'] < 2.e-8
    assert result['density'] < 5.e-8
    assert result['potential'] < 3.e-9
    assert result['weight'] < 3.e-9
    if ref.CASES[name].method not in ('cpcm', 'cosmo'):
        assert result['apparent'] < 3.e-9
    if mode == 'reset':
        assert result['rebuilds'] == list(range(1, result['updates']+1))
        assert abs(result['linear_correction']) < 1.e-14
    if mode == 'increment':
        assert result['rebuilds'] == [1]
        assert 5.e-6 < result['linear_correction'] < 2.e-5
    if name == 'cpcm':
        gap = result['native_derivative_gap']
        if mode == 'increment':
            assert 9.e-6 < gap < 10.e-6
        else:
            assert abs(gap) < 2.e-9


@pytest.mark.parametrize('name', list(ref.CASES))
def test_increment(name):
    check_case(name, 'increment')


@pytest.mark.parametrize('name', ['cpcm', 'nh2', 'iefpcm-iswig'])
@pytest.mark.parametrize('mode', ['reset', 'exact'])
def test_reference(name, mode):
    check_case(name, mode)


def test_orbital_and_force_controls(monkeypatch):
    """Probe both operators at the actual native final density."""
    from scipy.spatial import cKDTree
    from electrolites import moist
    case = ref.CASES['cpcm']
    mf, cfg = ref.reference(case), ref.settings(case)
    exact = moist.Continuum(mf.mol, **cfg)
    fit = moist.Continuum(mf.mol, esp='ri', ri_auxbasis=ref.AUX, **cfg)
    row = records()['cpcm']['rows'][0]
    data = row['increment']
    seed, d = np.asarray(row['seed']), np.asarray(data['density'])
    v0 = exact._solute(seed)[0]
    q0 = exact._matrix @ v0
    direct = exact._solute(d)[0]
    fitted = fit._solute(d)[0]
    inc = v0+fitted-fit._solute(seed)[0]
    table = np.asarray(data['surface'])
    dist, ix = cKDTree(table[:, :3]).query(exact.surface['grid_coords'])
    assert dist.max() < 1.e-9 and len(set(ix)) == len(ix)
    assert abs(inc-table[ix, 4]).max() < 1.e-9
    assert abs(direct-table[ix, 4]).max() > 1.e-4
    assert abs(fitted-table[ix, 4]).max() > 3.e-3
    q = exact._matrix @ inc
    ef = mf.get_fock(dm=d)
    overlap = mf.get_ovlp()

    def residual(f):
        m = (ef+f) @ d @ overlap
        return abs(m-m.T).max()

    fi = exact._fock(q0[None])[0]+fit._fock((q-q0)[None])[0]
    assert residual(fi) < 1.e-8
    for operator in (exact, fit):
        assert residual(operator._fock(q[None])[0]) > 1.e-5
    # Re-diagonalize this Fock matrix to form the orbital-energy-weighted
    # density for the Pulay term. Hold it fixed between the two comparisons.
    mf.mo_energy, mf.mo_coeff = mf.eig(ef+fi, overlap)
    mf.mo_occ = mf.get_occ(mf.mo_energy, mf.mo_coeff)
    mf.converged = True
    grad = mf.nuc_grad_method().kernel()
    native = np.reshape(data['values'][1:], (3, 3))
    assert abs(grad+exact.grad(d)-native).max() < 2.e-8
    monkeypatch.setattr(exact, '_solute', lambda _: (inc, None))
    assert abs(grad+exact.grad(d)-native).max() > 3.e-6
