"""Native xTB parameter file ordering, transfer and control experiments."""
from copy import deepcopy
from importlib.util import find_spec
import json

import pytest

from benchmarks import gfn_parameters as bench
from electrolites.gfn_parameters import parameters, repair_orca7_export, write_parameters

DATA = json.loads(bench.ARCHIVE.read_text())


def test_orca_comparison():
    assert set(DATA) == {m+'_'+n for m, n in bench.systems()}
    bench.replay(DATA)
    affected = 0
    for key, sample in DATA.items():
        x = sample['modes']
        assert x['std'] == x['fixed'] == x['builtin']
        assert x['raw'] == x['export']
        name = key.split('_')[1]
        if name in ('water', 'oh', 'znh2'):
            assert x['builtin'] == x['export']
        else:
            assert abs(x['builtin']['energy']-x['export']['energy']) > .03
            assert x['builtin']['gradient'] != x['export']['gradient']
            affected += 1
        assert sample['sha256'] == DATA[key.removeprefix('sp').split('_')[0]+'_water']['sha256']
        if 'minimal' in sample:
            mini = sample['minimal']
            assert mini['w'] == mini['r'] and mini['d'] == 'dry'
            assert (mini['w'] == mini['b']) == (name == 'water')
    assert affected == 16
    assert sum('minimal' in row for row in DATA.values()) == 6
    assert DATA['GFN2_auf']['modes']['export']['energy'] == pytest.approx(-6.368160023138, abs=1.e-11)
    assert DATA['GFN2_auf']['modes']['builtin']['energy'] == pytest.approx(-8.577870347000, abs=1.e-11)


@pytest.mark.parametrize('version', [1, 2])
def test_mixed_order(version, tmp_path):
    # Unique artificial values for each field. The starting p occupation
    # exceeds shell capacity and must not pass as an ordinary dxtb import.
    el = dict(shells=['3d', '4s', '4p'], levels=[-8., -5., -4.],
              ngauss=[4, 6, 6], slater=[2.6, 1.5, 1.2], lgam=[1., 2., 3.],
              shpoly=[.1, .2, .3], kcn=[.7, .5, .4], refocc=[2., 0., 9.],
              gam=.3, gam3=0., zeff=7., arep=1.1, en=2., xbond=0.,
              dkernel=0., qkernel=0., mprad=0., mpvcn=0.)
    raw = {'meta': {'name': f'GFN{version}-xTB'}, 'element': {'Cu': el}}
    original = deepcopy(raw)
    path = tmp_path/'example.json'
    write_parameters(path, version, raw, layout='orca7-export')
    fixed = parameters(version, path)
    assert raw == original
    assert fixed == repair_orca7_export(raw, version)
    cu = fixed['element']['Cu']
    for field in ('shells', 'levels', 'ngauss', 'slater'):
        assert cu[field] == el[field]
    assert cu['refocc'] == [9., 2., 0.]
    assert cu['lgam'] == [3., 1., 2.]
    assert cu['shpoly'] == [.3, .1, .2]
    assert cu['kcn'] == ([.4, .7, .5] if version == 2 else [.7, .5, .4])
    with pytest.raises(ValueError, match='occupations'):
        parameters(version, raw)
    with pytest.raises(ValueError, match='source'):
        parameters(version, layout='orca7-export')
    with pytest.raises(ValueError, match='expected'):
        parameters(3-version, path)
    with pytest.raises(ValueError, match='layout'):
        parameters(version, path, layout='guess')
    for name, value in [('lgam', [0, 1, 2]), ('ngauss', [3.5, 3, 3]),
                        ('kcn', [1., 2.]), ('gam3', float('nan')), ('shells', ['4d', '2d', '3s'])]:
        bad = deepcopy(fixed)
        bad['element']['Cu'][name] = value
        with pytest.raises(ValueError):
            parameters(version, bad)


@pytest.mark.parametrize('version', [1, 2])
def test_parameter_audit(version):
    check = DATA[f'GFN{version}_water']['audit']
    assert check['elements'] == 86
    assert check['affected'] == (dict(refocc=41, lgam=41, shpoly=41) if version == 1 else
                                 dict(refocc=24, lgam=41, shpoly=41, kcn=41))
    assert check['max_corrected'] < 4.e-15


@pytest.mark.skipif(find_spec('dxtb') is None, reason='optional GFN parameter data')
@pytest.mark.parametrize('version', [1, 2])
def test_standard_source_independent_copies(version, tmp_path):
    params = parameters(version)
    assert len(params['element']) == 86
    assert params['element']['Cu']['shells'] == ['3d', '4s', '4p']
    params['element']['Cu']['shpoly'][0] -= .1
    assert params != parameters(version)
    path = tmp_path/'test.json'
    write_parameters(path, version, params)
    assert parameters(version, path) == params
