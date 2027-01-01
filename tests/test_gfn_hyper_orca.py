"""Native GFN electric-field stencils and direct Hyperpol failure controls."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_hyper_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_archive():
    data = archive()
    rows = data['rows']
    assert len(ref.SERIES) == 21 and len(rows) == 1309
    assert sum('error' in row for row in rows.values()) == 28
    for key, s in ref.SERIES.items():
        if '-' in key:
            assert rows[key.split('-')[0]+'/zero'] == rows[key+'/zero']
        if s.mixed or '-' in key:
            continue
        for mode in ref.CONTROLS:
            row = rows[key+'/'+mode]
            if s.system.moist:
                assert row['error'] == ref.electric.BLOCKED and row['returncode'] == 55
            else:
                assert row['returncode'] == 0 and 'energy' not in row
                assert row['error'] == (ref.electric.FAILED if s.system.base.spin else ref.PROPERTIES)

    # Duplicated physical fields reached using independent step sizes.
    for base, other in [('gfn2', 'gfn2-fine'), ('metal', 'metal-fine'),
                        ('metal-broad', 'metal-wide'), ('anion-wide', 'anion')]:
        for axis in ref.AXES:
            for sign in ('+', '-'):
                assert rows[base+f'/{axis}{sign}1'] == rows[other+f'/{axis}{sign}2']


def test_guards(tmp_path):
    for key, name, value in [('gfn2/xy-2', 'input', ''), ('sp1/xyz+1', 'dipole', [0.]*4),
                             ('hot/z+2', 'energy', np.nan), ('cation/zero', 'nuclear', [1.]*3),
                             ('joint/hyper', 'returncode', 0), ('spin/both', 'diagnostic', '')]:
        data = deepcopy(archive())
        data['rows'][key][name] = value
        with pytest.raises(ValueError):
            ref._validate(data)
    (tmp_path/'old').touch()
    with pytest.raises(ValueError, match='empty folder'):
        ref.generate(tmp_path, exe=tmp_path/'no')


def test_stencil_sign_order_and_units():
    """Exact cubic energy with all independent tensor entries different."""
    rng = np.random.default_rng(8736)
    x = rng.normal(size=(3, 3, 3))
    beta = x+x.transpose(1, 2, 0)+x.transpose(2, 0, 1)
    beta = beta+beta.transpose(0, 2, 1)
    rows = {}
    for step in ['zero', *ref.STEPS]:
        field = ref.SERIES['gfn2'].field(step)[:3]
        vec = beta@field@field
        rows['gfn2/'+step] = dict(energy=-field@vec/6, dipole=vec/2)
    result, d3, d2 = ref.stencil(dict(rows=rows), 'gfn2')
    np.testing.assert_allclose(result, beta, rtol=0., atol=2.e-14)
    for a, b, direction in zip(d3, d2, ref.AXES.values()):
        expected = beta@direction@direction
        assert abs(a-expected@direction) < 5.e-14
        np.testing.assert_allclose(b, expected, rtol=0., atol=2.e-14)


def verify(key, device):
    s = ref.SERIES[key]
    if s.system.base.spin or s.system.model == 'alpb':
        require_data()
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 8.e-8 and out['dipole'] < 1.2e-6
    assert out['residual'] < 1.1e-10 and out['curvature'] > 1.e-4
    assert out['symmetry'] < 1.e-8+out['beta']*1.e-10
    assert out['interaction'] > 0.
    # Keep noise-limited stencils and test the wider steps independently.
    limits = {
        'metal-fine': (.065, .065, .7), 'metal': (.017, .017, .12),
        'metal-wide': (.001, .004, .0022), 'metal-broad': (.0025, .006, .0004),
        'anion': (.0018, .0027, .0001), 'anion-wide': (.0004, .0004, .0001),
    }
    component, direction, energy = limits.get(key, (9.e-5, 1.4e-4, 5.e-4))
    assert out['d2_dipole'] < component
    assert out['directional'] < direction
    assert out['d3_energy'] < energy
    if s.system.model == 'alpb':
        assert out['frozen'] > .1


@pytest.mark.parametrize('key', ref.SERIES)
def test_native(gfn, key):
    verify(key, 'cpu')
