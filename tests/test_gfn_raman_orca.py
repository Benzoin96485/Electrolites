"""Direct GFN Raman output and finite fields with relaxed native dipoles."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_raman_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_archive():
    data = archive()
    rows = data['rows']
    assert len(rows) == 688
    failed = [r for r in rows.values() if 'error' in r]
    assert sum(r['returncode'] == 55 for r in failed) == 12
    assert sum(r['returncode'] == 11 for r in failed) == 8
    assert sum(r['returncode'] == 0 for r in failed) == 1
    assert rows['reference/spin/polar']['error'] == ref.electric.FAILED
    assert rows['reference/gfn1/raman']['error'] == ref.PROPINT
    assert sum('spectrum' in r for r in rows.values()) == 7
    assert sum('dipole' in r for r in rows.values()) == 480
    assert sum('alpha' in r and 'spectrum' not in r for r in rows.values()) == 180
    assert len(rows['reference/metal/polar']['spectrum']) == 2
    # A second group of 144 inputs changes the geometry and field
    # increments while retaining the direction and fixed lab origin.
    for name in ref.WIDE:
        p = rows[f'wide/{name}/-1Y+2']['input']
        b = rows[f'reference/{name}/-1Y+2']['input']
        assert p.split('* xyz')[1] != b.split('* xyz')[1]
        assert 'TolErr 1e-10' in p and 'TolErr 1e-10' not in b
        assert ref._field(name, 'wide').h == 2*ref.STEPS[name]


def test_guards(tmp_path):
    for key, field, value in [
        ('reference/spin/polar', 'returncode', 11),
        ('reference/gfn2/raman', 'error', ''),
        ('reference/gfn1/polar', 'residual', .002),
        ('reference/gfn1/polar', 'displacements', 12),
        ('reference/gfn1/polar', 'derivative', np.zeros((3, 6)).tolist()),
        ('reference/gfn1/polar', 'spectrum', [[0.]*9]*3),
        ('reference/gfn1/polar', 'alpha', np.zeros((3, 4)).tolist()),
        ('reference/sp2/+1X-1', 'nuclear', [0.]*3),
        ('wide/anion/-1Y+2', 'dipole', [np.nan]*3),
        ('wide/gfn2/-1X+1', 'input', ''),
        ('displaced/alpb1/0-1', 'alpha', [[0.]*3]*2),
        ('tight/hot/4+1', 'nuclear', [0.]*3),
    ]:
        data = deepcopy(archive())
        data['rows'][key][field] = value
        with pytest.raises(ValueError):
            ref._validate(data)
    (tmp_path/'old').touch()
    with pytest.raises(ValueError, match='empty folder'):
        ref.generate(tmp_path, exe=tmp_path/'no')


def verify(name, device):
    case = ref.ir.SERIES[name].system
    if case.base.spin or case.model == 'alpb':
        require_data()
    result = ref.compare(name, archive(), device)
    assert result['curvature'] > 1.e-5 and result['residual'] < 1.2e-11
    assert result['translation'] < 1.e-9
    assert result['reference']['dipole'] < 4.e-4
    assert result['reference']['asymmetry'] < 5.e-4
    assert result['reference']['energy'] < (4.e-3 if name == 'metal' else 3.e-4)
    # The wider stencil uses stricter convergence tolerances and reduces
    # cancellation in the mixed derivative of the output dipoles.
    group = 'wide' if name in ref.WIDE else 'reference'
    assert result[group]['dipole'] < (2.5e-5 if name == 'metal' else 1.e-5)
    assert result[group]['asymmetry'] < 8.e-6
    assert result[group]['energy'] < .001
    if 'error' in result:
        assert result['error'] == (ref.electric.BLOCKED if case.moist else ref.electric.FAILED)
        return
    # Reproject the native tensor independently. Match each mode sign
    # before checking individual entries.
    proj = result['projection']
    assert proj['tensor'] < 1.e-6
    assert proj['activity'] < 3.e-6
    assert proj['depolarization'] < 1.e-6
    eq = result['equilibrium']
    if name in ('gfn1', 'gfn2', 'alpb1', 'alpb2'):
        match = result.get('frozen', eq)
        assert match['alpha'] < 1.e-7
        assert match['derivative'] < 1.e-6
        assert match['displaced'] < 1.e-6 and result['displaced'] < 2.e-7
        assert match['activity'] < .00001
        assert match['depolarization'] < 1.e-6
        assert match['tensor'] < 1.e-6
        if case.model == 'alpb':
            assert eq['derivative'] > .5 and eq['activity'] > 8.
    elif name == 'regular':
        assert .001 < eq['derivative'] < .003
        assert .001 < result['displaced'] < .003
        assert eq['tight'] < 3.e-5 and eq['displaced'] < 8.e-5
        assert eq['tight'] < eq['displaced'] < eq['derivative']
    elif name == 'hot':
        assert .08 < eq['derivative'] < .1
        assert result['displaced'] < 1.e-8 and result['tight'] < 1.e-8
    else:
        assert name == 'metal' and 36. < eq['derivative'] < 37.
        assert result['displaced'] < 1.e-5 and result['tight'] < 2.e-5


@pytest.mark.parametrize('name', ref.ir.SERIES)
def test_reference(gfn, name):
    verify(name, 'cpu')


def check_modes(gfn, name, device):
    """End to end with force constants rebuilt from GFN gradients."""
    case = ref.ir.SERIES[name].system
    frozen = case.model == 'alpb'
    if frozen:
        require_data()
    mol = ref.electric.pv.molecule(case.geometry)
    mf = gfn(mol, case.base.gfn, field_origin=np.array(ref.qf.ORIGIN)/ref.electric.gf.BOHR,
             device=device, conv_tol=1.e-12, **case.base.settings()).run()
    ir = ref.ir.read()['rows'][name+'/fine']
    spec = np.array(archive()['rows'][f'reference/{name}/polar']['spectrum'])
    result = mf.raman_spectrum(mass=ir['mass'], step=.001, strict_surface=False,
                               freeze_solvent=frozen)
    assert result['stencil_evaluations'] == 18
    if name == 'alpb2':
        assert len(result['surface_changes']) == 6
    else:
        assert not result['surface_changes']
    modes = result['modes']
    np.testing.assert_allclose(modes['frequency'], spec[:, 0], rtol=0., atol=.006)
    np.testing.assert_allclose(modes['activity'], spec[:, 1], rtol=0., atol=2.e-5)
    np.testing.assert_allclose(modes['depolarization'], spec[:, 2], rtol=0., atol=1.e-6)


@pytest.mark.parametrize('name', ['gfn1', 'alpb2'])
def test_modes(gfn, name):
    check_modes(gfn, name, 'cpu')
