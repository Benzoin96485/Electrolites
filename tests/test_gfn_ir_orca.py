"""Full and translation-reduced ORCA 7 frequency and spectral comparisons."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_ir_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_archive():
    data = archive()
    rows = data['rows']
    assert len(ref.SERIES) == 14 and len(rows) == 35
    assert sum(row['translated'] for row in rows.values()) == 6
    assert rows['gfn1/default']['count'] == 12
    assert rows['gfn1/fine']['count'] == 18
    assert rows['cation/default']['count'] == 30
    for key, (s, step) in ref.CASES.items():
        row = rows[key]
        h = ref._matrix(row)
        np.testing.assert_array_equal(h.T, h)
        if step == 'default':
            assert ' Freq ' in row['input']
        else:
            assert 'NumHessTransInvar false' in row['input']
        charge = s.system.geometry[0]
        if charge:
            apt = np.array(row['dipole_derivative']).reshape(-1, 3, 3)
            np.testing.assert_allclose(apt.sum(0), np.eye(3)*charge, atol=1.e-4, rtol=0.)


def test_guards(tmp_path):
    for field, value in [('mass', [-1., 2., 3.]), ('hessian', [[]]), ('input', ''),
                         ('dipole_derivative', [[0.]*3]*2), ('translated', True),
                         ('frequency', [0.]*3), ('intensity', [np.nan]*9), ('count', 12)]:
        data = deepcopy(archive())
        data['rows']['gfn2/fine'][field] = value
        with pytest.raises(ValueError):
            ref._validate(data)
    (tmp_path/'old').touch()
    with pytest.raises(ValueError, match='empty folder'):
        ref.generate(tmp_path, exe=tmp_path/'no')


def system(key):
    case = ref.SERIES[key].system
    if case.base.spin or case.model == 'alpb':
        require_data()
    return case


def verify(key, device):
    system(key)
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 8.e-8
    assert out['charge'] < 1.e-10
    assert out['residual'] < 1.1e-10 and out['curvature'] > 1.e-4
    assert out['extrapolated'] < 1.e-6
    for name in ref.STEPS:
        if name == 'default' and key not in ref.DEFAULT:
            continue
        row = out[name]
        assert row['frequency'] < .002
        assert row['apt'] < 1.e-5
        assert row['projection'] < .001
        assert row['intensity'] < .02


@pytest.mark.parametrize('key', ref.SERIES)
def test_reference(gfn, key):
    verify(key, 'cpu')


def check_modes(gfn, key, device):
    """Recompute the Cartesian Hessian from scratch, on the same bohr stencil."""
    case = system(key)
    row = archive()['rows'][key+'/fine']
    mol = ref.electric.pv.molecule(case.geometry)
    mf = gfn(mol, case.base.gfn, field_origin=np.array(ref.qf.ORIGIN)/ref.electric.gf.BOHR,
             device=device, conv_tol=1.e-12, **case.base.settings()).run()
    # Match the original full ORCA stencil, including branch changes.
    result = mf.ir_spectrum(mass=row['mass'], step=ref.STEPS['fine'], strict_surface=False)
    assert result['stencil_evaluations'] == 6*mol.natm
    assert len(result['surface_changes']) == {'alpb2': 6, 'gost': 2, 'joint': 2}.get(key, 0)
    assert result['gradient_asymmetry'] < (6.e-5 if key == 'alpb2' else 1.e-6)
    h = result['hessian'].transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)
    np.testing.assert_allclose(h, ref._matrix(row), atol=3.e-6, rtol=0.)
    apt = result['displaced_dipole_derivative'].reshape(3*mol.natm, 3)
    np.testing.assert_allclose(apt, row['dipole_derivative'], atol=1.e-6, rtol=0.)
    freq = np.array(row['frequency'])
    modes = result['modes']
    np.testing.assert_allclose(modes['frequency'], freq[freq > 0], rtol=0., atol=.02)
    np.testing.assert_allclose(modes['ir_intensity'], np.array(row['intensity'])[freq > 0],
                               rtol=0., atol=.01)
    # A supplied Cartesian Hessian skips displacements.
    other = mf.ir_spectrum(h, mass=row['mass'])
    assert other['stencil_evaluations'] == 0
    np.testing.assert_allclose(other['modes']['ir_intensity'], modes['ir_intensity'],
                               atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('key', ['gfn1', 'gfn2', 'hot', 'alpb2', 'gost', 'joint'])
def test_hessian(gfn, key):
    check_modes(gfn, key, 'cpu')
