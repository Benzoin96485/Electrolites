"""Native QField, property and CP-SCF controls including separate tensor jobs."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_qfield_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_archive():
    data = archive()
    rows = data['rows']
    assert len(ref.SERIES) == 21 and len(rows) == 844
    assert sum('gradient' in row for row in rows.values()) == 8
    assert sum('tensor' in row for row in rows.values()) == 24
    assert sum('error' in row for row in rows.values()) == 16
    for key in ('spin', 'spin-tight'):
        for mode in ('dq', 'qq'):
            assert rows[key+'/'+mode]['returncode'] == 0
            assert rows[key+'/'+mode]['error'] == ref.electric.FAILED
    for key in ('hot', 'metal', 'hot-tight', 'metal-tight'):
        assert np.min(np.diag(rows[key+'/qq']['tensor'])) < 0.
        assert np.min(ref.stencil(data, key)[1]) > 0.
    for key, status in [('gfn1', 11), ('gfn2', 6)]:
        # Both individual tensors survive the native response solver.
        assert rows[key+'/polar']['returncode'] == status
        assert 'tensor' in rows[key+'/dq'] and 'tensor' in rows[key+'/qq']
    for key in ('sp1', 'sp2', 'cation', 'anion', 'slic-tight'):
        for mode in ('dq', 'qq'):
            assert rows[key+'/'+mode]['returncode'] == 55
    for key in ('gfn1', 'gfn2'):
        shifted, lab = rows[key+'/zero'], rows[key+'-lab/zero']
        assert shifted['energy'] == lab['energy']
        mu = np.array(lab['moments'][:3])
        t = np.array(ref.ORIGIN)/ref.electric.gf.BOHR
        q = np.array(lab['moments'][3:])-mu[ref.I]*t[ref.J]-mu[ref.J]*t[ref.I]
        np.testing.assert_allclose(shifted['moments'], np.r_[mu, q], atol=2.e-7, rtol=0.)
    # An independent calculation at the same combined dipole and QField.
    assert rows['mixed/zero']['energy'] == rows['gfn2/mixed']['energy']
    np.testing.assert_array_equal(rows['mixed/zero']['moments'], rows['gfn2/mixed']['moments'])


def test_archive_guards(tmp_path):
    for key, name, value in [('gfn2/XX-2', 'input', ''), ('cation/XY+1', 'moments', [0.]*3),
                             ('gfn1/ZZ+2', 'energy', np.nan), ('gfn1/grad', 'gradient', []),
                             ('hot/dq', 'tensor', [[1., 2.]]), ('gfn1/polar', 'returncode', 0),
                             ('hot-tight/qq', 'cp_residual', 2.e-7),
                             ('sp2/zero', 'nuclear', [1.]*9)]:
        data = deepcopy(archive())
        data['rows'][key][name] = value
        with pytest.raises(ValueError):
            ref._validate(data)
    (tmp_path/'old').touch()
    with pytest.raises(ValueError, match='empty folder'):
        ref.generate(tmp_path, exe=tmp_path/'no')


def verify(key, device):
    s = ref.SERIES[key]
    if s.system.base.spin or s.system.model == 'alpb':
        require_data()
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 8.e-8 and abs(out['mixed_energy']) < 8.e-8
    metal = key.startswith('metal')
    assert max(out['moments'], out['mixed_moments']) < (1.e-6 if metal else 1.2e-7)
    assert out['residual'] < 1.1e-10 and out['curvature'] > 1.e-4
    assert out['symmetry'] < 1.e-7
    assert out['d_energy'] < (7.e-7 if metal or s.system.base.spin else 1.e-7)
    diag = 1.5e-3 if metal else 2.2e-4 if s.system.base.spin else 3.e-6
    assert out['d2_energy'] < diag
    limits = {'metal': .08, 'metal-tight': 6.e-4, 'gfn2-lab': 3.e-4, 'gfn2': 5.e-4,
              'hot': 1.3e-4, 'spin': 1.3e-4, 'sp2': 7.e-5}
    assert out['jacobian'] < limits.get(key, 5.e-5)
    if s.gradient:
        assert out['gradient'] < 4.e-7
    if 'native_dq' in out:
        if s.system.temperature == 300:
            prefix = 'frozen_' if s.system.model == 'alpb' else 'native_'
            for block in ('dq', 'qq', 'traceless_dq', 'traceless_qq'):
                assert out[prefix+block] < 1.e-4
        if s.system.model == 'alpb':
            assert out['native_qq'] > .1
        elif s.system.temperature > 300:
            assert out['native_qq'] > (1.e5 if metal else 90.)
            assert out['native_dq'] > (30. if metal else .01)
    elif not s.mixed:
        assert 'dq_error' in out and 'qq_error' in out


@pytest.mark.parametrize('key', ref.SERIES)
def test_native(gfn, key):
    verify(key, 'cpu')
