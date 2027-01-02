"""Native finite fields and their independent free-energy derivatives."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_electric_orca as ref
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_archive():
    data = archive()
    rows = data['rows']
    assert len(ref.SERIES) == 43 and len(rows) == 606
    assert len(data['controls']) == 36
    assert sum('polar' in row for row in rows.values()) == 8
    assert sum('error' in row for row in rows.values()) == 35
    for key, series in ref.SERIES.items():
        center, polar = rows[key+'/zero'], rows[key+'/polar']
        if series.polar_error:
            # SCF RESPONSE CopyBlock failures can exit with shell status 0.
            assert polar['returncode'] == (55 if series.moist else 0)
            assert 'energy' not in polar
        mu, diag, tensor = ref.stencil(data, key)
        tol = 1.3e-6 if series.model == 'joint' and series.name == 'fecl2' else 4.e-7
        assert abs(mu-center['dipole']).max() < tol
        assert np.isfinite(tensor).all() and np.isfinite(diag).all()
        charge = series.geometry[0]
        if charge:
            # The native EnGrad file under field lacks the net -Q F.
            shifted = rows[key+'/y+1']
            lab = rows[key+'/lab']
            field = series.field('y+1')
            origin = np.array(series.origin)/ref.gf.BOHR
            assert abs(shifted['energy']-lab['energy']-charge*(field@origin)) < 1.e-9
            dm = np.array(shifted['dipole'])-lab['dipole']
            np.testing.assert_allclose(dm, -charge*origin, atol=3.e-7, rtol=0.)
            np.testing.assert_allclose(np.sum(shifted['gradient'], 0), 0., atol=3.e-10, rtol=0.)
            assert abs(charge*field).max() > 1.e-5
    for level in (1, 2):
        base = f'GFN{level}/water/'
        gas = ref.stencil(data, base+'gas/300')[2]
        pv = ref.stencil(data, base+'pv/300')[2]
        np.testing.assert_allclose(pv, gas, atol=5.e-6, rtol=0.)
        zero = data['controls'][f'external/GFN{level}/zero']
        assert abs(zero['energy']-rows[base+'gas/300/zero']['energy']) < 2.e-8
        assert data['controls'][f'external/GFN{level}/field']['returncode'] == 55


def test_archive_guards(tmp_path):
    for field, value in [('nuclear', [2., 3., 4.]), ('gradient', [[0., 1., 0.]]),
                         ('energy', np.nan), ('dipole', [0., 1.]), ('input', '')]:
        data = deepcopy(archive())
        data['rows']['GFN1/water/regular/300/z+1'][field] = value
        with pytest.raises(ValueError):
            ref._validate(data)
    data = deepcopy(archive())
    data['rows']['spGFN2/oh/gas/1500/polar']['returncode'] = 55
    with pytest.raises(ValueError, match='Polar 1 failure'):
        ref._validate(data)
    (tmp_path/'old').touch()
    with pytest.raises(ValueError, match='empty folder'):
        ref.generate(tmp_path, exe=tmp_path/'unavailable')


def verify(key, device):
    s = ref.SERIES[key]
    if s.base.spin or s.model == 'alpb':
        require_data()
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 8.e-8 and out['gradient'] < 3.e-8
    assert abs(out['field_energy']) < 8.e-8
    assert out['dipole'] < 1.4e-6 and out['field_dipole'] < 1.4e-6
    assert out['residual'] < 1.1e-9 and out['curvature'] > 1.e-4
    assert out['symmetry'] < 3.e-9
    assert out['d_energy'] < 4.e-7
    if s.name == 'cuhp':
        # The near-singular transverse response needs the finer field.
        assert out['d2_energy'] < (7.e-4 if s.tight else .018)
        assert out['d_dipole'] < (3.e-4 if s.tight else .045)
    elif s.name == 'fecl2':
        assert out['d2_energy'] < 1.e-4
        if s.model == 'joint':
            assert out['d_dipole'] < (.002 if s.tight else .008)
        else:
            assert out['d_dipole'] < .00015
    else:
        assert out['d2_energy'] < 5.e-6
        assert out['d_dipole'] < 8.e-6
    if key in ref.SCANS:
        # The independent energy derivative distinguishes the analytic
        # field gradient from the nonzero-field native EnGrad output.
        assert abs(out['d_geometry']) < 6.e-8
        assert abs(out['engrad']) > 2.e-4
    if s.polar_error:
        assert 'polar' not in out and out['error'] == s.polar_error
    elif s.model == 'alpb':
        assert out['polar'] > .2
        assert out['frozen'] < 4.e-6
    elif s.temperature == 300:
        assert out['polar'] < 4.e-6
    else:
        # ORCA prints a tensor for these hot common-orbital references.
        # It has a measurable discrepancy against both field stencils.
        assert out['polar'] > .003


@pytest.mark.parametrize('key', ref.SERIES)
def test_native_field(gfn, key):
    verify(key, 'cpu')
