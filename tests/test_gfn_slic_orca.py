"""Independent native GFN SLIC gradients, static shifts and nonlinear parameters."""
from functools import lru_cache

import numpy as np
import pytest

from benchmarks import gfn_slic_orca as ref
from electrolites.moist_slic import parameter_derivatives
from test_gfn import gfn, require_data


@lru_cache(maxsize=1)
def archive():
    return ref.read()


def test_native_archive():
    rows = archive()['rows']
    assert len(rows) == 96
    assert sum('surface' in row for row in rows.values()) == 74
    assert sum(r['points'] for r in rows.values() if 'surface' in r) == 33118
    for key, cycles in [('2/oh', 499), ('2/oh300', 299)]:
        assert rows[key]['scf'] == f'SCF NOT CONVERGED AFTER {cycles} CYCLES'
        assert 'energy' not in rows[key] and 'gradient' not in rows[key]
        with pytest.raises(ValueError, match='no converged'):
            ref.compare(key, archive())
    assert rows['2/oh1500']['temperature'] == 1500
    for mode in ('water', 'cfc', 'iswig', 'gaussian', 'mix'):
        fd = ref.stencil(archive(), 'scan/'+mode, .001)
        assert abs(fd-rows['2/'+mode]['gradient'][1][0]) < 2.e-9


def test_slic_static_and_dpcm_controls():
    rows = archive()['rows']
    linear = ref.ref.read()['rows']
    for level in ('1/', '2/'):
        shift, base = rows[level+'phi'], rows[level+'formate']
        assert abs(shift['energy']-base['energy']+.01) < 2.e-12
        assert abs(shift['polarization']-base['polarization']+.01) < 1.e-13
        for field in ('populations', 'orbitals', 'gradient'):
            np.testing.assert_allclose(shift[field], base[field], atol=1.e-10, rtol=0.)
        dpcm = linear[level+'dpcm/formate']
        zero = rows[level+'zero']
        assert abs(dpcm['energy']-zero['energy']) < 1.e-10
        np.testing.assert_allclose(dpcm['gradient'], zero['gradient'], atol=1.e-8, rtol=0.)


def material(gfn, key, device):
    c = ref.CASES[key]
    mol = ref.ref.pv.molecule(c.base.geometry())
    mf = gfn(mol, c.gfn, device=device, **ref.settings(c)).run()
    fields, charges = mf.with_solvent._fields, mf.with_solvent.model.q
    d = parameter_derivatives(mf)
    assert mf.with_solvent._fields is fields and mf.with_solvent.model.q is charges
    assert set(d) == set(c.params())
    for name, derivative in d.items():
        fd = ref.stencil(archive(), c.profile+'/'+name, ref.STEPS[name])
        assert abs(derivative-fd) < 2.e-8, (name, derivative, fd)


@pytest.mark.parametrize('key', ['2/formate', '2/custom'])
def test_material(gfn, key):
    material(gfn, key, 'cpu')


def verify(key, device):
    c = ref.CASES[key]
    if c.name == 'oh':
        require_data()
    out = ref.compare(key, archive(), device)
    assert abs(out['energy']) < 7.e-9 and out['gradient'] < 7.e-9
    assert abs(out['polarization']) < 2.e-9 and abs(out['host']) < 2.e-11
    assert abs(out['one_electron']) < 6.e-9 and out['moist_gradient'] < 3.e-9
    assert max(out['charge'], out.get('spin', 0.)) < 7.e-7
    assert out['occupation'] < 5.1e-5 and out['orbital'] < 2.e-6
    assert max(abs(out[k]) for k in ('total_area', 'radii', 'volume')) < 6.e-10
    if not c.offset:
        assert out['distance'] < 1.e-9
        assert max(out['area'], out['width']) < 6.e-10 and out['switch'] < 2.e-13
        assert out['potential'] < 5.e-9 and max(out['weight'], out['apparent']) < 1.e-9
    if c.joint:
        assert max(abs(out[k]) for k in ('compression', 'static')) < 2.e-10
        if not c.offset:
            assert out['gost_energy'] < 8.e-13 and out['pv_element'] < 1.e-12


@pytest.mark.parametrize('key', [k for k, c in ref.CASES.items() if not c.failed])
def test_native_slic(gfn, key):
    verify(key, 'cpu')
