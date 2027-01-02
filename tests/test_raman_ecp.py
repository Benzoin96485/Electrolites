"""Static scalar-ECP Raman response against independent displacements."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import raman_ecp as bench
from electrolites import _raman, vibrations as vib


@pytest.mark.parametrize('name,step,limit', [
    ('rhf', .004, 3.e-6), ('uhf', .0005, 3.e-4), ('local', .004, 4.e-6),
    ('rhf-pcm', .004, 3.e-6), ('uhf-pcm', .00025, .001),
    ('pbe0', .0005, .0002), ('pbe', .0005, .001), ('tpssh-pcm', .0005, .0002)])
def test_displaced_response(name, step, limit):
    row = bench.check(name, step=step)
    assert row['derivative'] < limit
    assert row['asymmetry'] < 1.e-7
    assert row['translation'] < 1.e-6
    assert row['residual'] < 2.1e-11


def test_small_field_reference():
    row = bench.check('rhf-pcm', field=.001)
    assert row['derivative'] < 3.e-6
    assert row['asymmetry'] < 1.e-6


def test_field_sensitivity():
    mf = bench.scf_ir_ecp.solve('uhf')
    with pytest.warns(RuntimeWarning, match='halving'):
        vib.raman_derivative(mf)


@pytest.mark.parametrize('name', ['rhf', 'rhf-pcm', 'pbe0'])
def test_supplied_hessian_and_isotopes(name):
    mf = bench.scf_ir_ecp.solve(name)
    m = mf.mol
    m.nucprop = {2: {'mass': 2.0141}}
    charges = m.atom_charges().copy()
    env = m._env.copy()
    dm = mf.make_rdm1().copy()
    gradient_type = type(mf.nuc_grad_method())
    options = dict(step=.001, extrapolate=False, laser_nm=532.)
    native = vib.raman(mf, **options)
    h = vib.ir(mf)['hessian']
    ref = vib.raman(mf, h, mass=[22.98976928, 2.0141, 1.008], **options)
    assert len(native['cycles']) == len(ref['cycles']) == 13
    for key in ('frequency', 'activity', 'depolarization', 'stokes', 'derivative'):
        assert_allclose(native[key], ref[key], atol=2.e-6, rtol=2.e-6)
    np.testing.assert_array_equal(m.atom_charges(), charges)
    np.testing.assert_array_equal(m._env, env)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    assert type(mf.nuc_grad_method()) is gradient_type


def test_guards():
    mf = bench.scf_ir_ecp.solve('rhf')
    with pytest.raises(NotImplementedError, match='all-electron'):
        _raman.reference(mf)
    with pytest.raises(NotImplementedError, match='fitting'):
        vib.raman(mf.density_fit().run())
    model = mf.PCM()
    model.with_solvent.set(method='IEF-PCM', lebedev_order=9)
    model.run()
    with pytest.raises(NotImplementedError, match='Gaussian C-PCM'):
        vib.raman_derivative(model)
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        vib.raman_derivative(mf)


def test_archive():
    data = json.loads(bench.DATA.read_text())
    assert data['version'] == 'ORCA 7.0.0'
    assert set(data['cases']) == set(bench.NATIVE)
    for _, name, deck in bench.tasks():
        row = data['cases'][name]
        assert row['input'] == deck
        assert len(row['activity']) == 6 and len(row['derivative']) == 12
    delta = bench.orca('teoh', native=True, step=.001)
    assert delta['energy'] < 2.e-8
    assert delta['frequency'] < .001
    assert delta['derivative'] < .0002
    assert delta['activity'] < .002


def test_polarizable_radical():
    row = bench.check('cam-pcm', step=.00003125, h=.001)
    assert row['asymmetry'] < 1.e-7
    assert row['derivative'] < .0003*row['scale']
    assert row['translation'] < 1.e-5
    assert row['residual'] < 5.1e-13
