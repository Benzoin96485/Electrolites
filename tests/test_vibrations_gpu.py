"""Exercise the public solvent Raman drivers on A100 and compare all components."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.vibrations import DATA, cartesian, inputs, scf_driver
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['h2o-rhf-cpcm', 'nh2-uhf-cpcm', 'h2o-pbe0-cpcm', 'nh2-pbe0-cpcm'])
def test_pcm_raman(name):
    electrolites.enable('vibrations')
    row = json.loads(DATA.read_text())['cases'][name]
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol, gpu=True, order=11, level=1)
    assert mf.converged
    density = mf.make_rdm1().copy()
    q = mf.with_solvent._intermediates['q'].copy()
    gpu = vib.raman(mf, cp.asarray(h), mass=mass, laser_nm=1064.)
    assert gpu['backend'] == 'gpu' and len(gpu['cycles']) == 25
    assert gpu['residual'] <= 2e-11
    assert not mf.with_solvent.equilibrium_solvation
    cp.testing.assert_array_equal(mf.make_rdm1(), density)
    cp.testing.assert_array_equal(mf.with_solvent._intermediates['q'], q)
    cpu = vib.raman(scf_driver(row, mol, order=11, level=1), h, mass=mass, laser_nm=1064.)
    for key in ('derivative', 'tensor'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=2e-5, rtol=0, err_msg=key)
    np.testing.assert_allclose(gpu['activity'], cpu['activity'], atol=5e-4, rtol=0)
    np.testing.assert_allclose(gpu['depolarization'], cpu['depolarization'], atol=1e-5, rtol=0)
    assert np.all(gpu['stokes'] > 0)


def test_legacy_solvent_and_orca():
    from electrolites import raman_uks

    row = json.loads(DATA.read_text())['cases']['h2o-rhf-water']
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol, gpu=True)
    freq, activity, depol = raman_uks.eval_raman_intensity(mf, cp.asarray(h))
    expected = vib.raman_modes(mol, h, cartesian(row))
    np.testing.assert_allclose(freq, expected['frequency'], atol=1e-8)
    np.testing.assert_allclose(activity, expected['activity'], atol=.02, rtol=0)
    np.testing.assert_allclose(depol, expected['depolarization'], atol=5e-5, rtol=0)
    assert len(raman_uks.polarizability_derivative.cycles) == 25


def test_legacy_solvent_derivative():
    from electrolites import raman_uks

    row = json.loads(DATA.read_text())['cases']['nh2-uhf-cpcm']
    mol, _, _ = inputs(row)
    mf = scf_driver(row, mol, gpu=True, order=11)
    d = raman_uks.polarizability_derivative(mf, dE=.003, conv_tol_grad=1e-6)
    assert len(raman_uks.polarizability_derivative.cycles) == 13
    cpu = scf_driver(row, mol, order=11)
    ref = vib.raman_derivative(cpu, step=.003, extrapolate=False)
    np.testing.assert_allclose(d, ref, atol=2e-5, rtol=0)
