"""Check unrestricted, hybrid, complex-frequency and finite-field device paths."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.multipole import DATA, reference
from electrolites import multipole as mp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name,freq', [('nh2-uhf-stat', 0.), ('h2o-rhf-real', .08),
                                       ('h2op-pbe0-imag', .08j), ('h2co-pbe-real', .08),
                                       ('nh2-cam-b3lyp-low', .04), ('h2o-tpss-stat', 0.)])
def test_multipole_response(name, freq):
    electrolites.enable('multipole')
    row = json.loads(DATA.read_text())['cases'][name]
    mf = reference(row, level=1)
    origin = [.4, -.17, .66]
    a = mp.polarizability(mf, freq, origin=origin)
    b = mp.polarizability(mf.to_gpu(), freq, origin=origin)
    assert b['backend'] == 'gpu' and b['residual'] < 1e-8
    assert b['reciprocity_error'] < 1e-8
    for key in a:
        if isinstance(a[key], np.ndarray):
            np.testing.assert_allclose(b[key], a[key], atol=3e-7, rtol=0, err_msg=key)


@pytest.mark.parametrize('name', ['h2o-rhf-both', 'nh2-uhf-q', 'h2op-pbe0-both'])
def test_finite_driver(name):
    row = json.loads(DATA.read_text())['cases'][name]
    cpu = reference(row, level=1)
    gpu = reference(row, gpu=True, level=1)
    assert gpu.converged and isinstance(gpu.get_hcore(), cp.ndarray)
    assert abs(float(gpu.e_tot)-cpu.e_tot) < 1e-7
    a = mp.moments(cpu)
    for mf in (gpu, cpu.to_gpu(), gpu.to_cpu()):
        assert mf.converged
        assert abs(float(mf.energy_nuc())-cpu.energy_nuc()) < 1e-11
        b = mp.moments(mf)
        for key in ('dipole', 'quadrupole', 'traceless_quadrupole'):
            np.testing.assert_allclose(a[key], b[key], atol=2e-6, rtol=0)


@pytest.mark.parametrize('name', ['h2o-rhf', 'h2o-cam-b3lyp', 'nh2-cam-b3lyp',
                                  'h2o-tpss', 'nh2-tpss', 'h2o-tpssh', 'nh2-tpssh'])
def test_beta(name):
    from electrolites import polar_gpu

    cases = json.loads(DATA.with_name('hyperpolar_orca7.json').read_text())['cases']
    mf = reference(cases[name], level=1)
    cpu = mp.hyperpolarizability(mf, origin=(.37, -.11, .15))
    gpu = polar_gpu.hyperpolarizability(mf.to_gpu())
    np.testing.assert_allclose(gpu, cpu, atol=2e-6, rtol=0)
    np.testing.assert_allclose(gpu, gpu.transpose(2, 0, 1), atol=1e-9, rtol=0)


@pytest.mark.parametrize('name,z', [('h2o-rhf-real', .08), ('nh2-uhf-stat', 0.),
                                    ('h2op-pbe0-imag', .08j), ('h2co-pbe-real', 1.e-12),
                                    ('nh2-cam-b3lyp-low', .04), ('h2o-tpss-stat', .12j)])
def test_velocity_response(name, z):
    electrolites.enable('multipole')
    mf = reference(json.loads(DATA.read_text())['cases'][name], level=1)
    a = mp.velocity_polarizability(mf, z)
    gpu = mf.to_gpu()
    b = mp.polarizability(gpu, z, velocity=True)
    assert b['backend'] == 'gpu' and b['velocity_residual'] < 1.e-8
    for key in ('velocity', 'velocity_static', 'modified_velocity', 'length_velocity'):
        np.testing.assert_allclose(b[key], a[key], atol=5.e-7, rtol=2.e-8, err_msg=key)


def test_single_electron_velocity():
    from pyscf import gto, scf
    from gpu4pyscf import scf as gscf

    mol = gto.M(atom='H 0 0 0', basis='aug-cc-pvtz', spin=1, verbose=0)
    cpu = scf.UHF(mol).run()
    gpu = gscf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    for z in (0., .15j):
        expected = mp.velocity_polarizability(cpu, z)
        actual = mp.velocity_polarizability(gpu, z)
        assert actual['backend'] == 'gpu'
        for key in ('velocity', 'velocity_static', 'modified_velocity', 'length_velocity'):
            np.testing.assert_allclose(actual[key], expected[key], atol=2.e-7, rtol=0)
