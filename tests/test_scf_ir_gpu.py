"""Electric-only SCF vibrational response on the device."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import scf_ir as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['water-j', 'nh2-jk', 'pbe0-j', 'pbe-jk', 'cpcm-j',
                                  'cosmo', 'ief', 'ss', 'tpssh', 'point-cam'])
def test_native_and_adjoint(name):
    cpu = bench.solve(name)
    gpu = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    coeff = gpu.mo_coeff.copy()
    ref = vib.ir(cpu, atom_pairs=True)
    result = vib.ir(gpu, atom_pairs=True)
    assert result['backend'] == 'gpu'
    ext = vib.ir(gpu, hessian=cp.asarray(ref['hessian']), atom_pairs=True)
    for r in (result, ext):
        assert r['translation_error'] < 2.e-6
        for key in ('apt', 'apt_charge', 'dipole'):
            assert_allclose(r[key], ref[key], atol=2.e-6, rtol=1.e-6)
        assert_allclose(r['frequency'], ref['frequency'], atol=.02, rtol=1.e-6)
        assert_allclose(r['ir_intensity'], ref['ir_intensity'], atol=.005, rtol=1.e-5)
    assert_allclose(ext['ir_intensity_pair'], ref['ir_intensity_pair'], atol=.003, rtol=1.e-5)
    cp.testing.assert_array_equal(coeff, gpu.mo_coeff)


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_legacy_direct_hf(name):
    from electrolites import ir_uks

    mf = bench.solve(name, gpu=True)
    # The legacy driver takes the tolerance from the SCF reference.
    mf.conv_tol_cpscf = 1.e-10
    r = vib.ir(mf)
    w, intensity = ir_uks.eval_ir_freq_intensity(mf, mf.Hessian())
    assert_allclose(r['all_frequencies'], w, atol=.01, rtol=1.e-6)
    assert_allclose(r['ir_intensity'], intensity[np.asarray(r['mode_index'])],
                    atol=.001, rtol=1.e-5)
