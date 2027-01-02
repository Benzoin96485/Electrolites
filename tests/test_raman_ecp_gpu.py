"""Scalar ECP field gradients and force constants on the GPU."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import scf_ir_ecp as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name', ['rhf', 'uhf-pcm', 'pbe0', 'pbe', 'tpssh-pcm'])
def test_device(name):
    cpu = bench.solve(name)
    mf = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    mol, dm = mf.mol, mf.make_rdm1().copy()
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        charges = solvent._intermediates['q_sym'].copy()
    inst = dict(step=.001, extrapolate=False)
    ref = vib.raman(cpu, **inst)
    gpu = vib.raman(mf, **inst)
    assert gpu['backend'] == 'gpu'
    assert len(gpu['cycles']) == 13
    assert_allclose(gpu['frequency'], ref['frequency'], atol=.03, rtol=1.e-6)
    assert_allclose(gpu['derivative'], ref['derivative'], atol=2.e-4, rtol=2.e-5)
    assert_allclose(gpu['activity'], ref['activity'], atol=.01, rtol=2.e-4)
    cp.testing.assert_array_equal(mf.make_rdm1(), dm)
    if solvent is not None:
        cp.testing.assert_array_equal(solvent._intermediates['q_sym'], charges)
    assert mf.mol is mol and len(mol._ecpbas)


def test_legacy_vacuum():
    from electrolites import raman_uks

    mf = bench.solve('rhf', gpu=True)
    da = raman_uks.polarizability_derivative(mf, dE=.001)
    ref = vib.raman_derivative(mf, step=.001, extrapolate=False)
    assert np.isfinite(da).all()
    assert_allclose(da, ref, atol=1.e-4, rtol=1.e-6)
