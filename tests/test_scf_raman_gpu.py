"""Two static electric response orders on A100 and host spatial contractions."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.scf_raman import SOLVE, device
from electrolites import scf_raman as ram

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('group,name', [
    ('direct', 'water'), ('direct', 'nh2-pcm'), ('ecp', 'pbe0'), ('ecp', 'cam-pcm'),
    ('rij', 'cam'), ('rijk', 'tpssh'), ('pcm', 'IEF-PCM-ri-j'), ('pcm', 'tpssh')])
def test_device(group, name):
    cpu = SOLVE[group](name)
    mf = device(group, name, cpu)
    mol, dm = mf.mol, mf.make_rdm1().copy()
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        charges = solvent._intermediates['q_sym'].copy()
    ref = ram.raman_response(cpu)
    gpu = ram.raman_response(mf)
    assert gpu['backend'] == 'gpu' and gpu['stencil_evaluations'] == 0
    for key in ('polarizability', 'derivative', 'hyperpolarizability'):
        assert np.isfinite(gpu[key]).all()
        assert_allclose(gpu[key], ref[key], atol=2.e-5, rtol=2.e-5)
    cp.testing.assert_array_equal(mf.make_rdm1(), dm)
    if solvent is not None:
        cp.testing.assert_array_equal(solvent._intermediates['q_sym'], charges)
    assert mf.mol is mol
