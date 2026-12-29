"""Device nuclear modes, including PCM response and spectra."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.efg_hfc_grad import DIRECTION
from electrolites import efg_hfc as eh, mossbauer as mb
from test_efg_hfc_grad import _scf
from test_efg_hfc_pcm import _solvated
from test_hyperfine_modes import compare
from test_mossbauer_grad import _molecule, _small

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('case', ['rhf', 'uhf', 'rks', 'uks', 'pcm'])
def test_compare(case):
    if case == 'pcm':
        mf = _solvated()
    else:
        mf = _scf(int(case.startswith('u')), 'pbe0' if case.endswith('ks') else None)
    u = np.stack([DIRECTION, .3*DIRECTION, np.roll(DIRECTION, 1, axis=1)])
    sites = [2, 0]
    full = eh.gradients(mf, sites)
    # The CPU-only TightDIIS class on the test reference has no GPU conversion.
    del mf.DIIS
    device = mf.to_gpu()
    modes = eh.gradients(device, sites, directions=cp.asarray(u))
    assert all(r['backend'] == 'gpu' for r in modes)
    compare(full, modes, u, 1.e-5)


def test_empty_virtuals():
    m = gto.M(atom='He 0 0 0; He 0 0 1.3', basis='sto-3g', verbose=0)
    mf = scf.RHF(m).run()
    u = DIRECTION[:2]
    compare(eh.efg_grad(mf), eh.efg_grad(mf.to_gpu(), directions=u), u)


def test_profile_on_device_modes():
    mf = _small(_molecule())
    u = DIRECTION[:2]
    spin = [.1, -.2, .7]
    a = mb.gradients(mf, spin=spin)
    del mf.DIIS
    b = mb.gradients(mf.to_gpu(), spin=spin, directions=u)
    compare(a, b, u, 2.e-5)
    grid = np.linspace(-5., 5., 101)
    x, y = [mb.spectrum_gradient(items[0], grid, shift_mm_s=0.) for items in (a, b)]
    assert y['derivative'].shape == (1, 101)
    np.testing.assert_allclose(y['derivative'][0], np.einsum('axv,ax->v', x['derivative'], u),
                               atol=2.e-6, rtol=1.e-7)
