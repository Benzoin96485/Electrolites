"""GPU integration of nominal moments, tail bounds and valence HF weights."""
import numpy as np
import pytest

from benchmarks import multipole_ecp
from electrolites import atomic_response
from test_atomic_response_ecp import check_molecular
from test_magnetic_ecp import _run, molecule

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name,freq', [('rbh', .08), ('hi', 0.), ('teh2p', .08j),
                                       ('tpss', .04), ('utpss', .13j)])
def test_atomic_ecp_gpu(name, freq):
    opts = dict(freq=freq)
    if name.endswith('tpss'):
        mf = _run(molecule(spin=int(name.startswith('u'))), 'tpss')
        opts.update(tau='dobson', level=1)
    else:
        mf = multipole_ecp.reference(name, '')
        opts.update(level=5)
    gpu = mf.to_gpu()
    for model in ('orca7', 'valence_hf'):
        opts.update(proatoms=model, tail_bounds=model == 'orca7')
        a = atomic_response.analyze(mf, **opts)
        b = atomic_response.analyze(gpu, **opts)
        assert b['backend'] == 'gpu'
        for key in a:
            if isinstance(a[key], np.ndarray):
                np.testing.assert_allclose(a[key], b[key], rtol=1.e-8, atol=4.e-8, err_msg=key)
        if model == 'orca7':
            check_molecular(gpu, b)
        print(name, model, 'max gpu error',
              max(abs(a[k]-b[k]).max() for k in a if isinstance(a[k], np.ndarray)))
