"""CCSD magnetic properties: CuPy against NumPy."""
import numpy as np
import pytest

cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')

from electrolites import cc_magnetic                               # noqa: E402
from tests.test_nmr_response import NH2, WATER, _run               # noqa: E402


@pytest.mark.parametrize('atom,spin,frozen', [(WATER, 0, 1), (NH2, 1, 0), (NH2, 3, 1)])
def test_gpu_matches_cpu(atom, spin, frozen):
    mf = _run(atom, None, spin, basis='6-31g')
    out = []
    for device in ('cpu', 'gpu'):
        st = cc_magnetic.solve(mf, frozen=frozen, device=device)
        r = [st.dm, cc_magnetic.shielding(st)['total']]
        if spin:
            r += [cc_magnetic.g_tensor(st).shift_ppm]
            r += [a['A_total'] for a in cc_magnetic.hyperfine(st)]
        else:
            r += [cc_magnetic.spin_spin(st)['J_fc']]
        if spin > 1:
            r += [cc_magnetic.zfs_spin_spin(st).tensor_cm]
        out.append(r)
    for x, y in zip(*out):
        assert abs(np.asarray(x)-np.asarray(y)).max() < 1e-6


def test_derivative_of_large_arrays():
    """Imaginary parts of arrays above 2 GiB in any memory layout."""
    n = 109
    x = cp.empty((n,)*4, complex)
    for i in range(n):
        x[i] = 1+1j*cc_magnetic._STEP*(i+cp.arange(n))
    for y in (x, x.transpose(3, 0, 1, 2)):
        d = cc_magnetic._derivative(cp, y)
        for i in (0, n//2, n-1):
            assert float(abs(d[i]-cp.ascontiguousarray(y[i]).imag/cc_magnetic._STEP).max()) == 0
        assert abs(float(d.sum())/n**4-(n-1)) < 1e-9
