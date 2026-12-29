"""CPU/A100 consistency of ECP Hirshfeld densities and their outer limits."""
import numpy as np
import pytest

from benchmarks.hirshfeld_heavy import converge, molecule
from electrolites import stockholder
from electrolites._hirshfeld import ELEMENTS, radial_weights


cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('name', ['srf', 'baf', 'hgcl2', 'auh-ae'])
def test_heavy_populations_and_moments(name):
    mol = molecule(name)
    mf = converge(mol)
    dm = mf.make_rdm1()
    host = stockholder.hirshfeld(mf, dm=dm, level=3, tail_bounds=True)
    dev = stockholder.hirshfeld(mf, dm=cp.asarray(dm), level=3,
                                tail_bounds=True, block_size=14413)
    assert dev['backend'] == 'gpu' and host['backend'] == 'cpu'
    for key in ('charges', 'spin', 'population', 'charge_bounds', 'spin_bounds',
                'dipole', 'quadrupole', 'octupole', 'radial3'):
        np.testing.assert_allclose(dev[key], host[key], atol=1e-10, rtol=1e-11, err_msg=key)


def test_every_element_and_both_limits():
    z = sorted(ELEMENTS)
    rng = np.random.default_rng(67)
    r = rng.uniform(.001, 21., (len(z), 511))
    r[:, -1] += 1000
    calc = radial_weights(z, cp, tail_bounds=True)(cp.asarray(r))
    ref = radial_weights(z, np, tail_bounds=True)(r)
    for x, y in zip(calc, ref):
        np.testing.assert_allclose(x.get(), y, atol=1e-13, rtol=1e-12)
