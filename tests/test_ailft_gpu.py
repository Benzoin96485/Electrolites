"""CPU/device comparison of the integral and PT2 paths used in AILFT."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import ailft

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError
except RuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


def test_vf3_gpu():
    # Nondegenerate roots avoid mixing an arbitrary choice of CI eigenvectors
    # into the comparison of state-specific strongly contracted corrections.
    mol = gto.M(atom='V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
                basis='def2-svp', spin=2, verbose=0)
    mf = scf.ROHF(mol).newton().run(conv_tol=1e-11)
    cpu, gpu = (ailft.ailft(mf, 2, soc='exact', pt2='sc-nevpt2', backend=dev)
                for dev in ('cpu', 'gpu'))
    for x, y in ((cpu.e_average, gpu.e_average), (cpu.somf, gpu.somf),
                 (cpu.zeta, gpu.zeta), (cpu.casscf.v, gpu.casscf.v),
                 (cpu.nevpt2.v, gpu.nevpt2.v)):
        np.testing.assert_allclose(x, y, atol=1e-8, rtol=0)
    for spin in cpu.shifts:
        np.testing.assert_allclose(cpu.shifts[spin], gpu.shifts[spin], atol=1e-8, rtol=0)
        np.testing.assert_allclose(cpu.nevpt2.energies[spin], gpu.nevpt2.energies[spin],
                                   atol=1e-8, rtol=0)
