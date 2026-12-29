"""Two-shell and extended active-space integrals on a common set of NiF2 orbitals."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import ailft, ailft_shells as shells

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError
except RuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


def test_nif2_gpu():
    mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
                basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
    mf = scf.ROHF(mol).newton().run(conv_tol=1e-12)
    one = ailft.ailft(mf, 8, conv_tol=1e-11)
    mo, columns, ne = shells.add_shell(mf, one, '3p')
    cpu, gpu = (shells.two_shell(mf, mo, columns, ne, soc='exact', backend=dev)
                for dev in ('cpu', 'gpu'))
    for name in ('h1', 'h2', 'somf'):
        np.testing.assert_allclose(getattr(cpu, name), getattr(gpu, name), atol=1e-9, rtol=0)
    np.testing.assert_allclose(cpu.casci.v, gpu.casci.v, atol=1e-9, rtol=0)
    for key in cpu.casci.slater:
        assert abs(cpu.casci.slater[key] - gpu.casci.slater[key]) < 1e-9

    mo, columns, _ = shells.add_shell(mf, one, '3s')
    internal, = columns['3s']
    last = columns['3d'][0] - 1
    mo[:, [last, internal]] = mo[:, [internal, last]]
    cpu, gpu = (shells.esailft(mf, one, mo, 6, internal=1, backend=dev)
                for dev in ('cpu', 'gpu'))
    np.testing.assert_allclose(cpu.field.v, gpu.field.v, atol=1e-9, rtol=0)
    for spin in cpu.hamiltonians:
        np.testing.assert_allclose(np.linalg.eigvalsh(cpu.hamiltonians[spin]),
                                   np.linalg.eigvalsh(gpu.hamiltonians[spin]), atol=1e-9, rtol=0)
