"""A GPU4PySCF calculation exported on CUDA and analyzed on the host."""
import pytest

from electrolites import nbo
from test_nbo import _gpu
from test_nbo_archive import close, state


@pytest.mark.skipif(not _gpu(), reason='no CUDA device')
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('cart', [False, True])
def test_cuda_archive(tmp_path, spin, cart):
    mf = state(spin=spin, charge=spin, cart=cart, gpu=True)
    file = tmp_path/'cuda.47'
    nbo.write_47(file, mf)
    ref = nbo.nbo(mf)
    for mol in (None, mf.mol):
        out = nbo.read_47(file, mol)
        close(out.npa().charges, ref.npa.charges, 2.e-9)
        close(out.npa().spin, ref.npa.spin, 2.e-9)
        close(out.npa().wiberg, ref.npa.wiberg, 2.e-9)
        for actual, expected in zip(out.nbo().orbitals, ref.orbitals, strict=True):
            close(actual.energy, expected.energy, 2.e-7)
