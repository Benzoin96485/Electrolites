"""CUDA AO blocks and thermal valence-grid contractions."""
from importlib.util import find_spec

import pytest

from benchmarks import gfn_fod_grid_orca as ref
from test_gfn import gfn
from test_gfn_fod_grid import verify_cube, verify_frame, verify_thermal
from test_gfn_fod_grid_orca import verify


@pytest.fixture
def grid_device(gfn):
    import torch
    if not torch.cuda.is_available() or not all(find_spec(m) for m in ('cupy', 'gpu4pyscf')):
        pytest.skip('requires CuPy, GPU4PySCF and CUDA PyTorch')
    return 'cuda'


@pytest.mark.parametrize('key', ref.CENTERS)
def test_native_grid_cuda(gfn, grid_device, key):
    verify(key, grid_device)


def test_frame_cuda(gfn, grid_device):
    verify_frame(gfn, grid_device)


def test_cube_cuda(gfn, tmp_path, grid_device):
    verify_cube(gfn, tmp_path, grid_device)


def test_thermal_cuda(gfn, grid_device):
    verify_thermal(gfn, grid_device)
