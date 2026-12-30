"""Exercise the HFLD reference benchmark before any CUDA device is visible."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('block_cupy', [False, True], ids=['no_device', 'no_cupy'])
def test_host_pair_domain_probe(block_cupy):
    # Use a fresh interpreter so an existing CUDA context cannot mask a
    # dependency on the device DOI or dipole kernel in the reference solve.
    script = """
import sys
if sys.argv[1] == 'True':
    sys.modules['cupy'] = None
    sys.modules['gpu4pyscf'] = None
from benchmarks.hfld_pair_domains import run
row = run('he2_limit')
assert row['passed'], row
assert abs(row['iter1'] - row['orca_iter1']) < 1e-8, row
from benchmarks.hfld_led import run as components
for name in ('he2_limit_pm', 'heh'):
    row = components(name, localizer='boys_scdm' if name == 'heh' else None)
    assert row['components_passed'], row
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable, '-c', script, str(block_cupy)], check=True,
                   cwd=Path(__file__).resolve().parents[1], env=env)
