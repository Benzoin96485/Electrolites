"""Where the grid-response XC Hessian terms spend their time: cProfile of
GPU4PySCF's ``_get_exc_deriv2_grid_response`` and
``_get_vxc_deriv1_grid_response`` (RKS or UKS) with every launch
synchronous (``CUDA_LAUNCH_BLOCKING=1`` is set here), so GPU time lands on
the Python call that issued it.

    python benchmarks/prof_gridresp_terms.py --xyz benchmarks/molecules/taxol.xyz \
        --basis def2-svp --xc b3lyp --patch all --df
"""
import os
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
import cProfile
import pstats
import time

import cupy as cp

from _common import apply_patch, build_mol, parser

ap = parser(__doc__.splitlines()[0])
ap.add_argument('--df', action='store_true', help='density fitting')
ap.add_argument('--top', type=int, default=30)
ap.add_argument('--only', choices=('exc', 'vxc'), default=None)
a = ap.parse_args()
apply_patch(a.patch)

from gpu4pyscf import dft                                    # noqa: E402
from gpu4pyscf.hessian import rks as hrks, uks as huks       # noqa: E402

mol = build_mol(a)
mf = (dft.RKS if mol.spin == 0 else dft.UKS)(mol, xc=a.xc)
if a.df:
    mf = mf.density_fit()
mf.grids.level = a.grids
mf.conv_tol = a.conv_tol
mf.kernel()
hobj = mf.Hessian()
hobj.grid_response = True
mod = hrks if mol.spin == 0 else huks
print(f'# natm {mol.natm} nao {mol.nao} ngrids {mf.grids.weights.size}', flush=True)
for name in ('_get_exc_deriv2_grid_response', '_get_vxc_deriv1_grid_response'):
    if a.only and not name.startswith('_get_' + a.only):
        continue
    f = getattr(mod, name)
    pr = cProfile.Profile()
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    pr.enable()
    f(hobj, mf.mo_coeff, mf.mo_occ, 8000)
    cp.cuda.Device().synchronize()
    pr.disable()
    print(f'== {name}: {time.perf_counter() - t:.2f} s', flush=True)
    pstats.Stats(pr).sort_stats('tottime').print_stats(a.top)
