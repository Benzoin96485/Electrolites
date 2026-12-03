"""What the grid response costs in a whole analytic Hessian, and where.

``hessobj.grid_response`` switches GPU4PySCF's RKS/UKS Hessian from
``_get_exc_deriv2`` / ``_get_vxc_deriv1`` (which ``fastxchess`` replaces) to
``_get_exc_deriv2_grid_response`` / ``_get_vxc_deriv1_grid_response``
(GPU4PySCF's own, with ``fastgridresp``'s fused weight second derivative).
This times one Hessian with each setting, round robin, on the same SCF, and
the XC terms inside it through thin timers on the module-level names the
drivers look up at call time.

    python benchmarks/hess_gridresp_cost.py --xyz benchmarks/molecules/penicillinV.xyz \
        --basis def2-svp --xc b3lyp --patch all --df
"""
import time
from collections import defaultdict

import cupy as cp
import numpy as np

from _common import apply_patch, build_mol, parser

ap = parser(__doc__.splitlines()[0])
ap.add_argument('--df', action='store_true', help='density fitting')
ap.add_argument('--rounds', type=int, default=2)
a = ap.parse_args()
apply_patch(a.patch)

from gpu4pyscf import dft                                    # noqa: E402
from gpu4pyscf.hessian import rks as hrks, uks as hroks      # noqa: E402

TIMES = defaultdict(float)
NAMES = ('_get_exc_deriv2', '_get_vxc_deriv1', '_get_exc_deriv2_grid_response',
         '_get_vxc_deriv1_grid_response', '_get_vxc_deriv2')


def wrap(mod, name, tag):
    f = getattr(mod, name, None)
    if f is None:
        return

    def timed(*args, **kw):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        out = f(*args, **kw)
        cp.cuda.Device().synchronize()
        TIMES[f'{tag}.{name}'] += time.perf_counter() - t
        return out
    setattr(mod, name, timed)


for mod, tag in ((hrks, 'rks'), (hroks, 'uks')):
    for n in NAMES:
        wrap(mod, n, tag)

mol = build_mol(a)
mf = (dft.RKS if mol.spin == 0 else dft.UKS)(mol, xc=a.xc)
if a.df:
    mf = mf.density_fit()
mf.grids.level = a.grids
mf.conv_tol = a.conv_tol
t = time.perf_counter()
e = mf.kernel()
print(f'# natm {mol.natm} nao {mol.nao} ngrids {mf.grids.coords.shape[0]} '
      f'E {e:.10f} SCF {time.perf_counter() - t:.1f} s', flush=True)
res = defaultdict(list)
hs = {}
for r in range(a.rounds + 1):                 # round 0 is a warm-up
    for resp in (False, True):
        TIMES.clear()
        h = mf.Hessian()
        h.grid_response = resp
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        out = h.kernel()
        cp.cuda.Device().synchronize()
        dt = time.perf_counter() - t
        hs[resp] = cp.asnumpy(out) if hasattr(out, 'get') else np.asarray(out)
        terms = ', '.join(f'{k} {v:.2f}' for k, v in sorted(TIMES.items()))
        print(f'round {r} grid_response={resp}: Hessian {dt:.2f} s; {terms}',
              flush=True)
        if r:
            res[resp].append(dt)
n = hs[True].shape[0]
viol = {k: float(np.abs(v.sum(axis=1)).max()) for k, v in hs.items()}
print(f'Hessian min over rounds: {min(res[False]):.2f} s without, '
      f'{min(res[True]):.2f} s with grid response '
      f'(x{min(res[True]) / min(res[False]):.2f}); translational sum rule '
      f'{viol[False]:.1e} -> {viol[True]:.1e}', flush=True)
