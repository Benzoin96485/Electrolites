"""Time the GPU DF-CCSD gradient (``electrolites.dfccsd``): SCF, CCSD,
Λ and the gradient on a DF-RHF reference (exact-integral RHF with --exact),
with the stage breakdown of ``dfccsd.STATS``.

    python benchmarks/dfccsd_grad_bench.py --xyz benchmarks/molecules/x.xyz \\
        --basis def2-svp [--frozen -1] [--exact] [--t] [--tgrad] [--host]

--t also times the DF-CCSD(T) energy; --tgrad the DF-CCSD(T) gradient
after the CCSD one (the (T) Lagrangian, the CCSD(T) Λ restarted from the
CCSD λ, the densities and assembly: ``dfccsd_t``); --host times PySCF's CPU
``pyscf.cc.dfccsd`` energy and Λ from the same orbitals (same RI basis),
which have no analytic gradient to compare with.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import parser, build_mol                        # noqa: E402

ap = parser(__doc__.splitlines()[0])
ap.add_argument('--frozen', type=int, default=-1,
                help='frozen occupied orbitals; -1 = the chemical core')
ap.add_argument('--exact', action='store_true',
                help='exact-integral RHF instead of DF-RHF')
ap.add_argument('--t', action='store_true', help='time DF-CCSD(T) too')
ap.add_argument('--tgrad', action='store_true',
                help='time the DF-CCSD(T) gradient too')
ap.add_argument('--host', action='store_true',
                help="time PySCF's CPU DF-CCSD energy and Λ")
a = ap.parse_args()

import numpy as np                                             # noqa: E402
import cupy as cp                                              # noqa: E402
import electrolites                                            # noqa: E402
electrolites.patch_all()
electrolites.enable('ccsd_t')
from electrolites import dfccsd                                # noqa: E402
from gpu4pyscf import scf                                      # noqa: E402


def sync_time(fn):
    cp.cuda.Stream.null.synchronize()
    t = time.perf_counter()
    out = fn()
    cp.cuda.Stream.null.synchronize()
    return out, time.perf_counter() - t


mol = build_mol(a)
frozen = a.frozen
if frozen < 0:
    from pyscf.data import elements
    frozen = elements.chemcore(mol)
mf = scf.RHF(mol)
if not a.exact:
    mf = mf.density_fit()
mf.conv_tol = a.conv_tol
mf.conv_tol_grad = 1e-7
_, t_scf = sync_time(mf.kernel)
_, t_scfg = sync_time(lambda: mf.nuc_grad_method().kernel())
mc = dfccsd.DFCCSD(mf, frozen=frozen or None)
mc.conv_tol, mc.conv_tol_normt = 1e-9, 1e-7
_, t_cc = sync_time(mc.kernel)
t_t = e_t = None
if a.t:
    e_t, t_t = sync_time(mc.ccsd_t)
_, t_l = sync_time(mc.solve_lambda)
cp.get_default_memory_pool().free_all_blocks()
g, t_g = sync_time(lambda: mc.Gradients().kernel())
pool_gb = cp.get_default_memory_pool().total_bytes() / 1e9
stages = dict(dfccsd.STATS)
t_tg = stages_t = None
if a.tgrad:
    from electrolites import dfccsd_t
    cp.get_default_memory_pool().free_all_blocks()
    gt, t_tg = sync_time(lambda: mc.Gradients(ccsd_t=True).kernel())
    stages_t = dict(dfccsd.STATS, nb=dfccsd_t.STATS.get('nb'))
    if e_t is not None:
        print(f'E(T) Lagrangian - ccsd_t {mc.e_t - e_t:.2e}')
t_host = None
if a.host:
    from pyscf.cc import dfccsd as hdfccsd
    from pyscf import df
    ref = hdfccsd.RCCSD(mf.to_cpu(), frozen=frozen or None)
    ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    ref.conv_tol, ref.conv_tol_normt, ref.verbose = 1e-9, 1e-7, 0
    t = time.perf_counter()
    ref.kernel()
    ref.solve_lambda()
    t_host = time.perf_counter() - t
    print(f'host E_corr diff {mc.e_corr - ref.e_corr:.2e}')
no = int(mc.nocc)
rec = dict(xyz=a.xyz, basis=a.basis, natm=mol.natm, nao=mol.nao,
           nocc=mol.nelectron // 2, frozen=frozen, nact_occ=no,
           nvir=int(mc.nmo) - no, naux=mc.auxmol.nao, exact_scf=a.exact,
           scf_s=t_scf, scf_grad_s=t_scfg, ccsd_s=t_cc, ccsd_t_s=t_t,
           lambda_s=t_l, grad_s=t_g, stages=stages,
           tgrad_s=t_tg, stages_t=stages_t,
           host_ccsd_lambda_s=t_host, pool_gb_after_grad=pool_gb,
           e_tot=float(mc.e_tot), e_t=None if e_t is None else float(e_t),
           grad_norm=float(np.linalg.norm(g)),
           gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
print(f"[{os.path.basename(a.xyz)}/{a.basis}] nao={mol.nao} "
      f"naux={rec['naux']} o={no} v={rec['nvir']} SCF {t_scf:.1f} s  "
      f"CCSD {t_cc:.1f} s  " + (f"(T) {t_t:.1f} s  " if t_t else '')
      + f"Λ {t_l:.1f} s  gradient {t_g:.1f} s  "
      + (f"(T) gradient {t_tg:.1f} s  " if t_tg else '')
      + (f"host CCSD+Λ {t_host:.1f} s  " if t_host else '')
      + '  '.join(f'{k} {v:.1f}' for k, v in stages.items())
      + ('  | (T): ' + '  '.join(f'{k} {v:.1f}' for k, v in stages_t.items())
         if stages_t else ''))
print('RESULT ' + json.dumps(rec))
