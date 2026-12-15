"""Time the GPU DF-UCCSD and UCCSD(T) energies (``electrolites.dfuccsd``,
``electrolites.uccsd_t_gpu``) on a DF-UHF or DF-ROHF reference (exact
integrals with --exact), with the stage breakdown of ``dfuccsd.STATS``;
with --grad also the UHF DF-UCCSD Λ and analytic gradient
(``electrolites.dfuccsd_grad``, stages in ``dfuccsd_grad.STATS``), with
--grad-t the DF-UCCSD(T) gradient (``electrolites.dfuccsd_t_grad``; its
Λ starts from the CCSD λ when --grad ran first).

    python benchmarks/dfuccsd_bench.py --xyz benchmarks/molecules/x.xyz \\
        --basis def2-svp --charge 1 --spin 1 [--rohf] [--frozen -1] \\
        [--exact] [--t] [--grad [--lambda-direct]] [--grad-t] [--host] \\
        [--host-t] [--host-lambda]

--host times PySCF's CPU ``pyscf.cc.dfuccsd`` energy from the same
orbitals and RI basis; --host-t also PySCF's CPU UCCSD(T) on the GPU
amplitudes. The SCF runs on the host (PySCF, to max |g| < 1e-8) and is
copied to the device, so that open-shell transition-metal references
converge reliably; its time is not part of the CC timings.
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
ap.add_argument('--rohf', action='store_true', help='ROHF reference')
ap.add_argument('--exact', action='store_true',
                help='exact-integral SCF instead of DF')
ap.add_argument('--t', action='store_true', help='time the (T) too')
ap.add_argument('--max-cycle', type=int, default=100)
ap.add_argument('--diis-space', type=int, default=8)
ap.add_argument('--normt', type=float, default=1e-7,
                help='conv_tol_normt (conv_tol is 1e-9)')
ap.add_argument('--host', action='store_true',
                help="time PySCF's CPU DF-UCCSD energy")
ap.add_argument('--host-t', action='store_true',
                help="time PySCF's CPU UCCSD(T) on the GPU amplitudes")
ap.add_argument('--grad', action='store_true',
                help='time the Λ equations and the analytic gradient (UHF)')
ap.add_argument('--lambda-direct', action='store_true',
                help="Λ without the stored W_vvvo (the large-system path)")
ap.add_argument('--host-lambda', action='store_true',
                help="time PySCF's CPU DF-UCCSD Λ on the GPU amplitudes")
ap.add_argument('--grad-t', action='store_true',
                help='time the DF-UCCSD(T) analytic gradient (UHF)')
a = ap.parse_args()

import cupy as cp                                              # noqa: E402
from pyscf import scf as hscf, lib                            # noqa: E402
from electrolites import dfuccsd, uccsd_t_gpu, dfuccsd_grad    # noqa: E402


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


def host_scf(cls, dm0=None):
    m = cls(mol)
    if not a.exact:
        m = m.density_fit(auxbasis='def2-universal-jkfit')
    m.conv_tol, m.conv_tol_grad, m.max_cycle = 1e-10, 1e-8, 300
    m.kernel(dm0=dm0)
    if not m.converged:
        m = m.newton()
        m.kernel(m.mo_coeff, m.mo_occ)
    return m


t = time.perf_counter()
mfh = host_scf(hscf.UHF)
if a.rohf:
    mfh = host_scf(hscf.ROHF, dm0=mfh.make_rdm1())
t_scf = time.perf_counter() - t
g = abs(mfh.get_grad(mfh.mo_coeff, mfh.mo_occ)).max()
mf = mfh.to_gpu()
mc = dfuccsd.DFUCCSD(mf, frozen=frozen or None)
mc.conv_tol, mc.conv_tol_normt = 1e-9, a.normt
mc.max_cycle, mc.diis_space = a.max_cycle, a.diis_space
mc.verbose = 4
_, t_cc = sync_time(mc.kernel)
stages = {k: v for k, v in dfuccsd.STATS.items()}
t_t = e_t = None
if a.t:
    cp.get_default_memory_pool().free_all_blocks()
    e_t, t_t = sync_time(mc.ccsd_t)
pool_gb = cp.get_default_memory_pool().total_bytes() / 1e9
t_grad = gstages = None
if a.grad:
    cp.get_default_memory_pool().free_all_blocks()
    if a.lambda_direct:
        mc._lambda_direct = True
    gr = mc.Gradients()
    _, t_grad = sync_time(gr.kernel)
    gstages = dict(dfuccsd_grad.STATS)
    pool_gb = max(pool_gb, cp.get_default_memory_pool().total_bytes() / 1e9)
t_grad_t = gtstages = None
if a.grad_t:
    cp.get_default_memory_pool().free_all_blocks()
    gr = mc.Gradients(ccsd_t=True)
    _, t_grad_t = sync_time(gr.kernel)
    gtstages = dict(dfuccsd_grad.STATS)
    pool_gb = max(pool_gb, cp.get_default_memory_pool().total_bytes() / 1e9)
    if e_t is not None:
        print(f'E(T) Lagrangian - energy kernel {mc.e_t - e_t:.2e}')
    e_t = mc.e_t
t_host = t_host_t = t_host_l = None
if a.host or a.host_t or a.host_lambda:
    from pyscf.cc import dfuccsd as hdfuccsd
    from pyscf import df
    mfc = mfh if not a.rohf else hscf.addons.convert_to_uhf(mfh)
    ref = hdfuccsd.UCCSD(mfc, frozen=frozen or None, mo_coeff=mc.mo_coeff,
                         mo_occ=mc.mo_occ)
    ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    ref.conv_tol, ref.conv_tol_normt, ref.verbose = 1e-9, a.normt, 0
    ref.max_cycle, ref.diis_space = a.max_cycle, a.diis_space
    if a.host:
        t = time.perf_counter()
        ref.kernel()
        t_host = time.perf_counter() - t
        print(f'host E_corr diff {mc.e_corr - ref.e_corr:.2e}')
    if a.host_t:
        from pyscf.cc import uccsd_t
        eris = ref.ao2mo()
        t = time.perf_counter()
        et_h = uccsd_t.kernel(ref, eris, mc.t1, mc.t2)
        t_host_t = time.perf_counter() - t
        if e_t is not None:
            print(f'host E(T) diff {e_t - et_h:.2e}')
    if a.host_lambda:
        from pyscf.cc import uccsd_lambda
        eris = ref.ao2mo()
        t = time.perf_counter()
        _, l1h, l2h = uccsd_lambda.kernel(ref, eris, mc.t1, mc.t2,
                                          max_cycle=a.max_cycle,
                                          tol=a.normt, verbose=0)
        t_host_l = time.perf_counter() - t
        if mc.l1 is not None:
            d = max(abs(x - y).max() for x, y in zip(mc.l1 + mc.l2,
                                                    l1h + l2h))
            print(f'host lambda max diff {d:.2e}')
na, nb = mc.nocc
rec = dict(xyz=a.xyz, basis=a.basis, charge=a.charge, spin=a.spin,
           reference='ROHF' if a.rohf else 'UHF', natm=mol.natm,
           nao=mol.nao, frozen=frozen, nocc=[int(na), int(nb)],
           nvir=[int(mc.nmo[0]) - int(na), int(mc.nmo[1]) - int(nb)],
           naux=mc.auxmol.nao, exact_scf=a.exact, scf_max_grad=float(g),
           host_scf_s=t_scf, ccsd_s=t_cc, cycles=stages.get('cycles'),
           converged=bool(mc.converged), diis_space=a.diis_space,
           conv_tol_normt=a.normt,
           stages=stages, ccsd_t_s=t_t, t_parts=dict(uccsd_t_gpu.STATS),
           grad_s=t_grad, grad_stages=gstages, grad_t_s=t_grad_t,
           grad_t_stages=gtstages, host_lambda_s=t_host_l,
           host_ccsd_s=t_host, host_t_s=t_host_t,
           host_threads=lib.num_threads(), pool_gb=pool_gb,
           e_tot=float(mc.e_tot), e_corr=float(mc.e_corr),
           e_t=None if e_t is None else float(e_t),
           gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
print(f"[{os.path.basename(a.xyz)}/{a.basis} {rec['reference']}] "
      f"nao={mol.nao} naux={rec['naux']} o={rec['nocc']} v={rec['nvir']} "
      f"CCSD {t_cc:.1f} s ({stages.get('cycles')} cycles)  "
      + (f"(T) {t_t:.1f} s  " if t_t else '')
      + (f"Λ+gradient {t_grad:.1f} s ({gstages.get('lambda_cycles')} Λ "
         f"cycles)  " if t_grad else '')
      + (f"(T) gradient {t_grad_t:.1f} s (triples "
         f"{gtstages.get('triples', 0):.1f} s, "
         f"{gtstages.get('lambda_cycles')} Λ cycles)  " if t_grad_t else '')
      + (f"host Λ {t_host_l:.1f} s  " if t_host_l else '')
      + (f"host CCSD {t_host:.1f} s  " if t_host else '')
      + (f"host (T) {t_host_t:.1f} s  " if t_host_t else '')
      + '  '.join(f'{k} {v:.1f}' for k, v in stages.items()
                  if k not in ('cycles',)))
print('RESULT ' + json.dumps(rec))
