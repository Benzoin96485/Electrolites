"""Time the GPU DF-MP2 gradient (``electrolites.dfmp2_grad``) against the GPU
DF-MP2 energy and the GPU SCF gradient on the same DF-RHF (or, with --uhf,
DF-UHF, or with --rohf the RMP2 of ``electrolites.dfromp2`` on a DF-ROHF)
reference.

    python benchmarks/dfmp2_grad_bench.py --xyz benchmarks/molecules/x.xyz \\
        --basis def2-svp --frozen 0 [--uhf [--host] | --rohf]

--host also times PySCF's ``dfump2_native`` relaxed density on the host from
the same orbitals.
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
ap.add_argument('--dh', default='',
                help='a double hybrid (electrolites.dhdft) instead of RHF')
ap.add_argument('--uhf', action='store_true',
                help='DF-UHF reference and DF-UMP2 (gpu4pyscf DFUMP2)')
ap.add_argument('--rohf', action='store_true',
                help='DF-ROHF reference and RMP2 (electrolites.dfromp2)')
ap.add_argument('--max-cycle', type=int, default=50,
                help='SCF max_cycle')
ap.add_argument('--level-shift', type=float, default=0.,
                help='SCF level shift (Eh), for hard open-shell cases')
ap.add_argument('--guess-basis', default='',
                help='converge in this basis first and start from its '
                'projected density (hard open-shell cases)')
ap.add_argument('--newton', action='store_true',
                help='polish the SCF with second-order (Newton) steps; '
                'GPU DIIS stalls on some open-shell TM ROHFs')
ap.add_argument('--host', action='store_true',
                help='with --uhf: also time PySCF dfump2_native relaxed '
                'density on the host')
a = ap.parse_args()

import numpy as np                                             # noqa: E402
import cupy as cp                                              # noqa: E402
import electrolites                                            # noqa: E402
electrolites.patch_all()
electrolites.enable('dfmp2_grad')
from electrolites import dfmp2_grad                            # noqa: E402
from gpu4pyscf import scf                                      # noqa: E402
from gpu4pyscf.mp import dfmp2, dfump2                         # noqa: E402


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
if a.dh:
    from electrolites.dhdft import DoubleHybrid
    dh = DoubleHybrid(mol, a.dh, frozen=frozen or None)
    mf = dh._scf
elif a.uhf:
    mf = scf.UHF(mol).density_fit()
elif a.rohf:
    mf = scf.ROHF(mol).density_fit()
else:
    mf = scf.RHF(mol).density_fit()
mf.conv_tol = a.conv_tol
mf.conv_tol_grad = 1e-7
mf.max_cycle = a.max_cycle
mf.level_shift = a.level_shift
dm0 = None
t_guess = 0.
if a.guess_basis:
    from pyscf import scf as hscf
    import copy
    ga = copy.copy(a)
    ga.basis = a.guess_basis
    gmol = build_mol(ga)
    gmf = (scf.UHF if a.uhf else scf.ROHF if a.rohf else scf.RHF)(
        gmol).density_fit()
    gmf.conv_tol, gmf.max_cycle, gmf.level_shift = 1e-8, a.max_cycle, \
        a.level_shift
    _, t_guess = sync_time(gmf.kernel)
    gdm = cp.asnumpy(gmf.make_rdm1())
    dm0 = (np.stack([hscf.addons.project_dm_nr2nr(gmol, d, mol)
                     for d in gdm]) if a.uhf or a.rohf else
           hscf.addons.project_dm_nr2nr(gmol, gdm, mol))
_, t_scf = sync_time(lambda: mf.kernel(dm0=dm0))
if a.newton and not mf.converged:
    nmf = mf.newton()
    nmf.conv_tol, nmf.conv_tol_grad, nmf.max_cycle = a.conv_tol, 3e-7, 100
    _, t_n = sync_time(lambda: nmf.kernel(mf.mo_coeff, mf.mo_occ))
    t_scf += t_n
    for key in ('mo_coeff', 'mo_occ', 'mo_energy', 'e_tot', 'converged'):
        setattr(mf, key, getattr(nmf, key))
scf_conv = bool(mf.converged)
t_scfg = None
if not a.rohf:          # GPU4PySCF has no ROHF gradient
    _, t_scfg = sync_time(lambda: mf.nuc_grad_method().kernel())
if a.dh:
    _, t_e = sync_time(dh.kernel)
    mp = dh.mp
    g, t_g = sync_time(lambda: dh.Gradients().kernel())
    e_tot = dh.e_tot
elif a.rohf:
    from electrolites.dfromp2 import DFROMP2
    romp = DFROMP2(mf, frozen=frozen or None)
    _, t_e = sync_time(romp.kernel)
    mp = romp._mp
    cp.get_default_memory_pool().free_all_blocks()
    g, t_g = sync_time(lambda: romp.Gradients().kernel())
    e_tot = romp.e_tot
    # the ROHF SCF gradient, as the UHF gradient of the semicanonical
    # orbitals (the first term of the RMP2 gradient)
    _, t_scfg = sync_time(lambda: romp._umf.nuc_grad_method().kernel())
else:
    mp = (dfump2.DFUMP2 if a.uhf else dfmp2.DFMP2)(mf, frozen=frozen or None)
    _, t_e = sync_time(mp.kernel)
    cp.get_default_memory_pool().free_all_blocks()
    g, t_g = sync_time(lambda: mp.Gradients().kernel())
    e_tot = mp.e_tot
pool_gb = cp.get_default_memory_pool().total_bytes() / 1e9
unres = a.uhf or a.rohf or (bool(a.dh) and mol.spin != 0)
t_host = None
if a.uhf and a.host:
    from pyscf.mp import dfump2_native
    ref = dfump2_native.DFUMP2(mf.to_cpu(), frozen=frozen or None,
                               auxbasis=None)   # both: mp2fit default
    ref.verbose = 0
    t = time.perf_counter()
    ref.kernel()
    ref.make_rdm1(relaxed=True)
    t_host = time.perf_counter() - t
rec = dict(xyz=a.xyz, basis=a.basis, natm=mol.natm, nao=mol.nao,
           nocc=list(mol.nelec) if unres else mol.nelectron // 2, frozen=frozen, naux=mp.auxmol.nao,
           scf_s=t_scf, guess_scf_s=t_guess, scf_grad_s=t_scfg, mp2_energy_s=t_e,
           mp2_grad_s=t_g, stages=dict(dfmp2_grad.STATS), uhf=a.uhf,
           rohf=a.rohf, scf_converged=scf_conv,
           host_relaxed_rdm1_s=t_host, pool_gb_after_grad=pool_gb,
           s2=float(mf.spin_square()[0]) if unres else None,
           e_tot=float(e_tot), dh=a.dh, grad_norm=float(np.linalg.norm(g)),
           gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
print(f"[{os.path.basename(a.xyz)}/{a.basis}{'/' + a.dh if a.dh else ''}] nao={mol.nao} naux={rec['naux']} "
      f"frozen={frozen}  SCF {t_scf:.1f} s  SCF grad {t_scfg:.1f} s  "
      f"DF-MP2 E {t_e:.1f} s  DF-MP2 grad {t_g:.1f} s  "
      + (f"host relaxed rdm1 {t_host:.1f} s  " if t_host else '')
      + '  '.join(f'{k} {v:.1f}' for k, v in dfmp2_grad.STATS.items()))
print('RESULT ' + json.dumps(rec))
