"""Time the GPU open-shell EOM-CCSD (``electrolites.dfueom``) on DF-UCCSD
amplitudes of a DF-UHF or DF-ROHF reference: EOM-IP, EOM-EA, EOM-EE
(spin-conserving) and spin-flip EOM-EE, each with its intermediates,
Davidson and sigma-vector count; with --host also PySCF's CPU
``eom_uccsd`` on the same amplitudes, orbitals and RI basis.

    python benchmarks/dfueom_bench.py --xyz benchmarks/molecules/x.xyz \\
        --basis def2-svp --charge 1 --spin 1 [--rohf] [--frozen -1] \\
        [--kinds ip,ea,ee,sf] [--nroots 4] [--host] [--prof]

The SCF runs on the host (PySCF, to max |g| < 1e-8) and is copied to the
device; CCSD converges to conv_tol_normt 1e-7 (conv_tol 1e-9) and the EOM
roots to PySCF's default (conv_tol = the CC's conv_tol, residual its
square root). --prof prints the einsum time by subscript of the first
kind.
"""
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import parser, build_mol                        # noqa: E402

ap = parser(__doc__.splitlines()[0])
ap.add_argument('--frozen', type=int, default=-1,
                help='frozen occupied orbitals; -1 = the chemical core')
ap.add_argument('--rohf', action='store_true', help='ROHF reference')
ap.add_argument('--kinds', default='ip,ea,ee,sf')
ap.add_argument('--nroots', type=int, default=4)
ap.add_argument('--eom-tol', type=float, default=None,
                help="EOM conv_tol (default: the CC's, 1e-9; the residual "
                     "tolerance is its square root)")
ap.add_argument('--eom-cycles', type=int, default=100)
ap.add_argument('--host', action='store_true',
                help="time PySCF's CPU EOM on the GPU amplitudes")
ap.add_argument('--prof', action='store_true')
a = ap.parse_args()

import numpy as np                                             # noqa: E402
import cupy as cp                                              # noqa: E402
from pyscf import scf as hscf, lib                            # noqa: E402
from electrolites import dfuccsd, dfueom, adc_gpu              # noqa: E402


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
    m = cls(mol).density_fit(auxbasis='def2-universal-jkfit')
    m.conv_tol, m.conv_tol_grad, m.max_cycle = 1e-10, 1e-8, 300
    m.kernel(dm0=dm0)
    if not m.converged:
        m = m.newton()
        m.kernel(m.mo_coeff, m.mo_occ)
    if not m.converged:
        raise RuntimeError('SCF reference did not converge')
    return m


t0 = time.perf_counter()
mfh = host_scf(hscf.UHF)
if a.rohf:
    mfh = host_scf(hscf.ROHF, dm0=mfh.make_rdm1())
t_scf = time.perf_counter() - t0
mc = dfuccsd.DFUCCSD(mfh.to_gpu(), frozen=frozen or None)
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-9, 1e-7, 100
mc.verbose = 4
_, t_cc = sync_time(mc.kernel)
if not mc.converged:
    raise RuntimeError('DF-UCCSD did not converge')
METH = {'ip': ('EOMIP', 'IP'), 'ea': ('EOMEA', 'EA'),
        'ee': ('EOMEESpinKeep', 'EE'), 'sf': ('EOMEESpinFlip', 'EE-SF')}
if a.prof:
    # time the o v^3 slices formed from B (get_ovvv & co.)
    _ovvv = dfuccsd._UInts.ovvv

    def _timed_ovvv(self, *args):
        if not adc_gpu.PROF.get('on'):
            return _ovvv(self, *args)
        cp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        out = _ovvv(self, *args)
        cp.cuda.Stream.null.synchronize()
        adc_gpu.PROF['ovvv from B'] = adc_gpu.PROF.get('ovvv from B', 0.) \
            + time.perf_counter() - t
        return out
    dfuccsd._UInts.ovvv = _timed_ovvv
res = {}
for n, kind in enumerate(a.kinds.split(',')):
    cls, tag = METH[kind]
    cp.get_default_memory_pool().free_all_blocks()
    eom = getattr(dfueom, cls)(mc)
    eom.max_cycle = a.eom_cycles
    if a.eom_tol:
        eom.conv_tol = a.eom_tol
    if a.prof and n == 0:
        adc_gpu.PROF.clear()
        adc_gpu.PROF['on'] = True
    imds, t_i = sync_time(eom.make_imds)
    (e, _), t_d = sync_time(lambda: eom.kernel(a.nroots, imds=imds))
    adc_gpu.PROF['on'] = False
    nsig = dfueom.STATS.get('sigma_vectors_' + tag)
    res[kind] = dict(imds_s=t_i, davidson_s=t_d, sigma_vectors=nsig,
                     ladder_s=dfueom.STATS['ladder_s'],
                     sigma_rest_s=dfueom.STATS['sigma_rest_s'],
                     per_sigma_s=t_d / max(nsig, 1),
                     e=[float(x) for x in np.atleast_1d(e)],
                     converged=[bool(x) for x in np.atleast_1d(
                         eom.converged)],
                     pool_gb=cp.get_default_memory_pool().total_bytes()
                     / 1e9)
    imds = eom = None
    print(f'{tag}: imds {t_i:.1f} s, Davidson {t_d:.1f} s ({nsig} sigma '
          f'vectors, {t_d / max(nsig, 1):.2f} s each; ladders '
          f'{dfueom.STATS["ladder_s"]:.1f} s, rest '
          f'{dfueom.STATS["sigma_rest_s"]:.1f} s), roots '
          f'{res[kind]["e"]}', flush=True)
    if a.prof and n == 0:
        items = [(v, k) for k, v in adc_gpu.PROF.items() if k != 'on']
        print(f'  einsum total {sum(v for v, k in items if k != "ovvv from B"):.1f} s '
              f'({len(items)} distinct)')
        for v, k in sorted(items, reverse=True)[:25]:
            print(f'  {v:8.3f} s  {k}')
t_gpu = time.perf_counter() - t0
if a.host:
    from pyscf.cc import dfuccsd as hdfuccsd, eom_uccsd as heom
    from pyscf import df
    mfc = mfh if not a.rohf else hscf.addons.convert_to_uhf(mfh)
    ref = hdfuccsd.UCCSD(mfc, frozen=frozen or None, mo_coeff=mc.mo_coeff,
                         mo_occ=mc.mo_occ)
    ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    ref.conv_tol, ref.verbose = mc.conv_tol, 0
    ref.t1, ref.t2 = mc.t1, mc.t2
    for kind in a.kinds.split(','):
        obj = getattr(heom, METH[kind][0])(ref)
        obj.max_cycle = a.eom_cycles
        obj.conv_tol = a.eom_tol or mc.conv_tol
        t = time.perf_counter()
        eh = obj.kernel(nroots=a.nroots)[0]
        th = time.perf_counter() - t
        res[kind]['host_s'] = th
        res[kind]['host_e'] = [float(x) for x in np.atleast_1d(eh)]
        res[kind]['host_converged'] = [bool(x) for x in np.atleast_1d(obj.converged)]
        if not (all(res[kind]['converged']) and all(res[kind]['host_converged'])
                and len(res[kind]['host_e']) == len(res[kind]['e']) == a.nroots):
            res[kind]['host_max_diff'] = None
            print(f'host {kind}: {th:.1f} s, incomplete spectrum', flush=True)
            continue
        d = abs(np.asarray(res[kind]['e']) - np.atleast_1d(eh)).max()
        res[kind]['host_max_diff'] = float(d)
        print(f'host {kind}: {th:.1f} s, max |dE| {d:.1e}', flush=True)
na, nb = mc.nocc
rec = dict(xyz=a.xyz, basis=a.basis, charge=a.charge, spin=a.spin,
           reference='ROHF' if a.rohf else 'UHF', natm=mol.natm,
           nao=mol.nao, frozen=frozen, nocc=[int(na), int(nb)],
           nvir=[int(mc.nmo[0]) - int(na), int(mc.nmo[1]) - int(nb)],
           naux=mc.auxmol.nao, scf_s=t_scf, scf_e=mfh.e_tot, ccsd_s=t_cc,
           cc_correlation_e=mc.e_corr, scf_through_eom_s=t_gpu, nroots=a.nroots, eom=res,
           process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           eom_tol=a.eom_tol or mc.conv_tol, eom_cycles=a.eom_cycles,
           host_threads=lib.num_threads(),
           gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
print(f"[{os.path.basename(a.xyz)}/{a.basis} {rec['reference']}] "
      f"nao={mol.nao} naux={rec['naux']} o={rec['nocc']} v={rec['nvir']} "
      f"CCSD {t_cc:.1f} s  "
      + '  '.join(f"{k} {v['imds_s']:.1f}+{v['davidson_s']:.1f} s"
                  + (f" (host {v['host_s']:.1f} s)" if 'host_s' in v
                     else '') for k, v in res.items()))
print('RESULT ' + json.dumps(rec))
if not all(len(x['converged']) == a.nroots and all(x['converged'])
           and (not a.host or x['host_max_diff'] is not None) for x in res.values()):
    raise SystemExit('one or more EOM spectra are incomplete')
