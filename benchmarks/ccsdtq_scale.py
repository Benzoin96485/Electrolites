"""Measure CCSDTQ wall times, memory and residuals with conventional HF."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import resource
from time import perf_counter

from pyscf import gto, lib, scf

from benchmarks.ccsdtq_orca import CASES, NH2, WATER
from electrolites.ccsdtq import CCSDTQ

SYSTEMS = {k: (*case, False) for k, case in CASES.items()}
N2 = 'N 0 0 0; N 0 0 2.07'
SYSTEMS.update(
    {
        'bh_cc': ('B 0 0 0; H 0 0 2.33', 0, 0, 1, 'cc-pvdz', False),
        'nh2_cc': (NH2, 0, 1, 1, 'cc-pvdz', False),
        'water_cc': (WATER, 0, 0, 1, 'cc-pvdz', False),
        'water_ucc': (WATER, 0, 0, 1, 'cc-pvdz', True),
        'n2_631g': (N2, 0, 0, 2, '6-31g', False),
        'n2_cc': (N2, 0, 0, 2, 'cc-pvdz', False),
        'n2_plus_cc': (N2, 1, 1, 2, 'cc-pvdz', False),
    }
)


@contextmanager
def _memory(gpu, report):
    if not gpu:
        yield lambda: None
        return
    import cupy as cp

    pool = cp.cuda.MemoryPool()
    peak = 0

    def allocate(size):
        nonlocal peak
        ptr = pool.malloc(size)
        peak = max(peak, pool.used_bytes())
        return ptr

    with cp.cuda.using_allocator(allocate):
        yield cp.cuda.get_current_stream().synchronize
    report['live_peak_mb'] = peak * 1e-6
    report['pool_mb'] = pool.total_bytes() * 1e-6


def measure(name, gpu=False, *, auxbasis=None, gpu_hf=False, check=False, rohf=False):
    geom, charge, spin, nf, basis, unrestricted = SYSTEMS[name]
    mol = gto.M(atom=geom, charge=charge, basis=basis, spin=spin, unit='Bohr', verbose=0)
    cls = scf.ROHF if rohf else scf.UHF
    mf = (cls if spin else scf.RHF)(mol)
    if gpu_hf:
        mf = mf.to_gpu()
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)
    if unrestricted:
        mf = mf.to_cpu().to_uhf().to_gpu() if gpu_hf else mf.to_uhf()
    if not mf.converged:
        raise RuntimeError(f'HF convergence failed for {name}')
    calc = CCSDTQ(mf, frozen=nf, auxbasis=auxbasis, device='cuda' if gpu else 'cpu')
    calc.conv_tol, calc.conv_tol_residual = 1e-12, 1e-10
    plan = calc.estimate()
    report = dict(
        name=name,
        reference=calc.reference,
        hf=float(mf.e_tot),
        hf_s2=float((mf.to_cpu() if gpu_hf else mf).spin_square()[0])
        if spin or unrestricted
        else 0.0,
        hf_gpu=gpu_hf,
        device=calc.device,
        auxbasis=auxbasis,
        threads=lib.num_threads(),
        estimate=vars(plan),
    )
    with _memory(gpu, report) as sync:
        sync()
        t = perf_counter()
        calc.build()
        sync()
        report['build_s'] = perf_counter() - t
        t = perf_counter()
        calc.run()
        sync()
        report['solve_s'] = perf_counter() - t
        report['process_rss_high_mb'] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 0.001024
        )
    if not calc.converged:
        raise RuntimeError(f'CCSDTQ convergence failed for {name}')
    report.update(
        total=calc.e_tot, correlation=calc.e_corr, cycles=calc.cycles, residual=calc.residual_norm
    )
    if check and not mol.spin and auxbasis is None:
        if name == 'bh_cc':
            from pyscf import mcscf

            other = mcscf.CASCI(mf.to_cpu() if gpu_hf else mf, mol.nao - nf, mol.nelectron - 2 * nf)
            other.fcisolver.conv_tol = 1e-13
            other.fcisolver.lindep = 1e-24
            other.fcisolver.max_cycle = 180
            other.fcisolver.conv_tol_residual = 1e-9
            other.kernel()
            if not other.fcisolver.converged:
                raise RuntimeError('active-space FCI did not converge')
            report['fci_delta'] = calc.e_tot - other.e_tot
        elif not unrestricted:
            from pyscf.cc import rccsdtq

            modules = {'pyscf': rccsdtq}
            # Keep the uncompressed eight-index test on the small controls.
            if mol.nao <= 8:
                from pyscf.cc import rccsdtq_highm

                modules['pyscf_highm'] = rccsdtq_highm
            for label, module in modules.items():
                q = module.RCCSDTQ(mf.to_cpu() if gpu_hf else mf, frozen=nf)
                q.conv_tol, q.conv_tol_normt, q.max_cycle = 1e-12, 1e-10, 150
                t = perf_counter()
                q.kernel()
                if not q.converged:
                    raise RuntimeError(f'{module.__name__} did not converge')
                report[label + '_delta'] = calc.e_tot - q.e_tot
                report[label + '_s'] = perf_counter() - t
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--gpu-hf', action='store_true')
    p.add_argument('--rohf', action='store_true', help='use high-spin ROHF for open shells')
    p.add_argument('--fit')
    p.add_argument('--check-pyscf', action='store_true')
    p.add_argument('--report', type=Path)
    p.add_argument('--cases', nargs='+', choices=SYSTEMS)
    a = p.parse_args()
    # Exclude JIT compilation, driver initialization and the first cuBLAS handle.
    measure('h4', a.gpu)
    suite = a.cases or (
        ['bh_cc', 'n2_631g', 'nh2_cc', 'water_cc'] if a.gpu else ['h8', 'nh2_631g', 'water_631g']
    )
    rows = []
    for name in suite:
        row = measure(
            name, a.gpu, auxbasis=a.fit, gpu_hf=a.gpu_hf, check=a.check_pyscf, rohf=a.rohf
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
        if a.report:
            a.report.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
