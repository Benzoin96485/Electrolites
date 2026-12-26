"""CSF-ROPT2 displacement cache time, process peak RSS and sampled GPU memory.

    python -m benchmarks.csf_ropt2_profile --gpu --output report.json
    python -m benchmarks.csf_ropt2_profile --replay report.json
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter

CASES = ('ch2t_ri', 'ch_exact', 'hnos_ri_fc_cisd', 'lih')


def worker(name, gpu, cached):
    from benchmarks.csf_ropt2_gradient import DATA, reference
    from electrolites import csf_ropt2
    import pyscf

    data = json.loads(DATA.read_text())['runs']['gradientfine']
    mf, ref, kw = reference(data, name, gpu)
    metadata = {'pyscf': pyscf.__version__}
    if gpu:
        import cupy
        import gpu4pyscf
        metadata.update(cupy=cupy.__version__, gpu4pyscf=gpu4pyscf.__version__,
                        device=cupy.cuda.runtime.getDeviceProperties(0)['name'].decode())
        cupy.cuda.Stream.null.synchronize()
    start = perf_counter()
    out = csf_ropt2.numerical_gradient(
        mf, ref, order=2, return_info=True, cache_jk=cached, **kw)
    if gpu:
        cupy.cuda.Stream.null.synchronize()
    elapsed = perf_counter()-start
    m = mf.mol.nao*(mf.mol.nao+1)//2
    return dict(name=name, gpu=gpu, cached=cached, metadata=metadata,
                seconds=elapsed, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                cache_bytes=16*m*m if cached else 0,
                gradient=out['gradient'].tolist(), min_overlap=out['min_overlap'],
                max_residual=out['max_residual'], cycles=sum(s['cycles'] for s in out['samples']))


def run_case(name, gpu, cached, folder):
    path = folder/'case.json'
    command = [sys.executable, '-m', 'benchmarks.csf_ropt2_profile',
               '--worker', name, '--output', str(path)]
    if cached:
        command.append('--cache-jk')
    if gpu:
        report = folder/'resources.json'
        command = [sys.executable, '-m', 'benchmarks.dlpno_resource_monitor',
                   '--interval', '.5', '--output', str(report), '--', *command, '--gpu']
    subprocess.run(command, check=True)
    row = json.loads(path.read_text())
    if gpu:
        resources = json.loads(report.read_text())
        row.update(gpu_mib=resources['sampled_peak_gpu_mib'],
                   monitor_errors=len(resources['errors']),
                   gpu_samples=sum(bool(r.get('gpu_mib')) for r in resources['samples']))
    return row


def replay(data):
    import numpy as np
    from benchmarks.csf_ropt2_gradient import DATA

    devices = (False, True) if any(row['gpu'] for row in data['results']) else (False,)
    expected = {(name, device, cached) for name in CASES
                for device in devices for cached in (False, True)}
    actual = [(r['name'], r['gpu'], r['cached']) for r in data['results']]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('incomplete or repeated gradient profile cases')
    cases = json.loads(DATA.read_text())['runs']['gradientfine']['cases']
    for name in CASES:
        rows = [r for r in data['results'] if r['name'] == name]
        direct = next(r for r in rows if not r['gpu'] and not r['cached'])
        for row in rows:
            if row['gpu'] and (row['monitor_errors'] or row['gpu_samples'] < 1):
                raise ValueError('GPU memory monitoring failed')
            grad = np.array(row['gradient'])
            delta = abs(grad-direct['gradient']).max()
            orca = abs(grad-cases[name]['gradient']).max()
            if (not delta < 3.e-8 or not orca < 2.e-6
                    or not row['min_overlap'] > .999 or not row['max_residual'] < 1.1e-10):
                raise AssertionError(row)
            print(f"{name:16} {'GPU' if row['gpu'] else 'CPU'} "
                  f"{'packed' if row['cached'] else 'direct'} {row['seconds']:8.2f} s "
                  f"RSS {row['peak_rss_mib']:7.1f} MiB GPU {row.get('gpu_mib', 0):5d} MiB "
                  f"vs CPU {delta:.3g} vs ORCA {orca:.3g} Eh/bohr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--worker', choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument('--cache-jk', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay:
        replay(json.loads(args.replay.read_text()))
        return
    if not args.output or args.output.exists():
        parser.error('--output must name a new file')
    if args.worker:
        args.output.write_text(json.dumps(worker(args.worker, args.gpu, args.cache_jk)))
        return
    result = dict(threads={k: os.environ.get(k) for k in
                           ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                  sample_interval_seconds=.5, results=[])
    for name in CASES:
        for gpu in ([False, True] if args.gpu else [False]):
            for cached in (False, True):
                print(f'Starting {name} GPU={gpu} cached={cached}', flush=True)
                with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
                    row = run_case(name, gpu, cached, Path(tmp))
                print(f"  {row['seconds']:.2f} s, {row['peak_rss_mib']:.1f} MiB RSS, "
                      f"{row.get('gpu_mib', 0)} MiB device", flush=True)
                result['results'].append(row)
                args.output.write_text(json.dumps(result, indent=2)+'\n')
    replay(result)


if __name__ == '__main__':
    main()
