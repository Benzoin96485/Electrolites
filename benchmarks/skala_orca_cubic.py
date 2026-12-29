"""Check ORCA 7.0.0 Skala hyperpolarizability and Raman requests."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from benchmarks.skala_orca_hessian import SYSTEMS, deck as frequency_deck

REQUESTS = {'beta': 'SP\n%elprop Hyperpol true end',
            'beta-polar': 'SP\n%elprop Polar true Hyperpol true end',
            'raman': 'Freq Raman',
            'numerical': 'NumFreq Raman'}
POLAR = 'WARNING: Skala DFT functional is not compatible with Polarizabilities'
KERNEL = 'Invalid or unknown value for Exchange in DFT XC-Kernel'
ABORT = 'ORCA finished by error termination in PROPINT'


def deck(name, request):
    return frequency_deck('Freq', name).replace('Freq\n', REQUESTS[request]+'\n')


def collect(path, name, request):
    text = (path/'job.inp').read_text()
    log = (path/'job.log').read_text(errors='replace')
    status = int((path/'status').read_text())
    if (text != deck(name, request) or 'Program Version 7.0.0 ' not in log
            or 'Call to otool_skala did not succeed' in log or 'ORCA TERMINATED NORMALLY' in log
            or (path/'job.hess').exists() or 'RAMAN SPECTRUM' in log):
        raise ValueError(f'ORCA setup or support has changed in {path}')
    cycles = re.findall(r'SCF CONVERGED AFTER\s+(\d+) CYCLES', log)
    result = dict(input=text, status=status, normal_termination=False, hessian=False,
                  numerical_fallback='Switching to Numerical Frequencies!' in log)
    if request.startswith('beta'):
        if status != 25 or POLAR not in log or 'Skipping actual calculation' not in log or cycles:
            raise ValueError(f'unexpected Skala hyperpolarizability outcome in {path}')
        result.update(marker=POLAR)
    else:
        if (status != 0 or KERNEL not in log or ABORT not in log or len(cycles) != 1
                or 'Calculating gradient on displaced geometry' in log):
            raise ValueError(f'unexpected Skala Raman outcome in {path}')
        result.update(marker=KERNEL, termination=ABORT, cycles=int(cycles[0]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--orca', type=Path)
    mode.add_argument('--collect', action='store_true')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--requests', nargs='+', choices=list(REQUESTS), default=list(REQUESTS))
    opts = parser.parse_args()
    data = dict(orca='7.0.0', cases={})
    for name in SYSTEMS:
        for request in opts.requests:
            key = f'{request}-{name}'
            path = opts.work/key
            if opts.orca:
                path.mkdir(parents=True)
                (path/'job.inp').write_text(deck(name, request))
                with (path/'job.log').open('w') as f:
                    run = subprocess.run([opts.orca.resolve(), 'job.inp'], cwd=path,
                                         stdout=f, stderr=subprocess.STDOUT,
                                         env=dict(os.environ, OMP_NUM_THREADS='1'))
                (path/'status').write_text(str(run.returncode))
            row = collect(path, name, request)
            print(key, row['status'], row['marker'], flush=True)
            data['cases'][key] = row
    opts.out.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
