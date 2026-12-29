"""Check the ORCA 7.0.0 Skala excited-state EnGrad request explicitly."""
import argparse
import json
from pathlib import Path

from benchmarks.skala_orca_response import calculate, inputs


def jobs(casida=False):
    for key, text, kind, _ in inputs():
        if kind == ('casida' if casida else 'tda'):
            text = text.replace(' NoSym\n', ' NoSym EnGrad\n').replace('nroots 3', 'nroots 3 iroot 1')
            yield key, text, kind, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--casida', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--orca', type=Path)
    mode.add_argument('--collect', action='store_true')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    if opts.orca:
        opts.work.mkdir(parents=True)
    data = dict(version='7.0.0', cases={})
    for job in jobs(opts.casida):
        row = calculate(opts, job)
        key, text = job[:2]
        path = opts.work/key
        if (path/'job.engrad').exists() or 'ORCA TERMINATED NORMALLY' in (path/'job.log').read_text():
            raise RuntimeError(f'check ORCA support in {path}')
        data['cases'][key] = dict(input=text, gradient=False, normal_termination=False, **row)
        print(key, row, flush=True)
    opts.out.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
