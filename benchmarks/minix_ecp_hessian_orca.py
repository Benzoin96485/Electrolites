"""Differentiate ORCA HF-3c gradients at the existing displaced geometries."""
import argparse
import json
from pathlib import Path

from pyscf import gto

from .composite_3c_gradient import read
from .minix_ecp import check_ecps
from .minix_ecp_fd import displaced, run

DATA = Path(__file__).with_name('data')/'minix_ecp_hessian_orca7.json'


def tasks():
    for key, tag, inp in displaced():
        if tag != 'engrad':
            yield key, tag, inp.replace('! ', '! EnGrad ', 1)


def collect(folder, data):
    rows = {}
    for key, tag, inp in tasks():
        path = folder/key/tag
        if (path/'calc.inp').read_text() != inp:
            raise ValueError(f'input mismatch in {path}')
        geometry = inp.split('* xyz')[1].splitlines()[1:-1]
        atoms = '; '.join(geometry)
        check_ecps((path/'calc.out').read_text(),
                   [a for a, _ in gto.format_atom(atoms)], key.split('_')[0])
        record = read(path, 'HF-3c', (atoms, None, None))
        rows.setdefault(key, {})[tag] = {k: record[k] for k in ('total', 'gradient')}
    data.write_text(json.dumps(dict(program='ORCA 7.0.0', units='Eh, Eh/bohr', rows=rows),
                               indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--orca', type=Path, help='Run new jobs before parsing')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    opt = p.parse_args()
    if opt.orca is not None:
        run(opt.folder, opt.orca, opt.jobs, tasks=tasks())
    collect(opt.folder, opt.data)
