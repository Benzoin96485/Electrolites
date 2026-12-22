"""Reproduce ORCA 7.0.0 high-spin S-1 controls on closed-donor windows."""
import argparse
from contextlib import redirect_stdout
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from .rocis_dft_orca import build, options, reference, soc
from .rocis_dft_replay import _columns
from .rocis_orca import _extract
from .rocis_soc_orca import _extract as _soc

DATA = Path(__file__).with_name('data') / 'rocis_lower_orca7.json'
GROUPS = dict(edges=69, full=69, isol=79, more=90, sweep=170, detail=48, iters=41)


def collect(root):
    rows = {}
    for group, count in GROUPS.items():
        paths = sorted(p for p in (root/group).glob('*/calc.inp') if 'ROKS' in p.read_text())
        if len(paths) != count:
            raise ValueError(f'expected {count} ROKS inputs in {group}')
        for p in paths:
            row = (_soc if group in ('edges', 'full') else _extract)(p.parent)
            if 'failure' in row:
                raise ValueError(f'failed control in {p.parent}')
            for field in ('f_length', 'f_velocity', 'final'):
                row.pop(field, None)
            rows[group+'/'+p.parent.name] = row
    return rows


def compare(mf, row, stationarity_tol=1.e-6):
    """Use the reference-spin CI ground energy, including any lowering."""
    from electrolites import rocis

    mult = mf.mol.spin+1
    ref = np.array([e for m, e in row['roots'] if m == mult])
    lower = np.array([e for m, e in row['roots'] if m == mult-2])
    higher = sum(m == mult+2 for m, e in row['roots'])
    opts = options(row['input'], len(mf.mo_occ))
    opts.pop('classes')
    opts['stationarity_tol'] = stationarity_tol
    root = rocis.matrices(mf, **opts)
    low = rocis.matrices(mf, spin_change=-1, lower_space='contracted',
                         lower_exchange='published', **opts)
    # With both flags set ORCA prints S, S-1, S+1 in that order.
    if (not len(lower) or len(ref) < 2 or low['dimension'] != row['dimensions'][1]
            or len(lower) > low['dimension'] or root['dimension'] != row['dimensions'][0]):
        raise ValueError('inconsistent root count or dimensions')
    w = np.linalg.eigvalsh(root['hamiltonian'])[:len(ref)]
    e = np.linalg.eigvalsh(low['hamiltonian'])[:len(lower)]-w[0]
    err = e-(lower-ref[0])
    result = dict(scf=mf.e_tot-row['scf'], shift=w[0], gradient=root['orbital_residual'],
                  reference=max(abs((w-w[0])-(ref-ref[0]))), lower=max(abs(err)),
                  roots=len(lower), dimension=low['dimension'], first=e[0], delta=err[0],
                  residual=row['last_residual'][1])
    if 'levels' in row:
        result.update(soc(mf, row, len(ref)-1, higher, opts, lower=len(lower)))
    return result


def replay(args):
    """Run the same operator on exported orbitals, retaining unconverged CI diagnostics."""
    root, name, row = args
    path = root/name
    if ((path/'calc.inp').read_text() != row['input']
            or 'SCF CONVERGED AFTER' not in (path/'calc.out').read_text()):
        raise ValueError(f'missing matching converged SCF in {path}')
    mf = build(reference(row['input']))
    with redirect_stdout(sys.stderr):
        mf.mo_coeff, mf.mo_occ = _columns(mf.mol, path/'calc.molden.input')
    mf.e_tot = mf.energy_tot(dm=mf.make_rdm1())
    mf.converged = True
    return name, compare(mf, row, stationarity_tol=3.e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--extract', type=Path, help='read a completed deck tree')
    mode.add_argument('--decks', type=Path, help='write inputs into a new tree')
    mode.add_argument('--fixed', type=Path, help='replay calc.molden.input exports')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.extract:
        print(json.dumps(collect(args.extract), sort_keys=True, separators=(',', ':')))
        return
    rows = json.loads(DATA.read_text())
    if args.decks:
        for name, row in rows.items():
            path = args.decks/name
            path.mkdir(parents=True, exist_ok=False)
            (path/'calc.inp').write_text(row['input'])
        return
    with get_context('spawn').Pool(args.workers) as pool:
        tasks = [(args.fixed, k, row) for k, row in rows.items()]
        print(json.dumps(dict(pool.imap_unordered(replay, tasks)), sort_keys=True))


if __name__ == '__main__':
    main()
