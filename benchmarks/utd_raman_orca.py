"""ORCA 7.0.0 six-direction field curvatures for unrestricted TDA and TDHF."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from . import td_raman_orca as signed
from . import utd_hessian_orca as ir

DATA = Path(__file__).with_name('data')/'utd_raman_orca7.json'
STEPS = (16, *signed.STEPS)


def _steps(case, tight):
    if not tight:
        return STEPS
    return (16, 8, 4, 2) if case.startswith('ch2') else (64, 32, 16, 8)


def inputs(*, tight=False):
    if not tight:
        yield from signed.inputs(reference=ir, steps=STEPS)
        return
    for name, deck in signed.inputs(reference=ir, steps=(64, 32, 16, 8, 4, 2)):
        size = re.search(r'(\d+)$', name)
        if int(size[1]) not in (0, *_steps(name, True)):
            continue
        for old, new in (('2.e-9', '5.e-11'), ('1.e-9', '2.e-11'),
                         ('TolE 1.e-11', 'TolE 1.e-12'), ('Tcut 1.e-15', 'Tcut 1.e-16'),
                         ('RTol 1e-9', 'RTol 1e-14'), ('ETol 1e-12', 'ETol 1e-14'),
                         ('Z_Tol = 1e-9', 'Z_Tol = 1e-12')):
            deck = deck.replace(old, new)
        yield name, deck


def audit(path, *, tight=False):
    return ir.audit(path, jobs=inputs(tight=tight))


def archive(*, tight=False):
    path = DATA.with_name('utd_raman_orca7_tight.json') if tight else DATA
    return json.loads(path.read_text())


def report(rows, case, *, compare=False, gpu=False, tight=False, reoptimize=False):
    """Directional electric curvatures of ORCA gradients and permanent dipoles."""
    steps = _steps(case, tight)
    sample = [v for k, v in rows.items() if k.startswith(case+'-')]
    out = dict(case=case, steps=steps, count=len(sample), overlap=min(v['overlap'] for v in sample),
               gap=min(v['gap'] for v in sample))
    if compare or reoptimize:
        from .tda_raman import ORIGIN, differences
        from .utd_cpcm import solve
        from electrolites import utd_response
        deck = dict(inputs(tight=tight))[case+'-g0']
        index = int(re.search(r' IRoot (\d+)', deck)[1])
        options = dict(method='uhf', tda=case.endswith('tda'), eps=None, gpu=gpu, action=True)
        td = solve(ir.molecule(deck), **options)
        a = utd_response.raman_derivative(td, index, origin=ORIGIN)
        out['energy_error'] = abs(a['energy']-rows[case+'-g0']['energy'])
        if reoptimize:
            out['displacements'] = differences(td, index, options, a, 'all', unrestricted=True)
    for key, op in [('derivative', 'gradient'), ('hyperpolarizability', 'dipole')]:
        tensors = signed.estimates(rows, case, op, steps=steps)
        estimates = np.array(tensors[len(steps):])
        # A single off-axis test determines a complete symmetric pair.
        out[key] = dict(magnitude=float(np.abs(estimates[0]).max()),
                        spread=np.abs(np.diff(estimates, axis=0)).max(axis=(1, 2, 3)).tolist())
        if compare or reoptimize:
            error = np.abs(tensors-a[key].reshape(-1, 3, 3))
            out[key]['error'] = error.max(axis=(1, 2, 3)).tolist()
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit', type=Path)
    cli.add_argument('--run', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--compare', action='store_true')
    cli.add_argument('--tight', action='store_true')
    cli.add_argument('--reoptimize', action='store_true')
    cli.add_argument('--case', choices=ir.CASES)
    args = cli.parse_args()
    if args.run:
        if not args.orca or args.audit:
            cli.error('--run requires --orca and excludes --audit')
        ir.run(args.run, args.orca, jobs=inputs(tight=args.tight))
    rows = archive(tight=args.tight)
    if (args.run or args.audit) and audit(args.run or args.audit, tight=args.tight) != rows:
        raise ValueError('field probes differ from the ORCA 7.0.0 archive')
    for label in ((args.case,) if args.case else ir.CASES):
        print(json.dumps(report(rows, label, compare=args.compare, gpu=args.gpu, tight=args.tight,
                                reoptimize=args.reoptimize)))
