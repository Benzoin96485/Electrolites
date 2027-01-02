"""Joint XMS-CASPT2 spin columns versus determinant SVD and spin lowering."""

import argparse

import numpy as np

from benchmarks import msmr_caspt2_transitions as union
from benchmarks import multistate_pt2_spin as multi
from electrolites.mrpt2_multistate import MSCASPT2


def solve(mc, frozen, options, **kw):
    p = MSCASPT2(mc, xms=True, msmr=True, backend='gpu', nfrozen=frozen,
                  conv_tol=1.e-11, **options, **kw)
    p.kernel()
    if not p.converged:
        raise ArithmeticError('MS-MR solution did not converge')
    return p


def check(name, fitted, mode, *, probe=False):
    refs, frozen = multi.references(name, fitted)
    options = union.MODES[mode]
    solvers = [solve(mc, frozen, options, h_class='store') for mc in refs]
    vecs = []
    for p in solvers:
        rank, h, *v = union._vectors(p, options)
        if rank != sum(s.rank*s.next for s in p.pts[0]._subs):
            raise ArithmeticError('inconsistent determinant and contracted ranks')
        if np.max(abs(h-p.heff_raw)) > 1.e-9:
            raise ArithmeticError('inconsistent raw effective matrices')
        vecs.append(v)
    return multi._compare(refs[0]._scf, solvers, vecs, probe)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=multi.ci.CASES, action='append')
    parser.add_argument('--mode', choices=union.MODES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    for name in args.case or multi.ci.CASES:
        for mode in args.mode or ('real', 'imag', 'diagonal'):
            _, t, so, _, errors = check(name, args.fit, mode, probe=args.probe)
            print(name, mode, 'errors', *errors, 'max_soc', np.max(abs(so.soc)),
                  'overlap', t['full'].gram[0, 1], t['full'].gram[2, 3])
