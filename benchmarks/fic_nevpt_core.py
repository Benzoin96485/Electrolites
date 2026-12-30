"""Canonical partial-freeze response of a stationary single-state CASSCF.

    python -m benchmarks.fic_nevpt_core [--backend gpu]

Every displaced reference reoptimizes and recanonicalizes the inactive
space with its selected-state Fock matrix.
"""
import argparse
import json

import numpy as np

from benchmarks.fic_nevpt_eri import check as check_eri
from benchmarks.fic_nevpt_field import BEH2, H2O, NH2
from benchmarks.fic_nevpt_relax import check, external_operator, optimized
from electrolites.fic_nevpt import fic_nevpt

CASES = [
    (BEH2, 2, 2, 1, 7, False),
    (H2O, 3, 4, 1, 4, True),
    (H2O, 3, 4, 2, 4, False),
    (NH2, 3, 3, 1, 3, False),
]


def core_operator(mc, frozen):
    """Only an off-diagonal frozen/correlated inactive matrix element."""
    sc = mc._scf.get_ovlp() @ mc.mo_coeff
    op = np.outer(sc[:, frozen-1], sc[:, frozen])
    return op + op.T


def partial_fields(atom, ncas, ne, frozen, order, norm, backend='cpu'):
    mc = optimized(atom, ncas, ne, canonicalize=True)
    opts = dict(reference='casscf', order=order, nfrozen=frozen,
                renormalize=norm, backend=backend)
    one = check(mc, external_operator(mc), **opts)
    two = check_eri(mc, step=5e-5, **opts)
    return one, two


def isolate(backend='cpu'):
    mc = optimized(canonicalize=True)
    op = core_operator(mc, 1)
    p = fic_nevpt(mc, 4, nfrozen=1, backend=backend).properties()
    fixed = p.relaxed().one_body(op, ao_repr=True, by_order=True)
    full = check(mc, op, reference='casscf', order=4, nfrozen=1, backend=backend)
    return dict(fixed=fixed.tolist(), **full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    for case in CASES:
        for i, rec in enumerate(partial_fields(*case, backend=args.backend), 1):
            print(json.dumps(dict(op=i, system=case[0], backend=args.backend, **rec)), flush=True)
    print(json.dumps(dict(op='frozen-core only', backend=args.backend, **isolate(args.backend))),
          flush=True)
