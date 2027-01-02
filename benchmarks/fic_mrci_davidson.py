"""MRCI +Q integral fields and nuclear gradients from dense reference weights.

Run python -m benchmarks.fic_mrci_davidson [--case water] [--fit] [--gpu].
"""
import argparse

import numpy as np

from benchmarks.fic_mrci_orbitals import REFERENCES, checks, example
from benchmarks.fic_mrci_ri import CASES


def solve(c, backend='cpu'):
    r = c.solve('mrci', backend)
    total = c.energies(c.central, ['mrci+q'])[0]+c.mc.energy_nuc()
    if abs(total-r.e_tot-r.e_davidson) > 1.e-9:
        raise ArithmeticError('inconsistent zero-field Davidson energy')
    return r


def compare(c, reference, prop, cartesian=False):
    props = {'mrci+q': prop}
    if reference in ('fixed', 'casci'):
        for kind, op, step in c.directions():
            label = 'metric_field' if kind == 'metric' else kind
            yield label, c.check(reference, props, kind, op, step)
    else:
        yield from checks(c, reference, props, cartesian)


def run(name, backend, fitted, partial=False, cartesian=False):
    c = example(name, fitted, partial)
    r = solve(c, backend)
    print(name, 'fit', fitted, 'frozen', r.nfrozen, 'weight', r.c0, 'Q', r.e_davidson, flush=True)
    refs = ['fixed', 'casci']
    if name in REFERENCES:
        refs.append(REFERENCES[name])
    for ref in refs:
        mc = c.mc if ref in ('rhf', 'casscf') else None
        prop = r.properties(ref, mc=mc, davidson=True)
        print(name, ref, 'gap', prop.davidson_gap, flush=True)
        for key, (value, err) in compare(c, ref, prop, cartesian):
            print(name, ref, key, 'target', value, 'errors', err[-1], flush=True)
            if not np.all(abs(err[-1]) < 1.e-7):
                raise ArithmeticError(f'{name} {ref} {key} field mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--partial', action='store_true', help='freeze one core in BeH2 CASSCF')
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, 'gpu' if args.gpu else 'cpu', args.fit, args.partial, args.cartesian)
