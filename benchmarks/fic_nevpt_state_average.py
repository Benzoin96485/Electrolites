"""SA-CASSCF fields and determinant contour checks for higher FIC-NEVPT.

Run python -m benchmarks.fic_nevpt_state_average [--fit] [--cartesian]
[--gpu] [--case h4]. Disturb the AO integrals before reoptimizing each
ensemble. Only the central calculation uses the perturbation series.
"""
import argparse

import numpy as np

from benchmarks.caspt2k_state_average import Fields
from benchmarks.fic_nevpt_ri import coefficients
from electrolites.fic_nevpt import fic_nevpt

# (highest order, include Rayleigh-Schroedinger normalization terms)
CASES = {
    'h4': (3, False), 'h4-mix': (6, True), 'h4-extra': (5, False),
    'lih': (4, True), 'lih-mix': (5, False),
    'beh2': (7, False), 'beh2-mix': (4, True),
}


class Control(Fields):
    def __init__(self, name, fitted=False, backend='cpu'):
        super().__init__(name, fitted)
        order, norm = CASES[name]
        options = dict(nfrozen=self.system.options['nfrozen'], order=order,
                       renormalize=norm, backend=backend,
                       density_fit=self.mc.with_df if fitted else None)
        self.results = [fic_nevpt(self.mc, root=i, **options) for i in range(len(self.mc.ci))]
        self.props = [r.properties().relaxed('sa-casscf', mc=self.mc) for r in self.results]
        series = np.array([np.r_[r.e_ref, 0., r.energies[2:]] for r in self.results])
        self.error = self.energy(self.mc, self.g)-series
        if np.max(abs(self.error)) > 1.e-9:
            raise ArithmeticError(f'inconsistent central coefficients {self.error}')

    def energy(self, mc, g):
        return np.array([coefficients(state, g, r)
                         for state, r in zip(self.states(mc), self.results)])


def run(name, fitted, backend, cartesian):
    c = Control(name, fitted, backend)
    print(name, 'energy', np.max(abs(c.error)), 'roots, orders', c.error.shape, flush=True)
    for kind, op, step in c.directions(cartesian):
        _, errors, ov = c.check(kind, op, step, by_order=True)
        last = errors[-1]
        individual = np.max(abs(last))
        gaps = np.max(np.ptp(last, axis=0))
        total = np.max(abs(last.sum(axis=1)))
        print(name, kind, 'coefficient', individual, 'gap', gaps, 'total', total,
              'overlap', ov, flush=True)
        if max(individual, gaps, total) > 1.e-7:
            raise ArithmeticError('inconsistent relaxed FIC-NEVPT response')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, args.fit, 'gpu' if args.gpu else 'cpu', args.cartesian)
