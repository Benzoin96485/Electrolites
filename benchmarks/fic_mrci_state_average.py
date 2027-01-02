"""Stationary FIC functionals and MRCI +Q on reoptimized SA-CASSCF orbitals.

Run python -m benchmarks.fic_mrci_state_average [--case h4] [--fit]
[--gpu] [--cartesian]. Every displaced calculation uses a full determinant
Hamiltonian, a fresh SVD and dense eigenvectors or linear solves.
"""
import argparse

import numpy as np

from benchmarks.caspt2k_state_average import CASES, Fields
from benchmarks.fic_mrci_response import METHODS, energies, projected
from benchmarks.fic_mrci_ri import _basis
from electrolites.fic_mrci import fic_mrci

MODELS = METHODS + ('mrci+q',)


class Control(Fields):
    def __init__(self, name, fitted=False, backend='cpu', models=MODELS):
        super().__init__(name, fitted)
        self.models = tuple(models)
        nf = self.system.options['nfrozen']
        n = self.mc.mol.nelectron-2*nf
        self.factors = dict(mrci=1., ddci3=1., cepa0=0., acpf=2./n, aqcc=(4.*n-6.)/(n*(n-1)))
        self.options = dict(root=0, nfrozen=nf, thresh=1.e-6)
        self.dims, self.results, self.props = [], [], []
        target = []
        for i, state in enumerate(self.states(self.mc)):
            solved = {}
            dims = _basis(state, **self.options)[2]
            for model in self.models:
                method = 'mrci' if model == 'mrci+q' else model
                if method not in solved:
                    solved[method] = fic_mrci(
                        self.mc, method, root=i, nfrozen=nf, conv_tol=1.e-10, max_cycle=200,
                        backend=backend, density_fit=self.mc.with_df if fitted else None)
                r = solved[method]
                expected = dict(dims, H=0) if method == 'ddci3' else dims
                if r.class_dimensions != expected:
                    raise ArithmeticError(f'inconsistent {method} class dimensions')
                self.results.append(r)
                self.props.append(r.properties('sa-casscf', mc=self.mc, davidson=model == 'mrci+q'))
                target.append(r.e_tot+(r.e_davidson if model == 'mrci+q' else 0.))
            self.dims.append(dims)
        self.error = self.energy(self.mc, self.g)-target
        if np.max(abs(self.error)) > 1.e-9:
            raise ArithmeticError(f'inconsistent central energies {self.error}')

    def energy(self, mc, g):
        out = []
        for i, state in enumerate(self.states(mc)):
            point = projected(state, self.options, mc.get_hcore(), g)
            if abs(point[0][0, 0]+mc.energy_nuc()-state.e_tot) > 1.e-10:
                raise ArithmeticError('determinant and CASCI references disagree')
            out.extend(energies(point, self.models, self.dims[i], self.factors)+mc.energy_nuc())
        return np.array(out)


def run(name, fitted, backend, cartesian, scan=False):
    c = Control(name, fitted, backend)
    print(name, 'energy', np.max(abs(c.error)), 'targets', len(c.results), flush=True)
    for kind, op, step in c.directions(cartesian):
        if scan and kind == 'geometry':
            continue
        for t in ((step, 3.*step, 6.*step) if scan else (step,)):
            _, errors, ov = c.check(kind, op, t)
            last = errors[-1].reshape(-1, len(c.models))
            individual = np.max(abs(last))
            gaps = np.max(np.ptp(last, axis=0))
            print(name, kind, 'state', individual, 'gap', gaps, 'davidson',
                  np.max(abs(last[:, -1])), 'overlap', ov, 'step', t, flush=True)
            if max(individual, gaps) > 1.e-7:
                raise ArithmeticError('inconsistent relaxed FIC response')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--scan', action='store_true',
                        help='repeat integral slopes at the nominal, triple and sixfold step')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, args.fit, 'gpu' if args.gpu else 'cpu', args.cartesian, args.scan)
