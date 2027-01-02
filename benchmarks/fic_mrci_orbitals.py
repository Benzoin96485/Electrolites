"""FIC orbital fields and analytic gradient checks against dense determinants.

Run python -m benchmarks.fic_mrci_orbitals [--case nh2] [--fit] [--cartesian].
The analytic result can use --gpu. All reoptimized points run on the host.
"""
import argparse

import numpy as np

from benchmarks import caspt2k_orbitals as exact
from benchmarks import caspt2k_ri as ri
from benchmarks.fic_mrci_response import METHODS, Comparison, projected

REFERENCES = dict(beh2='rhf', water='rhf', nh2='casscf')
REFERENCES['beh2-casscf'] = 'casscf'


class Geometry(ri.Fields):
    """Rebuild exact ERIs or displace the primary, auxiliary and metric separately."""

    def __init__(self, control, reference, props):
        self.c, self.name, self.methods = control, reference, tuple(props)
        self.mc, self.options = control.mc, control.options
        self.gradients = {'geometry': np.stack([p.nuclear_gradient() for p in props.values()])}
        if control.fit is not None:
            self.aux = control.fit.auxmol
            self.b, self.v, self.rank = control.b, control.v, control.rank
            terms = [p.fitting_gradient_components() for p in props.values()]
            for key in terms[0]:
                self.gradients[key] = np.stack([d[key] for d in terms])

    def energy(self, m, g):
        point = projected(m, self.options, m.get_hcore(), g)
        return self.c.energies(point, self.methods)+m.energy_nuc()

    def at(self, kind, field):
        if self.c.fit is not None:
            return super().at(kind, field)
        if kind != 'geometry':
            raise ValueError(kind)
        mol = self.mc.mol
        moved = mol.set_geom_(mol.atom_coords()+field, unit='Bohr', inplace=False)
        g = moved.intor('int2e', aosym='s1')
        m, overlap = ri._displaced(self.mc, self.name, self.options['root'], moved, g)
        return self.energy(m, g), overlap

    def directions(self, cartesian=False):
        a = np.random.default_rng(518).normal(size=(self.mc.mol.natm, 3))
        for kind in self.gradients:
            yield kind, a/np.linalg.norm(a), .002 if kind == 'geometry' else .0002
        if cartesian:
            for x in np.eye(a.size):
                yield 'geometry', x.reshape(-1, 3), .002

    def check(self, kind, op, step):
        analytic = np.einsum('kix,ix->k', self.gradients[kind], op)
        estimates = []
        for t in (step, step/2.):
            plus, minus = [self.at(kind, sign*t*op)[0] for sign in (1., -1.)]
            estimates.append((plus-minus)/(2.*t))
        coarse, fine = estimates
        return analytic, np.array([coarse, fine, (4.*fine-coarse)/3.])-analytic


def checks(c, ref, props, cartesian=False, two_step=None):
    for kind, op, step in c.directions():
        # Canonical RHF subspaces can move rapidly under a two-body field.
        if kind == 'two':
            if two_step is not None:
                if not 0. < two_step < np.inf:
                    raise ValueError('two_step must be positive and finite')
                step = two_step
            elif ref == 'rhf':
                step *= .5
        label = 'metric_field' if kind == 'metric' else kind
        yield label, c.check(ref, props, kind, op, step)
    geo = Geometry(c, ref, props)
    for kind, op, step in geo.directions(cartesian):
        yield kind, geo.check(kind, op, step)


def example(name, fitted, partial=False):
    if name == 'beh2-casscf' and partial:
        mc = ri.molecule(name) if fitted else exact.molecule(name)
        return Comparison(mc, nfrozen=1)
    return Comparison.example(name, fitted)


def run(name, fitted, backend, *, methods=METHODS, cartesian=False, partial=False,
        two_step=None):
    c = example(name, fitted, partial)
    ref = REFERENCES[name]
    props = {key: c.solve(key, backend).properties(ref, mc=c.mc) for key in methods}
    print(name, 'fit', fitted, 'frozen', c.options['nfrozen'], 'orbital gap',
          next(iter(props.values())).orbital_gap, methods, flush=True)
    for kind, (value, err) in checks(c, ref, props, cartesian, two_step):
        print(name, kind, 'target', value, 'errors', err[-1], flush=True)
        if not np.all(abs(err[-1]) < 1.e-7):
            raise ArithmeticError(f'field mismatch for {name} {kind}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=REFERENCES, action='append')
    parser.add_argument('--method', choices=METHODS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--two-step', type=float, help='coarser step for the two-body field')
    parser.add_argument('--partial', action='store_true', help='freeze one core in BeH2 CASSCF')
    args = parser.parse_args()
    for case in args.case or REFERENCES:
        run(case, args.fit, 'gpu' if args.gpu else 'cpu', methods=args.method or METHODS,
            cartesian=args.cartesian, partial=args.partial, two_step=args.two_step)
