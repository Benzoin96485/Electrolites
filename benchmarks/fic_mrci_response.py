"""Independent integral fields for the stationary FIC-MRCI family.

Run python -m benchmarks.fic_mrci_response [--case water] [--fit] [--gpu].
All displaced points use projected full-determinant Hamiltonians on the CPU.
"""
import argparse

import numpy as np

from benchmarks import caspt2k_orbitals as exact
from benchmarks import caspt2k_ri as ri
from benchmarks import fic_nevpt_eri as two
from benchmarks import fic_nevpt_relax as one
from benchmarks.fic_mrci_ri import CASES, METHODS, _basis, _solve
from electrolites.fic_mrci import fic_mrci


def projected(mc, options, h, g, basis=None):
    """All electrons explicit including frozen orbitals in each determinant."""
    if basis is None:
        basis = _basis(mc, **options)
    sp, x, dims = basis
    c = mc.mo_coeff
    eri = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, g, optimize=True)
    hx = sp.apply_2e(c.T @ h @ c, eri, x.reshape(-1, sp.na, sp.nb))
    return x @ hx.reshape(x.shape).T, dims


def energies(point, methods, expected, factors):
    """Dense stationary energies with a freshly normalized Davidson weight."""
    matrix, dims = point
    if dims != expected:
        raise ArithmeticError('contracted rank changed at perturbed field')
    out = []
    for method in methods:
        if method == 'mrci+q':
            # Recompute the normalized reference weight independently
            # at every point, directly on the unshifted Hamiltonian.
            energy, vectors = np.linalg.eigh(matrix)
            weights = vectors[0]**2
            k = int(np.argmax(weights))
            out.append(energy[k]+(1.-weights[k])*(energy[k]-matrix[0, 0]))
            continue
        n = len(matrix)-(dims['H'] if method == 'ddci3' else 0)
        corr, _ = _solve(matrix[:n, :n], factors[method], 'reference')
        out.append(matrix[0, 0]+corr)
    return np.array(out)


class Comparison:
    @classmethod
    def example(cls, name, fitted=False, *, thresh=1.e-6):
        mc = ri.molecule(name) if fitted else exact.molecule(name)
        return cls(mc, **CASES[name], thresh=thresh)

    def __init__(self, mc, *, nfrozen, root=0, thresh=1.e-6):
        self.mc = mc
        self.options = dict(root=root, thresh=thresh, nfrozen=nfrozen)
        self.basis = _basis(mc, **self.options)
        self.h = mc.get_hcore()
        self.fit = getattr(mc, 'with_df', None)
        if self.fit is None:
            self.g = mc.mol.intor('int2e', aosym='s1')
        else:
            self.b = ri._three(mc.mol, self.fit.auxmol)
            self.v = ri._metric(self.fit.auxmol)
            self.rank = self.fit.get_naoaux()
            self.g = ri.four_index(self.b, self.v, self.rank)
        n = mc.mol.nelectron-2*self.options['nfrozen']
        self.factors = dict(mrci=1., ddci3=1., cepa0=0., acpf=2./n, aqcc=(4.*n-6.)/(n*(n-1)))
        self.central = projected(mc, self.options, self.h, self.g, self.basis)

    def solve(self, method, backend='cpu'):
        r = fic_mrci(self.mc, method, **self.options, conv_tol=1.e-10,
                     max_cycle=200, density_fit=self.fit, backend=backend)
        e = self.energies(self.central, [method])[0] + self.mc.energy_nuc()
        dims = self.basis[2]
        dims = dict(dims, H=0) if method == 'ddci3' else dims
        if not r.converged or r.class_dimensions != dims or abs(e-r.e_tot) > 1.e-10:
            raise ArithmeticError(f'inconsistent central energy or ranks {r} vs {e} {dims}')
        return r

    def energies(self, point, methods):
        return energies(point, methods, self.basis[2], self.factors)

    def directions(self):
        yield 'one', one.external_operator(self.mc), .0002
        yield 'two', two.operator(self.mc), .0001
        if self.fit is not None:
            rng = np.random.default_rng(317)
            for name, tensor in [('raw', self.b), ('metric', self.v)]:
                a = rng.normal(size=tensor.shape)
                a += a.swapaxes(-1, -2)
                yield name, a/np.linalg.norm(a), .00005

    def point(self, reference, direction, field):
        h, g = self.h, self.g
        if direction == 'one':
            h = h+field
        elif direction == 'two':
            g = g+field
        elif direction == 'raw':
            g = ri.four_index(self.b+field, self.v, self.rank)
        elif direction == 'metric':
            g = ri.four_index(self.b, self.v+field, self.rank)
        else:
            raise ValueError(direction)
        if reference == 'fixed':
            return projected(self.mc, self.options, h, g, self.basis)
        mc, _ = ri._displaced(self.mc, reference, self.options['root'], self.mc.mol, g, h)
        return projected(mc, self.options, h, g)

    def check(self, reference, props, direction, op, step):
        def value(p):
            if direction == 'one':
                return p.one_body(op, ao_repr=True)
            if direction == 'two':
                return p.two_body(op, ao_repr=True)
            return np.sum(p.fitting_derivatives()[int(direction == 'metric')]*op)

        def slope(t):
            plus = self.energies(self.point(reference, direction, t*op), props)
            minus = self.energies(self.point(reference, direction, -t*op), props)
            return (plus-minus)/(2.*t)

        analytic = np.array([value(p) for p in props.values()])
        coarse, fine = slope(step), slope(step/2.)
        return analytic, np.array([coarse, fine, (4.*fine-coarse)/3.]) - analytic


def run(name, fitted=False, backend='cpu', *, methods=METHODS, thresh=1.e-6):
    c = Comparison.example(name, fitted, thresh=thresh)
    results = {key: c.solve(key, backend) for key in methods}
    print(name, 'fit', fitted, 'rank', c.basis[2], methods, flush=True)
    for reference in ('fixed', 'casci'):
        props = {k: r.properties(reference) for k, r in results.items()}
        for kind, op, step in c.directions():
            value, errors = c.check(reference, props, kind, op, step)
            print(name, reference, kind, 'target', value, 'errors', errors[-1], flush=True)
            if not np.all(abs(errors[-1]) < 1.e-7):
                raise ArithmeticError('field mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--method', choices=METHODS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--thresh', default=1.e-6, type=float)
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, args.fit, 'gpu' if args.gpu else 'cpu',
            methods=args.method or METHODS, thresh=args.thresh)
