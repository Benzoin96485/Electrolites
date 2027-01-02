"""Independent fixed-reference CASPT2-K field derivatives from determinants.

Run with python -m benchmarks.caspt2k_response [--gpu].
The field benchmark forms the full projected Hamiltonian on the host and
solves dense equations. It does not differentiate the production tensors.
"""
import argparse
import json

import numpy as np

from benchmarks import caspt2k_order as order
from electrolites import mrpt2_ref as det
from electrolites.caspt2k import CASPT2K


def checkpoint(name='ch2'):
    """Fixed distorted CAS(4,4) references used for the permutation checks."""
    records = json.loads(order.ARCHIVE.read_text())
    return order.reference(order.config(name), records[name]['columns'])


def solve(mc, backend='cpu', **options):
    pt = CASPT2K(mc)
    pt.backend = backend
    pt.verbose = 0
    pt.active_basis = 'reference'
    pt.h_class = 'store'
    pt.conv_tol, pt.max_cycle = 1.e-11, 300
    for k, v in options.items():
        setattr(pt, k, v)
    pt.kernel()
    if not pt.converged:
        raise ArithmeticError('failed CASPT2-K equations')
    return pt


class Determinants:
    """All-electron, exact-integral control in the input orbital basis."""

    def __init__(self, mc, treg=.01):
        self.mo = mc.mo_coeff
        self.treg = treg
        r = self.r = det.Reference(mc.mol, self.mo, mc.ci, mc.ncore, mc.ncas, mc.nelecas)
        self.sp = r.full_space()
        self.active = a = slice(r.ncore, r.ncore+r.ncas)
        # Keep the same contracted span using right singular vectors.
        vectors, cls = [], []
        for k, v in r.vectors().items():
            _, s, w = np.linalg.svd(v, full_matrices=False)
            sel = w[s*s > 1.e-6]
            vectors.extend(sel)
            cls.extend([k]*len(sel))
        self.b = np.asarray(vectors)
        self.cls = np.array(cls)
        self.intra = np.equal.outer(self.cls, self.cls)
        self.coupling = self.b @ self.sp.apply_2e(r.h1, r.eri, r.c0).ravel()
        c = slice(0, r.ncore)
        self.ha = np.zeros_like(r.h1)
        self.ga = np.zeros_like(r.eri)
        self.ha[a, a] = (r.h1[a, a] + 2.*np.einsum('pqii->pq', r.eri[a, a, c, c])
                         - np.einsum('piiq->pq', r.eri[a, c, c, a]))
        self.ga[a, a, a, a] = r.eri[a, a, a, a]
        self.base = self.project(r.fock, self.ha, self.ga)

    def _fit(self, h, g, attach):
        """Build the two commutators and packed maps by applying E_pq."""
        r, sp = self.r, self.sp
        n = r.ncas
        t, u = np.tril_indices(n)

        def excite(v):
            out = []
            for p in range(self.active.start, self.active.stop):
                i, j = (p, 0) if attach else (self.active.stop, p)
                out.append(sp.apply(i, j, v))
            return np.array(out)

        def act(x):
            return sp.apply_1e(h, x) if g is None else sp.apply_2e(h, g, x)

        singles = excite(r.c0)

        def packed(v):
            m = singles.reshape(n, -1) @ v.reshape(n, -1).T
            return (.5*(m+m.T))[t, u]

        # The shifted CAS vector is held fixed. Retain [H, E] even when
        # the state is no longer an eigenstate at nonzero field.
        k = packed(act(singles) - excite(act(r.c0)))
        columns = []
        for i, j in zip(t, u):
            f = np.zeros_like(r.h1)
            f[r.ncore+i, r.ncore+j] = 1.
            f += f.T
            columns.append(packed(sp.apply_1e(f, singles)
                                  - np.vdot(r.c0, sp.apply_1e(f, r.c0))*singles))
        # Augment the least-squares problem instead of using X's spectrum.
        lhs = np.vstack((np.array(columns).T, self.treg*np.eye(len(t))))
        y = np.linalg.lstsq(lhs, np.r_[k, np.zeros_like(k)], rcond=None)[0]
        fitted = np.zeros((n, n))
        fitted[t, u] = y
        return fitted + fitted.T

    def project(self, fock, h, g=None):
        """Project the ordinary Fock operator and replace the six active blocks."""
        sp, r, a = self.sp, self.r, self.active

        def block(f, basis):
            y = sp.apply_1e(f, basis.reshape(-1, sp.na, sp.nb))
            f0 = np.vdot(r.c0, sp.apply_1e(f, r.c0))
            return basis @ y.reshape(basis.shape).T - f0*np.eye(len(basis))

        m = block(fock, self.b)
        for attach, classes in ((True, 'ABE'), (False, 'CFG')):
            delta = np.zeros_like(fock)
            delta[a, a] = self._fit(h, g, attach) - fock[a, a]
            for key in classes:
                idx = self.cls == key
                if idx.any():
                    m[np.ix_(idx, idx)] += block(delta, self.b[idx])
        return .5*(m+m.T)

    def perturb(self, operator):
        """Construct the affine Hamiltonian for a unit AO perturbation."""
        o = self.mo.T @ operator @ self.mo
        h = np.zeros_like(o)
        h[self.active, self.active] = o[self.active, self.active]
        oc = self.sp.apply_1e(o, self.r.c0)
        return np.vdot(self.r.c0, oc), self.b @ oc.ravel(), self.project(o, h)

    def energy(self, step=0., perturbation=(0., 0., 0.), *, coupled=True,
               shift=0., imag_shift=0., state=False):
        """Field-dependent energy increment and optional normalized determinant vector."""
        ref, dv, dm = perturbation
        v = self.coupling + step*dv
        m = self.base + step*dm
        b = m*self.intra
        if not coupled:
            m = b
        a = m + shift*np.eye(len(m))
        if imag_shift:
            a += imag_shift**2 * np.linalg.inv(b + shift*np.eye(len(m)))
        x = np.linalg.solve(a, -v)
        e = (2.*v + m @ x) @ x + step*ref
        if state:
            psi = self.r.c0.ravel() + self.b.T @ x
            return e, (psi / np.linalg.norm(psi)).reshape(self.r.c0.shape)
        return e

    def field(self, op, step=2.e-4, **options):
        delta = self.perturb(op)

        def central(h):
            return (self.energy(h, delta, **options)-self.energy(-h, delta, **options))/(2*h)

        coarse, fine = central(step), central(.5*step)
        return np.array([coarse, fine, (4.*fine-coarse)/3.])


CASES = ({}, {'coupled': False}, {'shift': .2}, {'imag_shift': .15},
         {'shift': .15, 'imag_shift': .27}, {'coupled': False, 'shift': .15, 'imag_shift': .27})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    backend = 'gpu' if args.gpu else 'cpu'
    mc = checkpoint()
    dense = Determinants(mc)
    mol = mc.mol
    r = mol.intor_symmetric('int1e_r', comp=3)
    s = mol.intor_symmetric('int1e_ovlp')
    a = np.random.default_rng(17).normal(size=s.shape)
    operators = np.stack([*r, s, .5*(a+a.T)])
    changes = [dense.perturb(o) for o in operators]
    print('determinants', dense.b.shape[1], 'external states', len(dense.b))
    for options in CASES:
        pt = solve(mc, backend, **options)
        prop = pt.fixed_reference_properties()
        e2, state = dense.energy(**options, state=True)
        excited = np.array([[np.vdot(state, dense.sp.apply(i, j, state))
                             for j in range(mol.nao)] for i in range(mol.nao)])
        expectation = prop.make_rdm1(True, kind='expectation')
        discrepancy = np.max(abs(expectation - dense.mo @ excited @ dense.mo.T))
        deriv = prop.one_body(operators, ao_repr=True)
        estimates = []
        for step in (2.e-4, 1.e-4):
            estimates.append(np.array([(dense.energy(step, delta, **options)
                                        - dense.energy(-step, delta, **options))/(2.*step)
                                       for delta in changes]))
        estimates.append((4.*estimates[-1] - estimates[0])/3.)
        errors = abs(np.array(estimates)-deriv)
        print(options, 'energy', e2-pt.e_corr, 'expectation', discrepancy,
              'trace defect', prop.trace_defect, 'dipole', prop.dipole())
        print('max deviations (field xyz, overlap, random) by step',
              np.column_stack([errors[:, :3].max(axis=1), errors[:, 3:]]), flush=True)
        if not (discrepancy < 1.e-9 and abs(pt.e_corr-e2) < 1.e-10
                and np.max(errors[-1]) < 5.e-8):
            raise ArithmeticError('determinant check failed')


if __name__ == '__main__':
    main()
