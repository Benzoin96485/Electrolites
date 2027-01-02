"""Independent full-determinant RI controls for FIC-MRCI and related methods.

Run python -m benchmarks.fic_mrci_ri [--case beh2] [--gpu]. The control
keeps the frozen electrons explicitly in every determinant and uses
a dense generalized eigenproblem, independently of the iterative solver.
"""
import argparse

import numpy as np
from pyscf import df, fci
from scipy.linalg import eigh

from benchmarks.caspt2k_ri import four_index, molecule
from electrolites import mrpt2_ref as det
from electrolites.fic_mrci import fic_ddci3, fic_mrci

CASES = {
    'beh2': dict(nfrozen=1),
    'beh2-casscf': dict(nfrozen=0),
    'ch2': dict(nfrozen=1),
    'nh2': dict(nfrozen=1),
    'water': dict(nfrozen=1, root=1),
}
METHODS = ('mrci', 'ddci3', 'cepa0', 'acpf', 'aqcc')


def _basis(mc, root, nfrozen, thresh):
    ci = mc.ci[root] if isinstance(mc.ci, (list, tuple)) else mc.ci
    n = mc.mo_coeff.shape[1]
    c, ne = det.embed_ci(ci, mc.ncore, mc.ncas, mc.nelecas, n)
    sp = det.FullSpace(n, ne)
    ops = det.class_operators(mc.ncore-nfrozen, mc.ncas, n-mc.ncore-mc.ncas)
    vectors = [c.ravel()]
    dims = dict.fromkeys(det.CLASSES, 0)
    for k, pairs in ops.items():
        if not pairs:
            continue
        raw = np.stack([sp.apply(p+nfrozen, q+nfrozen, sp.apply(r+nfrozen, s+nfrozen, c))
                        for (p, q), (r, s) in pairs])
        _, sigma, vt = np.linalg.svd(raw.reshape(len(raw), -1), full_matrices=False)
        selected = vt[sigma*sigma > thresh]
        dims[k] = len(selected)
        vectors.extend(selected)
    x = np.asarray(vectors)
    np.testing.assert_allclose(x @ x.T, np.eye(len(x)), atol=1.e-10, rtol=0.)
    return sp, x, dims


def _solve(h, factor, target):
    """Stationary quotient on the complete contracted space."""
    m = h-h[0, 0]*np.eye(len(h))
    if factor == 0.:
        x = np.linalg.solve(m[1:, 1:], -m[1:, 0])
        return m[0, 1:] @ x, np.r_[1., x]
    metric = np.diag(np.r_[1., np.full(len(m)-1, factor)])
    w, u = eigh(m, metric)
    weights = u[0]**2/(u*u).sum(0)
    k = 0 if target == 'lowest' else int(np.argmax(weights))
    if weights[k] < 1.e-12:
        raise ArithmeticError('uncoupled lowest state in the dense comparison')
    return w[k], u[:, k]/u[0, k]


class Control:
    def __init__(self, mc, *, root=0, nfrozen=0, thresh=1.e-6):
        self.mc = mc
        self.opts = dict(root=root, nfrozen=nfrozen, thresh=thresh)
        sp, basis, self.dims = _basis(mc, root, nfrozen, thresh)
        self.sp, self.basis = sp, basis
        mol, mo = mc.mol, mc.mo_coeff
        n = mol.nelectron-2*nfrozen
        self.factors = dict(mrci=1., ddci3=1., cepa0=0., acpf=2./n, aqcc=(4.*n-6.)/(n*(n-1)))
        aux = mc.with_df.auxmol
        b = df.incore.aux_e2(mol, aux).transpose(2, 0, 1)
        v = aux.intor('int2c2e', hermi=1)
        g = four_index(mo.T @ b @ mo, v, mc.with_df.get_naoaux())
        x = basis.reshape(-1, sp.na, sp.nb)
        self.h = basis @ sp.apply_2e(mo.T @ mc.get_hcore() @ mo, g, x).reshape(basis.shape).T
        self.e0 = self.h[0, 0]+mc.energy_nuc()
        np.testing.assert_allclose(self.e0, np.atleast_1d(mc.e_tot)[root], atol=1.e-10, rtol=0.)
        rng = np.random.default_rng(23)
        op = rng.normal(size=(mol.nao, mol.nao))
        self.op = (op+op.T)/10.
        self.field = basis @ sp.apply_1e(mo.T @ self.op @ mo, x).reshape(basis.shape).T

    def dense(self, method, target='reference'):
        factor = self.factors[method]
        size = len(self.basis)-(self.dims['H'] if method == 'ddci3' else 0)
        h, op = self.h[:size, :size], self.field[:size, :size]
        corr, a = _solve(h, factor, target)
        weight = 1./(a @ a)
        sp = self.sp

        def density(y):
            return fci.direct_spin1.make_rdm1(y.reshape(sp.na, sp.nb), sp.norb, sp.nelec)

        # The functional includes the reference energy subtraction in all
        # external directions. Differentiate the generalized quotient.
        norm = a[1:] @ a[1:]
        d = density(a @ self.basis[:size]) - (1.-factor)*norm*density(self.basis[0])
        mo = self.mc.mo_coeff
        dm = mo @ d @ mo.T / (1.+factor*norm)

        def energy(t):
            matrix = h+t*op
            return matrix[0, 0]+_solve(matrix, factor, target)[0]

        def fd(t):
            return (energy(t)-energy(-t))/(2.*t)

        slope = (4.*fd(.0001)-fd(.0002))/3.
        return corr, weight, dm, slope

    def check(self, method, backend='cpu', target='reference'):
        mc = self.mc
        args = dict(self.opts, backend=backend, target=target, conv_tol=1.e-9,
                    max_cycle=150, density_fit=mc.with_df)
        r = fic_ddci3(mc, **args) if method == 'ddci3' else fic_mrci(mc, method, **args)
        dims = dict(self.dims, H=0) if method == 'ddci3' else self.dims
        if not r.converged or r.residual > 1.e-8 or r.class_dimensions != dims:
            raise ArithmeticError(f'inconsistent solution or rank {r} vs {dims}')
        e, c0, dm, slope = self.dense(method, target)
        actual = r.make_rdm1(ao_repr=True)
        errors = dict(energy=abs(r.e_ref-self.e0), correlation=abs(r.e_corr-e),
                      weight=abs(r.c0-c0), density=abs(actual-dm).max(),
                      field=abs(np.sum(actual*self.op)-slope))
        if method == 'mrci':
            errors['davidson'] = abs(r.e_davidson-(1.-c0)*e)
        return r, np.array(list(errors.values()))


def run(name, backend):
    c = Control(molecule(name), **CASES[name])
    print(name, c.dims, flush=True)
    for method in METHODS:
        r, err = c.check(method, backend)
        print(name, method, 'energy', r.e_tot, 'weight', r.c0, 'errors', err, flush=True)
        if not np.all(err < 1.e-7) or max(err[:2]) > 1.e-9:
            raise ArithmeticError(f'{name} {method} comparison failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, 'gpu' if args.gpu else 'cpu')
