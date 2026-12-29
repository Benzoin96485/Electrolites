"""Independent small-system projections and FCI limits for native CCSDTQ.

The test Hamiltonian is the unrestricted PySCF FCI action in the complete
spin sector, built from bare core and AO integrals. T is a sparse matrix
of products of single substitution operators. Neither action uses the
native CCSDTQ connection tables or its excitation-rank recurrences.
"""

import argparse
from math import comb

import numpy as np
from pyscf import ao2mo, df, scf
from pyscf.fci import cistring, direct_uhf
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, expm_multiply

from benchmarks.ccsdtq_orca import CASES, molecule, reference
from electrolites.ccsdtq import CCSDTQ


def _operators(n, o):
    """Products of single substitutions e_ai on all fixed-spin strings."""
    strings = cistring.make_strings(range(n), o)
    rank = np.array([int(d >> o).bit_count() for d in strings])
    dim = len(strings)
    links = cistring.gen_linkstr_index(range(n), o)
    single = {}
    for a in range(o, n):
        for i in range(o):
            cols, idx = np.where((links[:, :, 0] == a) & (links[:, :, 1] == i))
            _, _, rows, signs = links[cols, idx].T
            single[a, i] = sparse.csr_matrix((signs.astype(float), (rows, cols)), shape=(dim, dim))
    identity = sparse.eye(dim, format='csr')
    ops = {}
    for j, d in enumerate(strings):
        if rank[j] > 4:
            continue
        holes = [i for i in range(o) if not (d >> i) & 1]
        parts = [a for a in range(o, n) if (d >> a) & 1]
        v = identity
        for a, i in zip(parts, holes):
            v = single[a, i] @ v
        assert abs(v[j, 0]) == 1
        ops[j] = (v * v[j, 0]).tocoo()
    return rank, ops


class Reference:
    """Full CI matrix actions for small integer-core tests."""

    explicit_limit = 10000

    def __init__(self, mf, nf=0, *, auxbasis=None):
        u = mf if mf.istype('UHF') else mf.to_uhf()
        c = np.asarray(u.mo_coeff)
        core, active = c[:, :, :nf], c[:, :, nf:]
        n = self.n = active.shape[-1]
        no = self.nelec = tuple(x - nf for x in u.mol.nelec)
        dim = comb(n, no[0]) * comb(n, no[1])
        if dim > 250000:
            raise ValueError('use at most 250000 determinants for this independent check')
        fock = u.get_fock(dm=u.make_rdm1())
        if auxbasis is None:
            density = core @ core.transpose(0, 2, 1)
            h = u.get_hcore()
            potential = u.get_veff(dm=density)
            self.ecore = u.mol.energy_nuc() + np.einsum('sij,sji->', density, h + 0.5 * potential)
            one = h + potential
            ao = u.mol.intor('int2e', aosym='s1')
        else:
            # Construct the effective bare one-body term that gives
            # the supplied Fock matrix with fitted two-body integrals.
            if auxbasis == 'auto':
                auxbasis = df.make_auxbasis(u.mol, mp2fit=True)
            fit = df.DF(u.mol, auxbasis=auxbasis)
            ao = ao2mo.restore(1, fit.get_eri(), u.mol.nao)
            density = np.array([x[:, :o] @ x[:, :o].T for x, o in zip(active, no)])
            v = np.einsum('ijkl,kl->ij', ao, density.sum(axis=0))
            potential = v - np.einsum('iklj,skl->sij', ao, density)
            one = fock - potential
            self.ecore = mf.e_tot - np.einsum('sij,sji->', density, one + 0.5 * potential)
        self.h = active.transpose(0, 2, 1) @ one @ active
        self.eri = tuple(
            np.einsum('ijkl,ip,jq,kr,ls->pqrs', ao, a, a, b, b, optimize=True)
            for a, b in ((active[0], active[0]), (active[0], active[1]), (active[1], active[1]))
        )
        self.operator = direct_uhf.absorb_h1e(self.h, self.eri, n, no, 0.5)
        self.ref = np.zeros(dim)
        self.ref[0] = 1.0
        self.energy = float(self.action(self.ref)[0])
        self.e_hf = self.energy + self.ecore
        np.testing.assert_allclose(self.e_hf, mf.e_tot, atol=5e-11, rtol=0)
        self.mol = mf.mol
        self.fock = active.transpose(0, 2, 1) @ fock @ active
        self._substitutions()

    def action(self, c):
        return np.asarray(direct_uhf.contract_2e(self.operator, c, self.n, self.nelec)).ravel()

    def _substitutions(self):
        (ra, a), (rb, b) = (_operators(self.n, o) for o in self.nelec)
        self.rank = (ra[:, None] + rb).ravel()
        self.shape = (len(ra), len(rb))
        self.ops = a, b
        indices = [0]
        for rank in range(1, 5):
            for k in range(rank, -1, -1):
                ia = np.flatnonzero(ra == k)
                ib = np.flatnonzero(rb == rank - k)
                indices.extend((ia[:, None] * len(rb) + ib).ravel())
        self.indices = np.asarray(indices)

    def cluster(self, t):
        # Group T = sum_i A_i (x) B_i, where B_i is the linear combination
        # of beta substitutions for one fixed alpha substitution A_i.
        a, b = self.ops
        amps = np.zeros(self.shape)
        amps.flat[self.indices[1:]] = t
        terms = []
        for i, x in a.items():
            js = np.flatnonzero(amps[i])
            if len(js):
                values = np.concatenate([amps[i, j] * b[j].data for j in js])
                rows = np.concatenate([b[j].row for j in js])
                cols = np.concatenate([b[j].col for j in js])
                y = sparse.csr_matrix((values, (rows, cols)), shape=b[0].shape)
                terms.append((x, y))
        shape = (len(self.ref),) * 2
        if len(self.ref) <= self.explicit_limit:
            matrix = sparse.csr_matrix(shape)
            for x, y in terms:
                matrix += sparse.kron(x, y, format='csr')
        else:
            # Use the full spin sector even for 6-31G, avoiding a matrix
            # with 95 million nonzeros for water. Each A_i is a signed
            # partial permutation, so its target rows are distinct.
            def action(vec):
                src = vec.reshape(self.shape)
                dst = np.zeros_like(src)
                for x, y in terms:
                    dst[x.row] += x.data[:, None] * (y @ src[x.col].T).T
                return dst.ravel()

            matrix = LinearOperator(shape, matvec=action, dtype=float)
        np.testing.assert_array_equal((matrix @ self.ref)[self.indices[1:]], t)
        return matrix

    def _exp(self, op, v):
        if sparse.issparse(op):
            return expm_multiply(op, v)
        # Pure excitations are nilpotent. Sum the finite Taylor series
        # over powers of T on the entire CI space, including ranks 7 and 8.
        result = v.copy()
        for n in range(1, self.rank.max() + 1):
            v = (op @ v) / n
            result += v
        return result

    def project(self, t, *, cut=None):
        """Evaluate the entire transformed ket before any final projection."""
        matrix = self.cluster(t)
        c = self._exp(matrix, self.ref)
        if cut is not None:
            c[self.rank > cut] = 0.0
        y = self.action(c) - self.energy * c
        f = self._exp(-matrix, y)
        return f[self.indices], np.linalg.norm(f[self.rank > 4])

    def series(self, order, terms=8):
        """Solve in powers of the fluctuation potential at diagonal Fock.

        order=3 or 4 gives a truncated cluster. None gives the unrestricted
        Rayleigh-Schroedinger recurrence for the full CI coefficients.
        """

        def diagonal(f, nocc):
            return np.array(
                [
                    sum(f[i, i] for i in range(self.n) if d >> i & 1)
                    for d in cistring.make_strings(range(self.n), nocc)
                ]
            )

        a, b = (diagonal(f, o) for f, o in zip(self.fock, self.nelec))
        gap = (a[:, None] + b).ravel() - a[0] - b[0]
        gap[0] = 0.0
        e = np.zeros(terms + 1)
        c = [self.ref]
        ops = [None]
        for n in range(1, terms + 1):
            # P_n = [lambda^(n-1)] V C - sum_{k=1..n-1} E_k C_{n-k}.
            p = self.action(c[-1]) - (self.energy + gap) * c[-1]
            for k in range(1, n):
                p -= e[k] * c[n - k]
            e[n] = p[0]
            target = np.zeros_like(p)
            target[1:] = -p[1:] / gap[1:]
            if order is None:
                c.append(target)
                continue
            # C_n = T^[n]|0> + disconnected products at known orders.
            disconnected = np.zeros_like(p)
            for k in range(1, n):
                disconnected += (k / n) * (ops[k] @ c[n - k])
            connected = target - disconnected
            connected[self.rank > order] = 0.0
            ops.append(self.cluster(connected[self.indices[1:]]))
            c.append(disconnected + connected)
        return e

    def fci(self, coupling=1.0):
        """Independent lowest eigenvalue for F + coupling * (H-F)."""
        f = direct_uhf.FCISolver(self.mol)
        f.max_cycle, f.conv_tol, f.conv_tol_residual = 180, 1e-14, 1e-10
        f.pspace_size, f.lindep = 1024, 1e-24
        f0 = sum(h[:o, :o].trace() for h, o in zip(self.fock, self.nelec))
        h = coupling * self.h + (1 - coupling) * self.fock
        eri = tuple(coupling * v for v in self.eri)
        ecore = coupling * self.ecore + (1 - coupling) * (self.e_hf - f0)
        e, c = f.kernel(h, eri, self.n, self.nelec, ecore=ecore)
        op = direct_uhf.absorb_h1e(h, eri, self.n, self.nelec, 0.5)
        defect = direct_uhf.contract_2e(op, c, self.n, self.nelec) + (ecore - e) * c
        if not f.converged or np.linalg.norm(defect) > 1e-9:
            raise RuntimeError('reference full CI did not converge')
        return e


def check(name, rohf=False, auxbasis=None):
    nf = CASES[name][3]
    if rohf:
        mf = scf.ROHF(molecule(name)).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)
    else:
        mf = reference(name)
    calc = CCSDTQ(mf, nf, auxbasis=auxbasis)
    calc.newton_after = 0
    calc.conv_tol, calc.conv_tol_residual = 1e-13, 1e-12
    calc.run()
    if not calc.converged:
        raise RuntimeError('CCSDTQ did not converge')
    ref = Reference(mf, nf, auxbasis=auxbasis)
    if rohf:
        norms = [np.max(abs(f[:o, o:])) for f, o in zip(ref.fock, ref.nelec)]
        print(f'{name:11s} max |F_ov| (alpha, beta) {norms[0]:.6e}, {norms[1]:.6e}')
    t = calc.amplitudes
    f, high = ref.project(t)
    fci = ref.fci()
    diff = f.copy()
    diff[0] -= calc.e_corr
    noise = np.random.default_rng(241).normal(scale=0.008, size=len(t))
    g, _ = ref.project(t + noise)
    e, r = calc.residual(t + noise)
    err = max(abs(e - g[0]), np.max(abs(r - g[1:])))
    print(
        f'{name:11s} {calc.e_tot:.12f} {fci:.12f} {calc.e_tot-fci:+.4e} '
        f'{np.linalg.norm(diff):.3e} {high:.3e} {err:.3e}',
        flush=True,
    )
    if max(np.linalg.norm(diff), err) > 2e-10:
        raise RuntimeError(f'independent determinant projection failed for {name}')


def orders():
    from electrolites.cc_triples import IterativeCC

    mf = reference('h6')
    ref = Reference(mf)
    triple, quadruple, exact = (ref.series(k) for k in (3, 4, None))
    print('n    CCSDT - CCSDTQ       CCSDTQ - FCI')
    for n in range(1, len(exact)):
        print(n, f'{triple[n]-quadruple[n]:+.12e}', f'{quadruple[n]-exact[n]:+.12e}')
    triples = IterativeCC(mf, 'ccsdt')
    triples.conv_tol, triples.conv_tol_normt, triples.max_cycle = 1e-13, 1e-10, 250
    factors = triples.build()
    print('lambda  CCSDT - CCSDTQ       CCSDTQ - FCI')
    for lam in [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15]:
        q = CCSDTQ(mf, coupling=lam)
        q.newton_after = 0
        q.conv_tol, q.conv_tol_residual = 1e-14, 1e-13
        q.run()
        triples.factors = factors.scaled(lam)
        triples.run()
        assert q.converged and triples.converged
        print(lam, triples.e_tot - q.e_tot, q.e_tot - ref.fci(lam), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orders', action='store_true')
    p.add_argument('--rohf', action='store_true', help='use high-spin ROHF for open shells')
    p.add_argument('--fit', help='compare on a fitted normal-ordered interaction')
    p.add_argument('--cases', nargs='+', choices=CASES)
    a = p.parse_args()
    if a.orders:
        if a.fit or a.rohf:
            p.error('--orders uses a fixed conventional RHF reference')
        orders()
        return
    print('case            E(CCSDTQ)          E(FCI)    Q-FCI     projected   above-Q   random max')
    default = [
        k for k, params in CASES.items() if params[-1] == 'sto-3g' and (not a.rohf or params[2])
    ]
    for k in a.cases or default:
        if a.rohf and not CASES[k][2]:
            p.error('use --rohf with open-shell cases')
        check(k, a.rohf, a.fit)


if __name__ == '__main__':
    main()
