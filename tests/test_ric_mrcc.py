"""RIC-MRCCSD against operator matrices in the full Fock space.

The matrices never use a Wick expansion. Coefficients of a normal-ordered
operator are traces of nested commutators with single ladder operators.
Terms without cumulants are traces over a Gaussian state with the same
one-particle density.
"""
import json
from functools import lru_cache

import numpy as np
import pytest
from pyscf import ao2mo, cc, gto, mcscf, scf
from scipy import sparse

from electrolites import ric_mrcc
from electrolites.ric_mrcc import ric_mrccsd


@lru_cache(maxsize=2)
def ladder(n):
    """Annihilators of n modes, mode 0 is the most significant bit."""
    z, a, one = sparse.diags([1., -1.]), sparse.csr_matrix([[0., 1.], [0., 0.]]), sparse.eye(2)
    out = []
    for i in range(n):
        m = sparse.eye(1)
        for j in range(n):
            m = sparse.kron(m, z if j < i else a if j == i else one, 'csr')
        out.append(m.tocsr())
    return out


def comm(a, b, sign=-1):
    return a @ b + sign * (b @ a)


class Fock:
    """A random spin-free Hamiltonian with a multiplet-averaged CAS state."""

    def __init__(self, n, nc, no, nelec, seed):
        rng = np.random.default_rng(seed)
        self.n, self.nc, self.no = n, nc, no
        self.a = ladder(2 * n)
        h = .1 * rng.normal(size=(n, n)) + np.diag(np.arange(n) - 1.5 * (np.arange(n) < nc))
        g = .15 * rng.normal(size=(n,) * 4)
        for p in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
            g = g + g.transpose(p)
        self.h, self.w = h + h.T, g.transpose(0, 2, 1, 3)
        self.H = self.one(self.h) + self.two(self.w)
        number = [(x.T @ x).diagonal() for x in self.a]
        keep = np.isclose(sum(number), nelec)
        for i, x in enumerate(number):
            if i < 2 * nc or i >= 2 * no:
                keep &= np.isclose(x, i < 2 * nc)
        keep = np.flatnonzero(keep)
        e, u = np.linalg.eigh(self.H[keep][:, keep].toarray())
        u = u[:, e < e[0] + 1e-8]
        self.multiplicity = u.shape[1]
        self.psi = np.zeros((self.H.shape[0], u.shape[1]))
        self.psi[keep] = u / np.sqrt(u.shape[1])
        self.rho = self.psi @ self.psi.T
        self.e0 = np.sum(self.psi * (self.H @ self.psi))
        act = range(nc, no)
        self.dms = [self.spin_free(k, act) for k in (1, 2, 3)]
        # Gaussian state with the same one-particle density
        occ, v = np.linalg.eigh(.5 * self.dms[0])
        self.gauss = np.eye(self.H.shape[0])
        for i in range(2 * n):
            p, s = divmod(i, 2)
            if nc <= p < no:
                c = sum(v[q - nc, p - nc] * self.a[2 * q + s] for q in act)
                x = occ[p - nc]
            else:
                c, x = self.a[i], float(p < nc)
            m = (c.T @ c).toarray()
            self.gauss = self.gauss @ (x * m + (1 - x) * (np.eye(len(m)) - m))

    def one(self, h):
        out = sparse.csr_matrix(self.a[0].shape)
        for p, q in zip(*np.nonzero(h)):
            for s in (0, 1):
                out = out + h[p, q] * (self.a[2 * p + s].T @ self.a[2 * q + s])
        return out

    def two(self, w):
        out = sparse.csr_matrix(self.a[0].shape)
        pair = {(r, s): self.a[s] @ self.a[r] for r in range(2 * self.n)
                for s in range(2 * self.n)}
        for p, q, r, s in zip(*np.nonzero(w)):
            for x in (0, 1):
                for y in (0, 1):
                    out = out + .5 * w[p, q, r, s] * (pair[2 * p + x, 2 * q + y].T
                                                      @ pair[2 * r + x, 2 * s + y])
        return out

    def spin_free(self, k, act):
        """<E_I,J> from the vectors a_In .. a_I1 |psi>."""
        m = len(act)
        out = np.zeros((m,) * (2 * k))
        if not m:
            return out
        for spins in np.ndindex((2,) * k):
            vec = np.array([self.string(tuple(2 * (self.nc + p) + s for p, s in zip(idx, spins)))
                            for idx in np.ndindex((m,) * k)])
            out += np.einsum('ixm,jxm->ij', vec, vec).reshape(out.shape)
        return out

    def string(self, modes):
        v = self.psi
        for i in modes:
            v = self.a[i] @ v
        return v

    def coefficients(self, op, rho):
        """One- and opposite-spin two-body normal-ordered coefficients."""
        n, a = self.n, self.a
        one, two = np.zeros((n, n)), np.zeros((n,) * 4)
        for p in range(n):
            x = comm(a[2 * p], op)
            for q in range(n):
                one[p, q] = trace(comm(x, a[2 * q].T, 1), rho)
                y = comm(a[2 * q + 1], x, 1)
                for r in range(n):
                    z = comm(y, a[2 * r].T)
                    for s in range(n):
                        two[p, q, r, s] = trace(comm(z, a[2 * s + 1].T, 1), rho)
        return one, two

    def amplitude(self, t1, t2):
        """The normal-ordered T, up to a constant."""
        bare = self.two(t2)
        shift = np.zeros_like(t1)
        for p in range(self.n):
            x = comm(self.a[2 * p], bare)
            for q in range(self.n):
                shift[p, q] = trace(comm(x, self.a[2 * q].T, 1), self.gauss)
        return self.one(t1 - shift) + bare


def trace(op, rho):
    op = op.tocoo()
    return np.sum(op.data * rho[op.col, op.row])


def equations(model):
    nc, no, n = model.nc, model.no, model.n
    d, l2, l3 = ric_mrcc.cumulants(*model.dms)
    density = np.diag(np.where(np.arange(n) < nc, 1., 0.))
    density[nc:no, nc:no] = d
    f = (model.h + 2 * np.einsum('piqj,ij->pq', model.w, density)
         - np.einsum('pijq,ij->pq', model.w, density))
    return ric_mrcc._Equations(f, model.w, density, l2, l3, nc, no)


def amplitudes(eqs, seed=5):
    rng = np.random.default_rng(seed)
    t1, t2 = rng.normal(size=(eqs.n,) * 2), rng.normal(size=(eqs.n,) * 4)
    return .1 * t1 * eqs.mask1, .05 * (t2 + t2.transpose(1, 0, 3, 2)) * eqs.mask2


# n, nc, no, electrons, seed. The second and third have doublet references,
# the third without virtual orbitals and the last one without active ones.
CASES = [(4, 1, 3, 4, 2), (4, 0, 3, 3, 1), (4, 1, 4, 5, 3), (4, 2, 2, 4, 1)]


@pytest.mark.parametrize('case', CASES)
def test_operator_matrices(case):
    """All residual and energy terms for arbitrary amplitudes."""
    model = Fock(*case)
    eqs = equations(model)
    t1, t2 = amplitudes(eqs)
    ops = eqs._operands(t1, t2)
    zero = np.zeros_like(t1)
    T, E, A, B, R = (model.amplitude(x, y) for x, y in (
        (t1, t2), (ops['E', 1], ops['E', 2]), (ops['A', 1], ops['A', 2]),
        (zero, ops['B', 2]), (t1, ops['R', 2])))
    H = model.H

    def nest(x, y):
        return comm(comm(H, x), y)

    linear = comm(H, T)
    one, two = model.coefficients(H + linear, model.rho)
    r1, r2 = eqs.residual(t1, t2, ('linear',))
    assert abs(r1 - one * eqs.mask1).max() < 1e-11
    assert abs(r2 - two * eqs.mask2).max() < 1e-11
    q1, q2 = eqs.residual(t1, t2)
    one, two = model.coefficients(.5 * nest(E, E) + .5 * nest(E, A) + .5 * nest(A, E),
                                  model.gauss)
    assert abs(q1 - r1 - one * eqs.mask1).max() < 1e-11
    assert abs(q2 - r2 - two * eqs.mask2).max() < 1e-11
    e1, e2 = eqs.energy(t1, t2)
    assert abs(e1 - trace(linear, model.rho)) < 1e-11
    # Exact apart from the product of two B, the only one with a four-body cumulant.
    quad = .5 * (nest(R, R) + nest(R, B) + nest(B, R))
    assert abs(e2 - trace(quad, model.rho)) < 1e-11


def casci(atom, basis, ncas, nelecas, spin=0, **keys):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0, **keys)
    mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), ncas, nelecas)
    mc.fcisolver.conv_tol = 1e-13
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.kernel()
    return mc


CH2 = 'C 0 0 0; H 0.98 0 0.5; H -0.98 0 0.5'


def test_quadratic_ccd_without_active_space():
    """CCSD equations of PySCF at T1 = 0, where the commutators end at second order."""
    mol = gto.M(atom='O 0 0 0; H 0.8 0 0.6; H -0.8 0 0.6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    n, no = mf.mo_coeff.shape[1], mol.nelectron // 2
    w = ao2mo.full(mol, mf.mo_coeff, compact=False).reshape((n,) * 4).transpose(0, 2, 1, 3)
    density = np.diag((np.arange(n) < no) * 1.)
    empty = [np.zeros((0,) * k) for k in (4, 6)]
    fock = mf.mo_coeff.T @ mf.get_fock() @ mf.mo_coeff
    eqs = ric_mrcc._Equations(fock, w, density, *empty, no, no)
    _, t2 = amplitudes(eqs)
    small = t2[no:, no:, :no, :no].transpose(2, 3, 0, 1)
    solver = cc.RCCSD(mf)
    eris = solver.ao2mo()
    t1 = np.zeros((no, n - no))
    new1, new2 = solver.update_amps(t1, small, eris)
    r1, r2 = eqs.residual(np.zeros((n, n)), t2)
    e = mf.mo_energy
    d1 = e[:no, None] - e[None, no:]
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    assert abs(r1[no:, :no].T / d1 - new1).max() < 1e-10
    assert abs(r2[no:, no:, :no, :no].transpose(2, 3, 0, 1) / d2 + small - new2).max() < 1e-10
    assert abs(sum(eqs.energy(np.zeros((n, n)), t2)) - solver.energy(t1, small, eris)) < 1e-10


@pytest.mark.parametrize('spin, ncas', [(0, 2), (2, 2), (2, 4)])
def test_orbital_rotations_and_fixed_point(spin, ncas):
    """Rotations within the inactive, active and virtual orbitals."""
    mc = casci(CH2, 'sto-3g', ncas, ncas, spin)
    ref = ric_mrccsd(mc, conv_tol=1e-10)
    assert ref.converged
    rng = np.random.default_rng(3)
    mo, nc = mc.mo_coeff.copy(), mc.ncore
    for x in (slice(0, nc), slice(nc, nc + ncas), slice(nc + ncas, None)):
        mo[:, x] = mo[:, x] @ np.linalg.qr(rng.normal(size=(mo[:, x].shape[1],) * 2))[0]
    mc.kernel(mo)
    assert abs(ric_mrccsd(mc, conv_tol=1e-10).e_tot - ref.e_tot) < 1e-9


def test_flow_parameter():
    """s = 0 is the CAS energy, and the slope there follows from T = s [H,H0]."""
    mc = casci(CH2, 'sto-3g', 2, 2)
    zero = ric_mrccsd(mc, s=0)
    assert zero.converged and abs(zero.e_tot - mc.e_tot) < 1e-10
    values = [ric_mrccsd(mc, s=s, conv_tol=1e-13).e_corr / s for s in (1e-5, 2e-5)]
    slope = ric_mrccsd(mc, s=1e-7, conv_tol=1e-16).e_linear / 1e-7
    assert abs(2 * values[0] - values[1] - slope) < 1e-5 * abs(slope)
    assert 0 > ric_mrccsd(mc, s=.1).e_corr > ric_mrccsd(mc, s=2.).e_corr


def test_size_consistency():
    """Two distant LiH with different bond lengths, CAS(2,2) x CAS(2,2), and He atoms."""
    def build(atom):
        mc = casci(atom, 'sto-3g', 2, 2)
        return mc, ric_mrccsd(mc, conv_tol=1e-10).e_tot

    def joined(parts, atom, ncas):
        """The product of the separate orbital sets."""
        mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
        sizes = [m.shape[0] for m, _, _ in parts]
        blocks = [[], [], []]
        for i, (mo, nc, na) in enumerate(parts):
            full = np.zeros((sum(sizes), mo.shape[1]))
            full[sum(sizes[:i]):sum(sizes[:i + 1])] = mo
            for k, x in enumerate((full[:, :nc], full[:, nc:nc + na], full[:, nc + na:])):
                blocks[k].append(x)
        mc = mcscf.CASCI(scf.RHF(mol), ncas, ncas)
        mc.fix_spin_(ss=0)
        mc.fcisolver.conv_tol = 1e-13
        mc.kernel(np.hstack(sum(blocks, [])))
        return ric_mrccsd(mc, conv_tol=1e-10).e_tot

    a, ea = build('Li 0 0 0; H 0 0 1.6')
    b, eb = build('Li 0 0 0; H 0 0 2.6')
    pair = joined([(a.mo_coeff, 1, 2), (b.mo_coeff, 1, 2)],
                  'Li 0 0 0; H 0 0 1.6; Li 9000 0 0; H 9000 0 2.6', 4)
    assert abs(pair - ea - eb) < 1e-9
    # inactive correlation of H2 molecules adds up
    h2 = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.8', basis='sto-3g', verbose=0)).run().mo_coeff
    one = joined([(a.mo_coeff, 1, 2), (h2, 1, 0)],
                 'Li 0 0 0; H 0 0 1.6; H 9000 0 0; H 9000 0 0.8', 2)
    two = joined([(a.mo_coeff, 1, 2), (h2, 1, 0), (h2, 1, 0)],
                 'Li 0 0 0; H 0 0 1.6; H 9000 0 0; H 9000 0 0.8; H 0 9000 0; H 0 9000 0.8', 2)
    assert abs(two - 2 * one + ea) < 1e-9


def test_input():
    mc = casci(CH2, 'sto-3g', 2, 2)
    for keys in (dict(s=-1.), dict(s=np.inf), dict(root=1), dict(nfrozen=9), dict(conv_tol=0),
                 dict(max_cas=1), dict(backend='none')):
        with pytest.raises(ValueError):
            ric_mrccsd(mc, **keys)
    short = ric_mrccsd(mc, max_cycle=1)
    assert not short.converged and short.cycles == 1


@pytest.mark.parametrize('name', ['NH2 doublet CAS(3,3)', 'CH2 triplet CAS(2,2) DZ'])
def test_orca(name):
    """Stored ORCA 7.0.0 energies with open shells and a frozen core."""
    from benchmarks import ric_mrcc as bench
    case, = [x for x in json.loads(bench.DATA.read_text())['orca'] if x['name'] == name]
    calc = case['calculations'][0]
    r = ric_mrccsd(bench.reference(case), s=calc['s'], nfrozen=calc['nfrozen'])
    assert r.converged and abs(r.e_tot - calc['e_tot']) < 2e-9


def test_gpu():
    cupy = pytest.importorskip('cupy')
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip('needs a CUDA device')
    mc = casci(CH2, 'sto-3g', 2, 2, 2)
    assert abs(ric_mrccsd(mc, backend='gpu').e_tot - ric_mrccsd(mc).e_tot) < 1e-11
