"""Independent FCI checks of the complete second-order spin-orbit matrix."""
from math import comb

import numpy as np
from pyscf import ao2mo, fci
from pyscf.data import nist
from scipy.sparse import csr_matrix

CM = nist.HARTREE2WAVENUMBER


class Multiplet:
    """All fixed-N determinants, with one common spatial basis and spin ladders."""

    def __init__(self, mf):
        mol = mf.mol
        n, ne = mol.nao, mol.nelectron
        self.spin = s = .5*mol.spin
        if comb(2*n, ne) > 5000:
            raise ValueError('at most 5000 determinants in this benchmark')
        self.c = c = mf.mo_coeff[0]
        h = c.T @ mf.get_hcore() @ c
        eri = ao2mo.kernel(mol, c)
        det, blocks = [], []
        for a in range(min(ne, n), max(0, ne-n)-1, -1):
            b = ne-a
            start = len(det)
            det.extend(int(i)+(int(j) << n) for i in fci.cistring.make_strings(range(n), a)
                       for j in fci.cistring.make_strings(range(n), b))
            ids, mat = fci.direct_spin1.pspace(h, eri, n, (a, b), np=len(det)-start)
            if not np.array_equal(ids, np.arange(len(mat))):
                raise RuntimeError('unexpected pspace ordering')
            ev, u = np.linalg.eigh(mat)
            block = slice(start, len(det))
            blocks.append((block, ev, u))
            if a-b == mol.spin:
                self.energy = float(ev[0]+mf.energy_nuc())
                self.e0, origin = ev[0], (block, u[:, 0])
        self.blocks, self.det = blocks, det
        self.idx = {d: k for k, d in enumerate(det)}
        self.lower = self.operator(np.kron([[0, 0], [1, 0]], np.eye(n)))
        self.states = p = np.zeros((len(det), mol.spin+1))
        p[origin[0], 0] = origin[1]
        for i in range(mol.spin):
            p[:, i+1] = self.lower @ p[:, i]/np.sqrt((i+1)*(2*s-i))
        if np.linalg.norm(p.T @ p-np.eye(p.shape[1])) > 1.e-9:
            raise ValueError('target is not spin pure')
        ev = np.concatenate([x-self.e0 for _, x, _ in blocks])
        if np.count_nonzero(abs(ev) < 1.e-8) != mol.spin+1:
            raise ValueError('target multiplet is not isolated')
        self.gap = np.min(abs(ev[abs(ev) > 1.e-8]))

    def operator(self, h):
        """Lift a general one-electron spinor matrix by explicit fermionic signs."""
        row, col, val = [], [], []
        for k, d in enumerate(self.det):
            for j in range(len(h)):
                if not (d >> j) & 1:
                    continue
                m = d ^ (1 << j)
                sign = -1 if (m & ((1 << j)-1)).bit_count() % 2 else 1
                for i in range(len(h)):
                    if ((m >> i) & 1) or h[i, j] == 0.:
                        continue
                    row.append(self.idx[m | (1 << i)])
                    col.append(k)
                    val.append(h[i, j]*sign*(-1)**((m & ((1 << i)-1)).bit_count()))
        return csr_matrix((val, (row, col)), shape=(len(self.det),)*2, dtype=h.dtype)

    def perturbation(self, z):
        """The full complex spin-orbit Hamiltonian, not split by spin direction."""
        x, y, t = self.c.T @ z @ self.c
        v = .5j*np.block([[t, x-1j*y], [x+1j*y, -t]])
        if np.linalg.norm(v-v.conj().T) > 1.e-11:
            raise ValueError('require a Hermitian spin-orbit matrix')
        return self.operator(v)

    def effective(self, z):
        """P V Q (E0-H0)^(-1) Q V P in descending M_S order."""
        b = self.perturbation(z) @ self.states
        if np.linalg.norm(self.states.T @ b) > 1.e-11:
            raise ValueError('first-order SOC inside the multiplet')
        result = np.zeros((b.shape[1], b.shape[1]), dtype=complex)
        for block, ev, u in self.blocks:
            den = self.e0-ev
            mask = abs(den) > 1.e-8
            t = u[:, mask].T @ b[block]
            result += (t.conj().T/den[mask]) @ t
        return CM*result

    def spin_resolved(self, z):
        """Neese (2007) Eqs. 2–4 with and without the specified total-spin filters.

        Real transition amplitudes omit the common i. The opposite spherical
        components are minus each other's adjoint for nonzero shifts.
        """
        s = self.spin
        z = self.c.T @ z @ self.c
        terms = [
            (0, np.diag([.5, -.5]), 1./s**2),
            (-1, np.array([[0., 0.], [1., 0.]])/np.sqrt(2.), -1./(s*(2*s-1))),
            (1, np.array([[0., -1.], [0., 0.]])/np.sqrt(2.), -1./((s+1)*(2*s+1))),
        ]
        full, filtered = np.zeros((2, 3, 3))
        for m, sigma, coeff in terms:
            b = np.column_stack([self.operator(np.kron(sigma, a)) @ self.states[:, 0]
                                for a in z])
            # At M'=S+m, only S' from M' to S+1 can occur. Keep S'=M'
            # via a polynomial in S^2. No spin assignment of mixed degenerate
            # eigenvectors of the Hamiltonian is required.
            target = s+m
            c = b.copy()
            for other in np.arange(target+1, s+1.5):
                ss = target*(target+1)
                tt = other*(other+1)
                c += (self.lower @ (self.lower.T @ c))/(ss-tt)
            if np.linalg.norm(self.lower.T @ c) > 1.e-10:
                raise RuntimeError('failed to isolate the highest weight')
            for block, ev, u in self.blocks:
                den = self.e0-ev
                use = abs(den) > 1.e-8
                for out, source in ((full, b), (filtered, c)):
                    t = u[:, use].T @ source[block]
                    out += coeff*((t.T/den[use]) @ t)
        return tuple(CM*(a-np.eye(3)*np.trace(a)/3) for a in (filtered, full))

    def fields(self, z, step):
        """Re-diagonalize H±step V, then polar-project the tracked cluster onto P."""
        if len(self.det) > 200:
            raise ValueError('limit finite-field FCI to 200 determinants')
        h = np.zeros((len(self.det),)*2)
        for block, ev, u in self.blocks:
            h[block, block] = (u*(ev-self.e0)) @ u.T
        v = self.perturbation(z).toarray()
        result = np.zeros((self.states.shape[1],)*2, dtype=complex)
        weight = 1.
        for a in (1., -1.):
            e, u = np.linalg.eigh(h+a*step*v)
            coeff = self.states.T @ u
            scores = np.sum(abs(coeff)**2, axis=0)
            ids = np.argsort(scores)[-len(result):]
            x, sv, yh = np.linalg.svd(coeff[:, ids])
            weight = min(weight, sv[-1]**2)
            w = x @ yh
            result += (w*e[ids]) @ w.conj().T
        if weight < .99:
            raise RuntimeError('lost FCI multiplet under perturbation')
        return CM*result/(2*step**2), weight


def field_hessians(mf, z, step, relaxed):
    """Displaced stationary CCSD controls for the four-orbital H4 triplet."""
    from benchmarks._cc_transverse_fields import Determinants, _strings
    n = mf.mol.nao
    if n != 4 or mf.mol.nelec != (3, 1):
        raise ValueError('the CC check requires four orbitals and three alpha, one beta')
    cc = Determinants(mf)
    cc.hf_norm = cc.cc_norm = cc.jump = 0.
    cc.overlap = 1.
    _, e = _strings(2*n, n)
    # Independent determinant-space matrices of i z sigma_z/2 and i z sigma_y/2.
    c = np.zeros((2, n, 2*n))
    c[0][:, [0, 1, 2, 4]] = mf.mo_coeff[0]
    c[1][:, [3, 5, 6, 7]] = mf.mo_coeff[1]
    ab = c[0].T @ z @ c[1]
    parallel = .5j*np.einsum('kpq,pqij->kij', c[0].T @ z @ c[0]-c[1].T @ z @ c[1], e)
    trans = .5*np.einsum('kpq,pqij->kij', ab+ab.transpose(0, 2, 1), e)
    ms = np.where(cc.ms == 1.)[0]
    origin = cc.energy(cc.h, relaxed, anchor=True)

    def curve(x):
        # At fixed M=1 no higher excitation exists in this space. The
        # longitudinal complex-field problem is exact by diagonalization.
        a, b = x @ parallel.reshape(3, -1), x @ trans.reshape(3, -1)
        ea = np.linalg.eigvalsh((cc.h+a.reshape(cc.h.shape))[np.ix_(ms, ms)])[0]
        eb = cc.energy(cc.h+b.reshape(cc.h.shape), relaxed, anchor=True)-origin
        return np.array([ea, eb])

    def central(x):
        return (curve(step*x)+curve(-step*x))/step**2

    result = np.empty((2, 3, 3))
    for i, x in enumerate(np.eye(3)):
        result[:, i, i] = central(x)
        for j, y in enumerate(np.eye(3)[:i]):
            result[:, i, j] = result[:, j, i] = .25*(central(x+y)-central(x-y))
    return result, dict(hf=cc.hf_norm, cc=cc.cc_norm, overlap=cc.overlap, jump=cc.jump)


def explicit_integrals(mol, dm=None):
    """Per-nucleus Coulomb origins plus optional dense Breit-Pauli contractions."""
    z = np.zeros((3, mol.nao, mol.nao))
    for a in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(a)):
            z -= mol.atom_charge(a)*mol.intor_asymmetric('int1e_prinvxp', 3)
    if dm is not None:
        x = mol.intor('int2e_p1vxp1', comp=3, aosym='s1')
        z += np.einsum('aijkl,lk->aij', x, dm)
        z -= 1.5*(np.einsum('aijkl,jk->ail', x, dm)+np.einsum('aijkl,li->akj', x, dm))
    return .5*nist.ALPHA**2*z
