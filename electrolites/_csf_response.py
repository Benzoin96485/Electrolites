"""Coupled CSF orbital equations and differentiated MO integrals for ROPT2."""
import numpy as np
from pyscf import ao2mo
from pyscf.grad import rhf

from . import csf_rohf
from ._population import host


def _sum_four(x):
    """Sum over the four equivalent choices of the differentiated index."""
    x = x+x.swapaxes(0, 1)
    return x+x.transpose(2, 3, 0, 1)


def _rotate(h, g, u):
    h1 = h @ u
    return h1+h1.T, _sum_four((u.T @ g.reshape(len(u), -1)).reshape(g.shape))


class Orbitals:
    """Solve for infinitesimal rotations between inequivalent CSF shells."""

    def __init__(self, mf, c, pattern, curvature_tol):
        self.mol = mol = mf.mol
        self.c = c
        self.nd = nd = (mol.nelectron-len(pattern))//2
        self.n = n = len(pattern)
        runs, (_, beta) = csf_rohf.coupling(pattern)
        # Include the closed Fock operator even when this shell is empty.
        self.occ = occ = np.r_[2., np.ones(len(runs)), 0.]
        bounds = np.cumsum([0, nd, *(k for k, _ in runs), c.shape[1]-nd-n])
        self.shells = [slice(i, j) for i, j in zip(bounds, bounds[1:])]
        self.labels = lab = np.repeat(np.arange(len(occ)), np.diff(bounds))
        self.a = np.outer(occ, occ)
        self.b = self.a*.5
        self.b[1:-1, 1:-1] = .5*beta
        self.p, self.q = np.where(lab[:, None] > lab[None, :])
        self.h = c.T @ host(mf.get_hcore()) @ c
        self.g = ao2mo.kernel(mol, c, compact=False, max_memory=mf.max_memory).reshape(
            (c.shape[1],)*4)
        self.fields, self.heff, self.core, self.ref = self.evaluate(self.h, self.g, mol.energy_nuc())
        self.levels = .5*np.diag(self.fields[0])
        self.ec = self.levels[:nd]
        self.ev = self.levels[nd+n:]
        self.hessian = self._hessian()
        self.curvatures, self.rotation = np.linalg.eigh(self.hessian)
        self.solve_modes = abs(self.curvatures) > curvature_tol
        self.axial_residual = None
        if not self.solve_modes.all():
            lowest = abs(self.curvatures).min()
            if (mol.natm != 2 or np.count_nonzero(~self.solve_modes) != 1 or lowest > 1.e-8
                    or not self._axis_symmetry()):
                raise ValueError(f'near-singular CSF orbital response, minimum |curvature| {lowest:.3g}')
        self.max_residual = 0.
        self.max_linearized = 0.

    def _axis_symmetry(self):
        """Check an exact, single azimuthal zero mode of a diatomic."""
        origin, end = self.mol.atom_coords()
        axis = (end-origin)/np.linalg.norm(end-origin)
        with self.mol.with_common_orig(origin):
            generators = self.mol.intor('int1e_cg_irxp', comp=3, hermi=2)
        generator = self.c.T @ np.einsum('x,xij->ij', axis, generators) @ self.c
        k = generator[self.p, self.q]
        norm = np.linalg.norm(k)
        if norm < 1.e-6:
            return False
        z = self.rotation[:, ~self.solve_modes]
        miss = np.linalg.norm(k-z @ (z.T @ k))/norm
        residual = max(abs(a).max() for a in _rotate(self.h, self.g, generator))
        if not (miss < 1.e-7 and residual < 1.e-9):
            return False
        self.axial_residual = float(miss)
        return True

    def evaluate(self, h, g, nuclear):
        """Linear map from MO integrals to shell fields, effective h and energies."""
        j, k = [], []
        for shell in self.shells:
            j.append(np.einsum('pqii->pq', g[:, :, shell, shell]))
            k.append(np.einsum('piiq->pq', g[:, shell, shell, :]))
        f = (self.occ[:, None, None]*h + np.einsum('ab,bpq->apq', self.a, j)
             - np.einsum('ab,bpq->apq', self.b, k))
        heff = h+2*j[0]-k[0]
        core = nuclear+np.trace((h+heff)[:self.nd, :self.nd])
        ref = core+.5*sum(np.trace((heff+v)[s, s]) for v, s in zip(f[1:-1], self.shells[1:-1]))
        return f, heff, core, ref

    def gradient(self, fields):
        p, q, lab = self.p, self.q, self.labels
        return 2*(fields[lab[q], p, q]-fields[lab[p], p, q])

    def _hessian(self):
        """Differentiate g_pq = 2 (F_shell(q) - F_shell(p))_pq for p below q."""
        f, g, lab = self.fields, self.g, self.labels
        p, q = self.p[:, None], self.q[:, None]
        r, s = p.T, q.T

        def change(weight):
            return ((weight[lab[q], lab[s]]-weight[lab[q], lab[r]])
                    - (weight[lab[p], lab[s]]-weight[lab[p], lab[r]]))

        def diff(i, j):
            return f[lab[q], i, j]-f[lab[p], i, j]

        direct = (2*g[p, q, r, s]*change(self.a)
                  - (g[p, r, s, q]+g[p, s, r, q])*change(self.b))
        basis = (diff(p, r)*(q == s)-diff(p, s)*(q == r)
                 + diff(r, q)*(p == s)-diff(s, q)*(p == r))
        # The antisymmetric part is proportional to the SCF residual.
        hess = 2*(direct+basis)
        if not np.allclose(hess, hess.T, rtol=0., atol=3*abs(self.gradient(f)).max(initial=0.)+1.e-10):
            raise RuntimeError('inconsistent CSF orbital Hessian')
        return .5*(hess+hess.T)

    def _solve(self, fields):
        rhs = -self.gradient(fields)
        u = self.rotation[:, self.solve_modes]
        x = u @ ((u.T @ rhs)/self.curvatures[self.solve_modes])
        # Include any discarded azimuthal mode in the residual check.
        residual = abs(self.hessian @ x-rhs).max(initial=0.)
        if not np.isfinite(residual) or residual > 1.e-9*(1.+abs(rhs).max(initial=0.)):
            raise RuntimeError('inaccurate CSF orbital response')
        self.max_residual = max(self.max_residual, residual)
        k = np.zeros_like(self.h)
        k[self.p, self.q] = x
        return k-k.T

    def derivatives(self, mf, atoms):
        """Yield all first derivatives with the inactive blocks still unrotated."""
        mol, c = self.mol, self.c
        grad = rhf.Gradients(mf)
        hcore = grad.hcore_generator(mol)
        ds = grad.get_ovlp(mol)
        dg = -mol.intor('int2e_ip1', comp=3, aosym='s1')
        dnuc = grad.grad_nuc(mol)
        for atom in atoms:
            i, j = mol.aoslice_by_atom()[atom, 2:]
            dh = hcore(atom)
            for xyz in range(3):
                # L_ij = <chi_i|d chi_j> in the unperturbed MO basis.
                left = c[i:j].T @ ds[xyz, i:j] @ c
                u = -.5*(left+left.T)
                for s in self.shells[1:-1]:
                    # Align equivalent open orbitals by cross-geometry overlap.
                    u[s, s] = -left.T[s, s]
                d1, d2 = _rotate(self.h, self.g, u)
                d1 += c.T @ dh[xyz] @ c
                first = dg[xyz, i:j]
                part = np.einsum('pqrs,pi,qj,rk,sl->ijkl', first, c[i:j], c, c, c, optimize=True)
                d2 += _sum_four(part)
                nuc = dnuc[atom, xyz]
                field = self.evaluate(d1, d2, nuc)[0]
                rot = self._solve(field)
                hrot, grot = _rotate(self.h, self.g, rot)
                d1 += hrot
                d2 += grot
                fock, heff, core, ref = self.evaluate(d1, d2, nuc)
                # Rebuild the full intershell stationarity derivative,
                # independently of the symmetrized response Hessian.
                error = abs(self.gradient(fock)).max(initial=0.)
                if not error < 1.e-7:
                    raise ValueError('inaccurate linearized CSF stationarity, tighten the reference')
                self.max_linearized = max(self.max_linearized, error)
                yield atom, xyz, u+rot, .5*fock[0], heff, d2, core, ref


class Inactive:
    """Semicanonical response, with divided differences for coincident levels."""

    def __init__(self, orb, frozen, tol):
        self.terms = []
        self.pairs = {}
        for block, energies, start, shift in (
                ('i', orb.ec, 0, frozen), ('a', orb.ev, orb.nd+orb.n, 0)):
            i, j = np.triu_indices(len(energies), k=1)
            gap = energies[j]-energies[i]
            close = abs(gap) <= min(.25*tol, 1.e-6)
            for u, v, d in zip(i[close], j[close], gap[close]):
                if u >= shift:
                    self.pairs[(block, u-shift, v-shift)] = (float(d), start+u, start+v)
            self.terms.append((i[~close]+start, j[~close]+start, gap[~close]))

    def rotations(self, f1):
        k = np.zeros_like(f1)
        for i, j, gap in self.terms:
            k[i, j] = f1[i, j]/gap
        return k-k.T


def subset(h, g, nd, n, frozen):
    indices = np.r_[nd:nd+n, frozen:nd]
    a = g[nd:, :, nd:, :]
    return h[nd:, indices], a[:, indices][:, :, :, indices]


class Fitted:
    """Three-center perturbation integrals and a full-rank Coulomb metric."""

    def __init__(self, orb, frozen, aux):
        from pyscf import df
        from scipy.linalg import cho_factor, cho_solve

        mol, c, n, nd = orb.mol, orb.c, orb.n, orb.nd
        self.ao = mol.aoslice_by_atom()[:, 2:]
        self.aux = aux.aoslice_by_atom()[:, 2:]
        self.p = slice(nd, None)
        self.q = np.r_[nd:nd+n, frozen:nd]
        p, q = c[:, self.p], c[:, self.q]
        self.shape = (p.shape[1], q.shape[1])
        metric = aux.intor('int2c2e')
        eig = np.linalg.eigvalsh(metric)
        self.condition = eig[-1]/eig[0] if eig[0] > 0. else np.inf
        if not self.condition < 1.e12:
            raise ValueError('near-singular RI Coulomb metric')
        b = df.incore.aux_e2(mol, aux)
        self.b = np.einsum('pqk,pi,qj->ijk', b, c, c, optimize=True)
        block = self.b[self.p][:, self.q].reshape(-1, aux.nao)
        self.x = cho_solve(cho_factor(metric), block.T).T
        self.g = (block @ self.x.T).reshape(self.shape*2)
        self.first = -df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', comp=3)
        self.metric1 = -aux.intor('int2c2e_ip1', comp=3)
        self.left, self.right = p, q

    def derivative(self, atom, axis, u):
        di, dj = self.ao[atom]
        ai, aj = self.aux[atom]
        # Translation of all three factors leaves the integral unchanged.
        # Moving the auxiliary is the negative of moving both orbitals.
        b = np.zeros_like(self.first[axis])
        b[di:dj] = self.first[axis, di:dj]
        b[:, :, ai:aj] -= self.first[axis, :, :, ai:aj]
        y = np.einsum('pqk,pi,qj->ijk', b+b.swapaxes(0, 1),
                      self.left, self.right, optimize=True)
        y += np.einsum('pi,pjk->ijk', u[:, self.p], self.b[:, self.q], optimize=True)
        y += np.einsum('qj,iqk->ijk', u[:, self.q], self.b[self.p], optimize=True)
        d = np.zeros_like(self.metric1[axis])
        d[ai:aj] = self.metric1[axis, ai:aj]
        dg = (y.reshape(self.x.shape)-self.x @ d) @ self.x.T
        return (dg+dg.T).reshape(self.shape*2)
