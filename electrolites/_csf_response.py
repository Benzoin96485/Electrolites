"""Coupled CSF orbital equations and differentiated MO integrals for ROPT2."""
import numpy as np
from pyscf import ao2mo
from pyscf.grad import rhf

from . import csf_rohf
from ._population import array_module, host


def _maxabs(a):
    return float(abs(a).max()) if a.size else 0.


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
        self._layout(mf, c, pattern)
        self.g = ao2mo.kernel(mf.mol, c, compact=False, max_memory=mf.max_memory).reshape(
            (c.shape[1],)*4)
        self._factor(curvature_tol)

    def _layout(self, mf, c, pattern):
        self.xp = xp = array_module(c)
        self.mol = mol = mf.mol
        self.c = c
        self.nd = nd = (mol.nelectron-len(pattern))//2
        self.n = n = len(pattern)
        runs, (_, beta) = csf_rohf.coupling(pattern)
        # Include the closed Fock operator even when this shell is empty.
        occ = np.r_[2., np.ones(len(runs)), 0.]
        bounds = np.cumsum([0, nd, *(k for k, _ in runs), c.shape[1]-nd-n])
        self.shells = [slice(i, j) for i, j in zip(bounds, bounds[1:])]
        self.occ = xp.asarray(occ)
        lab = np.repeat(np.arange(len(occ)), np.diff(bounds))
        self.labels = xp.asarray(lab)
        self.a = xp.asarray(np.outer(occ, occ))
        self.b = self.a*.5
        self.b[1:-1, 1:-1] = xp.asarray(.5*beta)
        self.p, self.q = map(xp.asarray, np.where(lab[:, None] > lab[None, :]))
        self.h = c.T @ xp.asarray(mf.get_hcore()) @ c

    def _factor(self, curvature_tol):
        xp, mol = self.xp, self.mol
        self.fields, self.heff, self.core, self.ref = self.evaluate(self.h, self.g, mol.energy_nuc())
        self.levels = .5*xp.diag(self.fields[0])
        self.ec = self.levels[:self.nd]
        self.ev = self.levels[self.nd+self.n:]
        self.hessian = self._hessian()
        if self.hessian.size:
            self.curvatures, self.rotation = xp.linalg.eigh(self.hessian)
        else:
            self.curvatures, self.rotation = xp.empty(0), self.hessian
        self.solve_modes = abs(self.curvatures) > curvature_tol
        self.axial_residual = None
        if not self.solve_modes.all():
            lowest = float(abs(self.curvatures).min())
            if (mol.natm != 2 or int(xp.count_nonzero(~self.solve_modes)) != 1 or lowest > 1.e-8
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
        xp = self.xp
        generator = self.c.T @ xp.asarray(np.einsum('x,xij->ij', axis, generators)) @ self.c
        k = generator[self.p, self.q]
        norm = xp.linalg.norm(k)
        if norm < 1.e-6:
            return False
        z = self.rotation[:, ~self.solve_modes]
        miss = xp.linalg.norm(k-z @ (z.T @ k))/norm
        residual = self._axis_error(generator)
        if not (miss < 1.e-7 and residual < 1.e-9):
            return False
        self.axial_residual = float(miss)
        return True

    def _axis_error(self, generator):
        return max(_maxabs(a) for a in _rotate(self.h, self.g, generator))

    def evaluate(self, h, g, nuclear):
        """Linear map from MO integrals to shell fields, effective h and energies."""
        xp = self.xp
        j, k = [], []
        # The virtual shell has zero Coulomb and exchange weights.
        for shell in self.shells[:-1]:
            j.append(xp.einsum('pqii->pq', g[:, :, shell, shell]))
            k.append(xp.einsum('piqi->pq', g[:, shell, :, shell]))
        f, heff = self._fields(h, xp.stack(j), xp.stack(k))
        core, ref = self._energies(h, heff, f, nuclear)
        return f, heff, core, ref

    def _fields(self, h, j, k):
        xp = self.xp
        f = (self.occ[:, None, None]*h + xp.einsum('ab,bpq->apq', self.a[:, :-1], j)
             - xp.einsum('ab,bpq->apq', self.b[:, :-1], k))
        return f, h+2*j[0]-k[0]

    def _energies(self, h, heff, f, nuclear):
        trace = self.xp.trace
        core = nuclear+trace((h+heff)[:self.nd, :self.nd])
        ref = core+.5*sum(trace((heff+v)[s, s]) for v, s in zip(f[1:-1], self.shells[1:-1]))
        return float(core), float(ref)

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
        if not self.xp.allclose(hess, hess.T, rtol=0., atol=3*_maxabs(self.gradient(f))+1.e-10):
            raise RuntimeError('inconsistent CSF orbital Hessian')
        return .5*(hess+hess.T)

    def _solve(self, fields):
        rhs = -self.gradient(fields)
        if not rhs.size:
            return self.xp.zeros_like(self.h)
        u = self.rotation[:, self.solve_modes]
        x = u @ ((u.T @ rhs)/self.curvatures[self.solve_modes])
        # Include any discarded azimuthal mode in the residual check.
        residual = _maxabs(self.hessian @ x-rhs)
        if not np.isfinite(residual) or residual > 1.e-9*(1.+_maxabs(rhs)):
            raise RuntimeError('inaccurate CSF orbital response')
        self.max_residual = max(self.max_residual, residual)
        k = self.xp.zeros_like(self.h)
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
            energies = host(energies)
            i, j = np.triu_indices(len(energies), k=1)
            gap = energies[j]-energies[i]
            close = abs(gap) <= min(.25*tol, 1.e-6)
            for u, v, d in zip(i[close], j[close], gap[close]):
                if u >= shift:
                    self.pairs[(block, u-shift, v-shift)] = (float(d), start+u, start+v)
            self.terms.append(tuple(map(array_module(orb.ec).asarray,
                                        (i[~close]+start, j[~close]+start, gap[~close]))))

    def rotations(self, f1):
        k = array_module(f1).zeros_like(f1)
        for i, j, gap in self.terms:
            k[i, j] = f1[i, j]/gap
        return k-k.T


def subset(h, g, nd, n, frozen):
    indices = array_module(g).asarray(np.r_[nd:nd+n, frozen:nd])
    a = g[nd:, :, nd:, :]
    return h[nd:, indices], a[:, indices][:, :, :, indices]


def _three_center(b, p, q):
    # Transform the two orbital indices in separate contractions.
    xp = array_module(b)
    return xp.einsum('qj,iqk->ijk', q, xp.einsum('pi,pqk->iqk', p, b))


class Fitted:
    """Three-center perturbation integrals and a full-rank Coulomb metric."""

    def __init__(self, orb, frozen, aux):
        from pyscf import df
        mol, c, n, nd = orb.mol, orb.c, orb.n, orb.nd
        self.xp = xp = array_module(c)
        self.ao = mol.aoslice_by_atom()[:, 2:]
        self.aux = aux.aoslice_by_atom()[:, 2:]
        self.p = slice(nd, None)
        self.q = xp.asarray(np.r_[nd:nd+n, frozen:nd])
        p, q = c[:, self.p], c[:, self.q]
        self.shape = (p.shape[1], q.shape[1])
        metric = xp.asarray(aux.intor('int2c2e'))
        eig = xp.linalg.eigvalsh(metric)
        self.condition = float(eig[-1]/eig[0]) if eig[0] > 0. else np.inf
        if not self.condition < 1.e12:
            raise ValueError('near-singular RI Coulomb metric')
        b = xp.asarray(df.incore.aux_e2(mol, aux))
        self.b = _three_center(b, c, c)
        block = self.b[self.p][:, self.q].reshape(-1, aux.nao)
        if xp is np:
            from scipy.linalg import cho_factor, cho_solve
            self.x = cho_solve(cho_factor(metric), block.T).T
        else:
            from cupyx.scipy.linalg import solve_triangular
            chol = xp.linalg.cholesky(metric)
            y = solve_triangular(chol, block.T, lower=True)
            self.x = solve_triangular(chol, y, lower=True, trans='T').T
        self.g = (block @ self.x.T).reshape(self.shape*2)
        self.first = xp.asarray(-df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', comp=3))
        self.metric1 = xp.asarray(-aux.intor('int2c2e_ip1', comp=3))
        self.left, self.right = p, q

    def derivative(self, atom, axis, u):
        di, dj = self.ao[atom]
        ai, aj = self.aux[atom]
        # Translation of all three factors leaves the integral unchanged.
        # Moving the auxiliary is the negative of moving both orbitals.
        xp = self.xp
        b = xp.zeros_like(self.first[axis])
        b[di:dj] = self.first[axis, di:dj]
        b[:, :, ai:aj] -= self.first[axis, :, :, ai:aj]
        y = _three_center(b+b.swapaxes(0, 1), self.left, self.right)
        y += xp.einsum('pi,pjk->ijk', u[:, self.p], self.b[:, self.q])
        y += xp.einsum('qj,iqk->ijk', u[:, self.q], self.b[self.p])
        d = xp.zeros_like(self.metric1[axis])
        d[ai:aj] = self.metric1[axis, ai:aj]
        dg = (y.reshape(self.x.shape)-self.x @ d) @ self.x.T
        return (dg+dg.T).reshape(self.shape*2)
