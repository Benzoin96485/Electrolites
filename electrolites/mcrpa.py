"""Linear response of a state-specific CASSCF wavefunction (MC-RPA, MC-TDA).

Excitation energies, transition densities, oscillator strengths, natural
transition orbitals and dipole polarizabilities from the orbital and CI
rotations of a converged PySCF or ``electrolites.casscf_gpu`` CASSCF.
Integrals, J/K and the CI Hamiltonian come from the CASSCF object.
Equations, conventions and limits: docs/M4_MCRPA.md.

    from electrolites import mcrpa
    mc = mcscf.CASSCF(mf, 4, 4).run()
    mc = mcrpa.refine(mc)
    r = mcrpa.run(mc, nstates=5)
    print(r['energy'], r['f_length'])
    alpha = mcrpa.polarizability(mc, omega=0.0)
"""
import copy
from math import comb

import numpy as np
import scipy.linalg
import scipy.sparse
from pyscf import lib
from pyscf.fci import cistring, direct_spin1, spin_op
from pyscf.mcscf import addons

from ._population import host
from .ecd import gauge_origin

__all__ = ['Response', 'run', 'polarizability', 'refine']


def _string_map(norb, nelec):
    """CSR map (I, tu J) of E_tu for one spin and its companion (tu I, J)."""
    link = cistring.gen_linkstr_index(range(norb), nelec)
    ns, nlink = link.shape[:2]
    if nlink == 0:
        return (scipy.sparse.csr_matrix((ns, norb**2*ns)),
                scipy.sparse.csr_matrix((norb**2*ns, ns)))
    source = np.repeat(np.arange(ns), nlink)
    t, u, target, sign = link.reshape(-1, 4).T.astype(np.int64)
    pair, sign = (t*norb+u)*ns, sign.astype(float)
    return (scipy.sparse.csr_matrix((sign, (target, pair+source)), (ns, norb**2*ns)),
            scipy.sparse.csr_matrix((sign, (pair+target, source)), (norb**2*ns, ns)))


class _CI:
    """Determinant-space operators at fixed (N_alpha, N_beta), host arrays."""

    def __init__(self, norb, nelec, spin2):
        self.norb, self.nelec = norb, nelec
        self.shape = tuple(cistring.num_strings(norb, n) for n in nelec)
        self.size = self.shape[0]*self.shape[1]
        self.a, self.b = (_string_map(norb, n) for n in nelec)
        top = min(sum(nelec), 2*norb-sum(nelec))
        self.spin2 = spin2
        self.others = [s for s in range(nelec[0]-nelec[1], top+1, 2) if s != spin2]

    def dimension(self):
        """Weyl's number of spin eigenfunctions."""
        n, m, s = self.norb, sum(self.nelec), self.spin2
        if s > min(m, 2*n-m):
            return 0
        return (s+1)*comb(n+1, (m-s)//2)*comb(n+1, (m+s)//2+1)//(n+1)

    def project(self, c):
        """Remove every total spin except the target."""
        c = np.asarray(c).reshape(self.shape)
        ss = self.spin2/2*(self.spin2/2+1)
        for s2 in self.others:
            other = s2/2*(s2/2+1)
            sc = np.asarray(spin_op.contract_ss(c, self.norb, self.nelec)).reshape(self.shape)
            c = (sc-other*c)/(ss-other)
        return c

    def excite(self, c, beta=1.):
        """E^alpha_tu |c> + beta E^beta_tu |c>, shape (tu, N_det)."""
        n2, (na, nb) = self.norb**2, self.shape
        out = (self.a[1] @ c).reshape(n2, na, nb)
        out += beta*(self.b[1] @ c.T).reshape(n2, nb, na).transpose(0, 2, 1)
        return out.reshape(n2, -1)

    def collect(self, y, beta=1.):
        """sum_tu (E^alpha_tu + beta E^beta_tu) |y_tu>."""
        n2, (na, nb) = self.norb**2, self.shape
        y = y.reshape(n2, na, nb)
        out = self.a[0] @ y.reshape(n2*na, nb)
        return out + beta*(self.b[0] @ y.transpose(0, 2, 1).reshape(n2*nb, na)).T


def _validate(mc):
    if not hasattr(mc, 'uniq_var_indices') or not hasattr(mc, 'fcisolver'):
        raise ValueError('expected a CASSCF object')
    if isinstance(mc, addons.StateAverageMCSCFSolver) or \
            isinstance(mc.fcisolver, addons.StateAverageFCISolver) or \
            getattr(mc.fcisolver, 'nroots', 1) != 1:
        raise ValueError('a state-specific single-root CASSCF reference is required')
    if hasattr(mc.mol, 'lattice_vectors') or mc.mol.symmetry:
        raise ValueError('molecules without point-group symmetry only (mol.symmetry=False)')
    if mc.frozen or getattr(mc, 'internal_rotation', False) or \
            getattr(mc, 'extrasym', None) is not None:
        raise ValueError('frozen, extrasym and internal_rotation are not supported')
    if getattr(mc, 'with_x2c', None) is not None or getattr(mc, 'with_solvent', None) is not None:
        raise ValueError('X2C and solvent references are not supported')
    if not mc.converged:
        raise ValueError('converge the CASSCF first')
    na, nb = mc.nelecas
    if na < nb:
        raise ValueError('expected N_alpha >= N_beta')
    shape = tuple(cistring.num_strings(mc.ncas, n) for n in (na, nb))
    if isinstance(mc.ci, (list, tuple)) or np.size(mc.ci) != shape[0]*shape[1]:
        raise ValueError('a determinant full-CI active space is required')


def _small(plus, minus, nstates, tda):
    """Lowest solutions of the dense problem with a unit metric (columns)."""
    if tda:
        e, x = np.linalg.eigh(.5*(plus+minus))
        return e[:nstates], x[:, :nstates], np.zeros_like(x[:, :nstates])
    try:
        low = np.linalg.cholesky(minus)
    except np.linalg.LinAlgError:
        raise RuntimeError('A-B is not positive definite: unstable CASSCF reference') from None
    w, z = np.linalg.eigh(low.T @ plus @ low)
    if w[0] <= 1e-12:
        raise RuntimeError('A+B is not positive definite: unstable CASSCF reference '
                           'or a broken-symmetry zero mode')
    e, z = np.sqrt(w[:nstates]), z[:, :nstates]
    xpy = low @ z/np.sqrt(e)
    xmy = scipy.linalg.solve_triangular(low.T, z)*np.sqrt(e)
    return e, .5*(xpy+xmy), .5*(xpy-xmy)


def _orthonormal(rows, basis):
    """Orthonormalize rows among themselves and against an orthonormal basis."""
    out = []
    for y in rows:
        norm = np.linalg.norm(y)
        if norm < 1e-14:
            continue
        y = y/norm
        for _ in range(3):
            y = y-(basis @ y) @ basis
            for q in out:
                y = y-q*(q @ y)
        norm = np.linalg.norm(y)
        if norm > 1e-6:
            out.append(y/norm)
    return np.asarray(out).reshape(-1, rows.shape[1])


class Response:
    """Orbital and CI response operators of one CASSCF state.

    The trial vectors use orthonormal coordinates: natural active orbitals
    scaled by the metric for the orbital rotations, then the determinant
    coefficients projected on the target spin and orthogonal to the
    reference. ``triplet=True`` gives singlet-to-triplet response.
    ``core`` lists the inactive orbitals of a core-excitation window (CVS):
    only their rotations are kept and the CI response is omitted.
    """

    def __init__(self, mc, *, triplet=False, core=None, metric_tol=1e-8, grad_tol=1e-5):
        _validate(mc)
        self.mc, self.mol, self.triplet = mc, mc.mol, bool(triplet)
        self.nc, self.na = mc.ncore, mc.ncas
        self.no = self.nc+self.na
        self.gpu = any(k.__module__ == 'electrolites.casscf_gpu' for k in type(mc).__mro__)
        self.mo = host(mc.mo_coeff)
        self.nmo = self.mo.shape[1]
        self.nv = self.nmo-self.no
        if self.gpu:
            import cupy as xp
        else:
            xp = np
        self.xp = xp
        c0 = np.array(host(mc.ci), dtype=float)
        nelec = tuple(int(n) for n in mc.nelecas)
        ms2 = nelec[0]-nelec[1]
        self.cas = _CI(self.na, nelec, 2 if triplet else ms2)
        c0 = c0.reshape(self.cas.shape)
        ss = spin_op.spin_square0(c0, self.na, nelec)[0]
        if abs(ss-ms2/2*(ms2/2+1)) > 1e-6:
            raise ValueError(f'reference <S^2> = {ss:.6f} is not a spin eigenstate with S = M_S')
        if triplet and ms2:
            raise ValueError('triplet response needs a singlet reference')
        # Remove the small spin contamination of an iterative CI vector.
        c0 = _CI(self.na, nelec, ms2).project(c0)
        self.c0 = c0/np.linalg.norm(c0)
        eris = mc.ao2mo(self.mo)
        if self.gpu:
            from .casscf_orb import _dev_eris
            d = _dev_eris(eris)
            self.ppaa, self.papa, vhf_c = d['ppaa'], d['papa'], d['vhf_c']
        else:
            self.ppaa, self.papa, vhf_c = map(np.asarray, (eris.ppaa, eris.papa, eris.vhf_c))
        self._reference(vhf_c)
        self._coordinates(core, metric_tol)
        if self.gradient_norm > grad_tol:
            raise ValueError(f'CASSCF gradient {self.gradient_norm:.2e} exceeds {grad_tol:.0e}; '
                             'tighten conv_tol_grad or use mcrpa.refine')

    # ------------------------------------------------------- fixed quantities
    def _reference(self, vhf_c):
        xp, nc, no, na = self.xp, self.nc, self.no, self.na
        (d1a, d1b), (aa, ab, bb) = direct_spin1.make_rdm12s(self.c0, na, self.cas.nelec)
        ba = ab.transpose(2, 3, 0, 1)
        self.dm1_host = d1a+d1b
        self.d1, self.d2 = xp.asarray(d1a+d1b), xp.asarray(aa+ab+ba+bb)
        # Two-body density seen by rotations of two different electrons.
        self.d2x = xp.asarray(aa+bb-ab-ba) if self.triplet else self.d2
        mo = xp.asarray(self.mo)
        h1 = mo.T @ xp.asarray(host(self.mc.get_hcore())) @ mo
        self.fc = h1+vhf_c
        va = xp.einsum('pquv,uv->pq', self.ppaa, self.d1)
        va -= .5*xp.einsum('puqv,uv->pq', self.papa, self.d1)
        self.f = self.fc+va
        g = xp.zeros_like(self.f)                      # generalized Fock matrix
        g[:, :nc] = 2*self.f[:, :nc]
        g[:, nc:no] = self.fc[:, nc:no] @ self.d1
        g[:, nc:no] += xp.tensordot(self.ppaa[:, nc:no], self.d2, ((1, 2, 3),)*2)
        self.gfock, self.gsym = g, .5*(g+g.T)
        eri = host(self.ppaa[nc:no, nc:no])
        self.h2 = direct_spin1.absorb_h1e(host(self.fc[nc:no, nc:no]), eri, na,
                                          self.cas.nelec, .5)
        self.hdiag = np.asarray(direct_spin1.make_hdiag(
            host(self.fc[nc:no, nc:no]), eri, na, self.cas.nelec)).ravel()
        hc = self._hci(self.c0)
        self.e0 = float(np.vdot(self.c0, hc))
        anti = host(g-g.T)
        blocks = (anti[nc:no, :nc], anti[no:, :no])
        self.gradient_norm = 2*float(np.sqrt(sum(np.sum(b**2) for b in blocks)
                                             + np.sum((hc-self.e0*self.c0)**2)))
        # E_tu|0>, plain and weighted by the spin carried by the rotation.
        self.w0 = self.cas.excite(self.c0)
        self.w0x = self.cas.excite(self.c0, -1.) if self.triplet else self.w0

    def _hci(self, c):
        if self.gpu:
            c = self.mc.fcisolver.contract_2e(self.h2, c, self.na, self.cas.nelec)
        else:
            c = direct_spin1.contract_2e(self.h2, c, self.na, self.cas.nelec)
        return host(c).reshape(self.cas.shape)

    def _coordinates(self, core, tol):
        nc, no, nv = self.nc, self.no, self.nv
        n, v = np.linalg.eigh(self.dm1_host)
        up, dn = n > tol, 2-n > tol
        self.core = None
        cols = np.arange(nc)
        if core is not None:
            cols = np.unique(np.asarray(core, dtype=int))
            if cols.size == 0 or cols.size != np.size(core) or cols[0] < 0 or cols[-1] >= nc:
                raise ValueError('core must list distinct inactive orbitals')
            self.core = cols
            up = np.zeros_like(up)
        self.cols = cols
        # Z[a,t] = y[a,k] ta[k,t], Z[t,i] = ti[t,k] y[k,i], Z[a,i] = y[a,i]/sqrt(2)
        self.ta = (v[:, up]/np.sqrt(n[up])).T
        self.ti = v[:, dn]/np.sqrt(2-n[dn])
        self.shapes = [(nv, len(cols)), (nv, int(up.sum())), (int(dn.sum()), len(cols))]
        sizes = [a*b for a, b in self.shapes]
        self.ends = np.cumsum(sizes)
        self.norb_rot = int(self.ends[-1])
        self.nci = self.cas.size if core is None else 0
        self.size = self.norb_rot+self.nci
        ci = 0 if core is not None else self.cas.dimension()-(0 if self.triplet else 1)
        self.dimension = self.norb_rot+ci
        f = np.diag(host(self.f))
        act = slice(self.nc, self.no)
        fk = np.einsum('tk,tu,uk->k', v, host(self.f[act, act]), v)
        gk = np.einsum('tk,tu,uk->k', v, host(self.gsym[act, act]), v)
        ea = f[no:, None]
        diag = np.concatenate([
            (ea-f[cols]).ravel(), (ea-gk[up]/n[up]).ravel(),
            (((2*fk-gk)[dn]/(2-n[dn]))[:, None]-f[cols]).ravel(),
            self.hdiag-self.e0 if self.nci else np.zeros(0)])
        self.diag = np.maximum(diag, .05)

    def project(self, y):
        """Project the CI part of coordinate vectors (rows) on the target space."""
        y = np.array(np.atleast_2d(y), dtype=float)
        if self.nci:
            for row in y:
                c = self.cas.project(row[self.norb_rot:])
                if not self.triplet:
                    c = c-self.c0*np.vdot(self.c0, c)
                row[self.norb_rot:] = c.ravel()
        return y

    def unpack(self, y):
        """Coordinates to the rotation matrix Z[p,q] (q -> p) and the CI vector."""
        nc, no = self.nc, self.no
        va, vt, ti = (b.reshape(s) for b, s in zip(np.split(y[:self.norb_rot], self.ends[:2]),
                                                 self.shapes))
        z = np.zeros((self.nmo, self.nmo))
        z[no:, self.cols] = va/np.sqrt(2.)
        z[no:, nc:no] = vt @ self.ta
        z[nc:no, self.cols] = self.ti @ ti
        return z, (y[self.norb_rot:].reshape(self.cas.shape) if self.nci else None)

    def pack(self, z, c=None):
        """Adjoint of :meth:`unpack`, including the CI projection."""
        nc, no = self.nc, self.no
        out = [(z[no:, self.cols]/np.sqrt(2.)).ravel(), (z[no:, nc:no] @ self.ta.T).ravel(),
               (self.ti.T @ z[nc:no, self.cols]).ravel()]
        if self.nci:
            out.append(np.asarray(c).ravel())
        return self.project(np.concatenate(out))[0]

    # ------------------------------------------------------ Hessian products
    def _transition(self, c, s):
        """First-order active 1- and 2-body densities of the CI vector c."""
        n = self.na
        wd = self.cas.excite(c)
        wdx = self.cas.excite(c, -1.) if self.triplet else wd
        t1 = (wdx @ self.c0.ravel()).reshape(n, n)
        t2 = (self.w0x @ wd.T).reshape((n,)*4).transpose(1, 0, 2, 3).copy()
        for u in range(n):
            t2[:, u, u] -= t1
        return t1+s*t1.T, t2+s*t2.transpose(1, 0, 3, 2)

    def _operator(self, m1, m2, s):
        """CI vector of the one-index transformed active Hamiltonian on |0>."""
        n = self.na
        h = m1.T+s*m1
        g = m2.transpose(1, 0, 2, 3)+s*m2
        h = h-np.einsum('tuuw->tw', g)
        y = g.reshape(n*n, n*n) @ self.w0
        y += h.ravel()[:, None]*self.c0.ravel()
        return self.cas.collect(y, -1. if self.triplet else 1.)

    def products(self, plus, minus):
        """(A+B) on the rows of ``plus`` and (A-B) on the rows of ``minus``."""
        plus = self.project(plus) if len(plus) else np.zeros((0, self.size))
        minus = self.project(minus) if len(minus) else np.zeros((0, self.size))
        xp, nc, no = self.xp, self.nc, self.no
        jobs, dms = [], []
        for s, block in ((1, plus), (-1, minus)):
            for y in block:
                z, c = self.unpack(y)
                x = xp.asarray(z-s*z.T)
                lc, la = xp.zeros_like(x), xp.zeros_like(x)
                lc[:, :nc] = 2*x[:, :nc]
                la[:, nc:no] = x[:, nc:no] @ self.d1
                rc, ra = s*lc+lc.T, s*la+la.T
                t1 = t2 = None
                if c is not None:
                    t1, t2 = map(xp.asarray, self._transition(c, s))
                    ra[nc:no, nc:no] += t1
                jobs.append((s, x, c, t1, t2))
                dms += [host(rc), host(ra)]
        if not jobs:
            return plus, minus
        if nc:
            ao = np.asarray([self.mo @ d @ self.mo.T for d in dms])
            vj, vk = self.mc.get_jk(self.mol, ao, hermi=0)
            vj, vk = host(vj), host(vk)
        act = slice(nc, no)
        ppaa, papa = self.ppaa, self.papa
        out = []
        for i, (s, x, c, t1, t2) in enumerate(jobs):
            xa = x[:, act]
            g = -self.gsym @ x
            g[:, :nc] += 2*self.f @ x[:, :nc]
            g[:, act] += self.fc @ xa @ self.d1
            jx = xp.tensordot(ppaa, xa, (1, 0))                 # (p, v, w, u)
            g[:, act] += xp.tensordot(jx, self.d2, ((3, 1, 2), (1, 2, 3)))
            kx = xp.tensordot(papa, xa, (2, 0))                 # (p, n, v, r)
            g[:, act] += xp.tensordot(kx, self.d2x, ((1, 2, 3),)*2)
            g[:, act] += s*xp.tensordot(kx, self.d2x, ((1, 2, 3), (1, 3, 2)))
            va = xp.zeros((self.na, self.na))
            if nc:
                v = -.5*vk[2*i:2*i+2]
                if s == 1 and not self.triplet:
                    v += vj[2*i:2*i+2]
                v = xp.asarray(np.asarray([self.mo.T @ m @ self.mo for m in v]))
                g[:, :nc] += 2*s*(v[0]+v[1])[:, :nc]
                g[:, act] += s*v[0][:, act] @ self.d1
                va = v[0][act, act]
            ci = None
            if c is not None:
                g[:, act] += self.fc[:, act] @ t1.T
                g[:, act] += xp.tensordot(ppaa[:, act], t2, ((1, 2, 3),)*2)
                m1 = xa.T @ self.fc[:, act]+.5*va
                m2 = xp.tensordot(xa, ppaa[:, act], (0, 0))
                ci = self._hci(c)-self.e0*c+self._operator(host(m1), host(m2), s)
            out.append(self.pack(host(g-s*g.T), ci))
        out = np.asarray(out)
        return out[:len(plus)], out[len(plus):]

    def basis(self):
        """Orthonormal basis (columns) of the physical coordinate space."""
        ci = np.zeros((self.nci, 0))
        if self.nci:
            full = np.zeros((self.nci, self.size))
            full[:, self.norb_rot:] = np.eye(self.nci)
            p = self.project(full)[:, self.norb_rot:]
            w, v = np.linalg.eigh(.5*(p+p.T))
            ci = v[:, w > .5]
        return scipy.linalg.block_diag(np.eye(self.norb_rot), ci).reshape(self.size, -1)

    def dense(self, max_size=3000):
        """A and B in :meth:`basis`, where the metric is the unit matrix."""
        if self.size > max_size:
            raise ValueError(f'{self.size} coordinates exceed max_size={max_size}')
        u = self.basis()
        p, m = self.products(u.T, u.T)
        p, m = p @ u, m @ u
        return .5*(p+m), .5*(p-m)

    # --------------------------------------------------------- eigenproblem
    def kernel(self, nstates=5, *, tda=False, dense=False, conv_tol=1e-6, max_cycle=100):
        """Lowest excitations: dict with energy, x, y, residual and converged."""
        if not isinstance(nstates, (int, np.integer)) or nstates < 1:
            raise ValueError('nstates must be a positive integer')
        if self.dimension == 0:
            raise ValueError('the response space is empty')
        nstates = min(nstates, self.dimension)
        if dense:
            e, x, y = self._solve_dense(nstates, tda)
        else:
            e, x, y = self._davidson(nstates, tda, conv_tol, max_cycle)
        p, m = self.products(x+y, x-y)
        if tda:
            p, m = self.products(x, x)
            residual = np.linalg.norm(.5*(p+m)-e[:, None]*x, axis=1)
        else:
            rx, ry = .5*(p+m)-e[:, None]*x, .5*(p-m)+e[:, None]*y
            residual = np.sqrt(np.sum(rx**2+ry**2, axis=1))
        return dict(energy=e, x=x, y=y, residual=residual, tda=bool(tda),
                    converged=residual < max(conv_tol, 1e-7)*3)

    def _solve_dense(self, nstates, tda):
        a, b = self.dense()
        u = self.basis()
        e, x, y = _small(a+b, a-b, nstates, tda)
        return e, x.T @ u.T, y.T @ u.T

    def _guess(self, n):
        # A small deterministic admixture couples all spatial symmetries.
        order = np.argsort(self.diag, kind='stable')
        rng = np.random.default_rng(7)
        weight = 1./(1.+self.diag)**2
        out = []
        for i in order:
            y = 1e-2*rng.standard_normal(self.size)*weight
            y[i] += 1.
            y = self.project(y)[0]
            for _ in range(2):
                for q in out:
                    y -= q*(q @ y)
            norm = np.linalg.norm(y)
            if norm > .1:
                out.append(y/norm)
            if len(out) == n:
                break
        return np.asarray(out)

    def _davidson(self, nstates, tda, tol, max_cycle):
        n = self.size
        guess = self._guess(min(self.dimension, nstates+max(4, nstates//2)))
        if len(guess) < nstates:
            return self._solve_dense(nstates, tda)

        # One orthonormal basis for X+Y and X-Y (X only for the TDA).
        space = max(60, 14*nstates)
        basis, plus, minus = np.zeros((3, 0, n))
        new = guess
        for _ in range(max_cycle):
            p, m = self.products(new, new)
            basis, plus, minus = (np.vstack(q) for q in ((basis, new), (plus, p), (minus, m)))
            e, x, y = _small(*(.5*(h+h.T) for h in (basis @ plus.T, basis @ minus.T)),
                             nstates, tda)
            u, v = (x+y).T, (x-y).T
            if tda:
                rx = .5*(u @ (plus+minus))-e[:, None]*(u @ basis)
                ry = np.zeros((0, n))
                norm = np.linalg.norm(rx, axis=1)
            else:
                ru = u @ plus-e[:, None]*(v @ basis)
                rv = v @ minus-e[:, None]*(u @ basis)
                rx, ry = .5*(ru+rv), .5*(ru-rv)
                norm = np.sqrt(np.sum(rx**2+ry**2, axis=1))
            todo = norm > tol
            if not todo.any() or len(basis) >= self.dimension:
                break
            if len(basis) > space:
                keep = _orthonormal(u if tda else np.vstack((u, v)), np.zeros((0, len(basis))))
                basis, plus, minus = keep @ basis, keep @ plus, keep @ minus
            d = self.diag-e[todo, None]
            trial = rx[todo]/np.where(abs(d) < 1e-2, np.where(d < 0, -1e-2, 1e-2), d)
            if not tda:
                trial = np.vstack((trial, ry[todo]/(self.diag+e[todo, None])))
            # The second projection keeps amplified round-off out of the null space.
            new = _orthonormal(self.project(trial), basis)
            new = _orthonormal(self.project(new), basis)
            if not len(new):
                break
        return e, x.T @ basis, y.T @ basis

    # ----------------------------------------------------------- properties
    def _density(self, x, y=None):
        """MO matrix gamma[p,q] = <0|E_pq|n> (triplet: spin-weighted E_pq)."""
        nc, no = self.nc, self.no
        d = np.zeros((self.nmo, self.nmo))
        d[range(nc), range(nc)] = 2.
        d[nc:no, nc:no] = self.dm1_host
        k, cx = self.unpack(x)
        g = np.zeros_like(d)
        beta = -1. if self.triplet else 1.
        if y is not None:
            zy, cy = self.unpack(y)
            k = k-zy.T
            if cy is not None:
                g[nc:no, nc:no] += (self.cas.excite(cy, beta) @ self.c0.ravel()
                                    ).reshape(self.na, self.na).T
        if cx is not None:
            g[nc:no, nc:no] += (self.cas.excite(cx, beta) @ self.c0.ravel()
                                ).reshape(self.na, self.na)
        return g+d @ k.T-k.T @ d

    def transition_dm(self, result, state=1):
        """AO gamma with <0|O|n> = sum_mn O_mn gamma_mn; ``state`` from 1."""
        n = _index(result, state)
        return self.mo @ self._density(result['x'][n], result['y'][n]) @ self.mo.T

    def nto(self, result, state=1, amplitude='x'):
        """Natural transition orbitals: (weights, hole, particle).

        ``amplitude`` 'x' or 'x+y' (as in ``nto_gpu``) uses the block hole =
        inactive+active, particle = active+virtual. 'full' decomposes the
        whole transition density with its de-excitation part, as ORCA does.
        The weights are squared singular values with unit sum.
        """
        if amplitude not in ('x', 'x+y', 'full'):
            raise ValueError("amplitude must be 'x', 'x+y' or 'full'")
        n = _index(result, state)
        x, y = result['x'][n], result['y'][n]
        holes, particles = self.mo, self.mo
        if amplitude == 'full':
            rho = self._density(x, y)
        else:
            holes, particles = self.mo[:, :self.no], self.mo[:, self.nc:]
            rho = self._density(x+y if amplitude == 'x+y' else x)[:self.no, self.nc:]
        u, w, vh = np.linalg.svd(rho, full_matrices=False)
        sign = np.sign(u[abs(u).argmax(axis=0), range(len(w))])
        total = np.sum(w**2)
        if total < 1e-20:
            raise ValueError('the one-electron transition density of this state vanishes')
        return w**2/total, holes @ (u*sign), particles @ (vh.T*sign)

    def moments(self, result):
        """Dipole transition moments and oscillator strengths of all states."""
        n = len(result['energy'])
        if self.triplet:
            return dict(dipole=np.zeros((n, 3)), velocity=np.zeros((n, 3)),
                        f_length=np.zeros(n), f_velocity=np.zeros(n))
        gamma = np.asarray([self.transition_dm(result, i+1) for i in range(n)])
        with self.mol.with_common_orig(gauge_origin(self.mol, 'mass')):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        grad = -self.mol.intor('int1e_ipovlp', comp=3)
        # int1e_ipovlp is <grad mu|nu> = -<mu|grad nu>.
        d = np.einsum('xpq,npq->nx', r, gamma)
        v = np.einsum('xpq,npq->nx', grad, gamma)
        e = result['energy']
        return dict(dipole=d, velocity=v, f_length=2/3*e*np.sum(d*d, axis=1),
                    f_velocity=2/3*np.sum(v*v, axis=1)/e)

    def property_gradient(self, op):
        """Coordinates of a real symmetric AO operator, <0|O|n> = g (X+Y)."""
        nc, no = self.nc, self.no
        o = self.mo.T @ op @ self.mo
        g = np.zeros_like(o)
        g[:, :nc] = 2*o[:, :nc]
        g[:, nc:no] = o[:, nc:no] @ self.dm1_host
        ci = np.tensordot(o[nc:no, nc:no].ravel(), self.w0, 1) if self.nci else None
        return self.pack(g-g.T, ci)

    def _solve(self, rhs, omega, tol, max_cycle):
        """u from (A+B) u - omega v = rhs, (A-B) v - omega u = 0, for all rows."""
        rhs = np.atleast_2d(rhs)
        size = np.maximum(np.linalg.norm(rhs, axis=1), 1e-14)
        basis, plus, minus = np.zeros((3, 0, self.size))
        ru, rv, todo = rhs, np.zeros_like(rhs), size > 1e-14
        u = np.zeros_like(rhs)
        d, near = self.diag, self.diag-omega
        near = np.where(abs(near) < 1e-2, 1e-2, near)
        for _ in range(max_cycle):
            if not todo.any():
                return u
            x, y = .5*(ru+rv)[todo]/near, .5*(ru-rv)[todo]/(d+omega)
            new = _orthonormal(self.project(np.vstack((x+y, x-y)) if omega else x), basis)
            new = _orthonormal(self.project(new), basis)
            if not len(new):
                break
            p, m = self.products(new, new if omega else new[:0])
            basis, plus = np.vstack((basis, new)), np.vstack((plus, p))
            n, b = len(basis), basis @ rhs.T
            small = basis @ plus.T
            small = .5*(small+small.T)
            if omega:
                minus = np.vstack((minus, m))
                h = basis @ minus.T
                small = np.block([[small, -omega*np.eye(n)], [-omega*np.eye(n), .5*(h+h.T)]])
                b = np.vstack((b, np.zeros_like(b)))
            t = np.linalg.solve(small, b).T
            u, v = t[:, :n] @ basis, t[:, n:] @ basis if omega else rv
            ru = rhs-t[:, :n] @ plus+omega*v
            if omega:
                rv = omega*u-t[:, n:] @ minus
            todo = np.sqrt(np.sum(ru**2+rv**2, axis=1)) > tol*size
        raise RuntimeError('response equations not converged: relative residuals '
                           f'{np.sqrt(np.sum(ru**2+rv**2, axis=1))/size}')

    def polarizability(self, omega=0., *, conv_tol=1e-7, max_cycle=200):
        """Real dipole polarizability tensor at the real frequency ``omega``."""
        if self.triplet or self.core is not None:
            raise ValueError('polarizability needs the full spin-conserving response')
        if not np.isscalar(omega) or not np.isfinite(omega) or np.iscomplexobj(omega):
            raise ValueError('omega must be a finite real number')
        with self.mol.with_common_orig(gauge_origin(self.mol, 'mass')):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        g = np.asarray([self.property_gradient(o) for o in r])
        u = self._solve(g, omega, conv_tol, max_cycle)
        alpha = 2*g @ u.T
        return .5*(alpha+alpha.T)


def refine(mc, tol=1e-8, max_cycle=8):
    """Copy of a CASSCF after Newton steps to a gradient norm below ``tol``.

    Response properties are first order in the remaining gradient. PySCF's
    first-order CASSCF often stops near 1e-6. The steps use A+B.
    """
    mc = copy.copy(mc)
    for _ in range(max_cycle):
        r = Response(mc, grad_tol=1e-2)
        if r.gradient_norm < tol:
            return mc
        g = r.pack(host(r.gfock-r.gfock.T), r._hci(r.c0) if r.nci else None)
        z, c = r.unpack(-r._solve(g, 0., 1e-3, 200)[0])
        mc.mo_coeff = r.mo @ scipy.linalg.expm(z-z.T)
        c = r.c0+c
        mc.ci = c/np.linalg.norm(c)
        h1, core = mc.get_h1eff()
        h2 = direct_spin1.absorb_h1e(host(h1), host(mc.get_h2eff()), r.na, r.cas.nelec, .5)
        mc.e_cas = float(np.vdot(mc.ci, direct_spin1.contract_2e(h2, mc.ci, r.na, r.cas.nelec)))
        mc.e_tot = mc.e_cas+float(core)
    raise RuntimeError(f'CASSCF refinement stopped at a gradient norm of {r.gradient_norm:.1e}')


def _index(result, state):
    if not isinstance(state, (int, np.integer)) or not 1 <= state <= len(result['energy']):
        raise ValueError(f"state must be between 1 and {len(result['energy'])}")
    return state-1


def run(mc, nstates=5, *, tda=False, triplet=False, core=None, dense=False, conv_tol=1e-6,
        max_cycle=100, **kwargs):
    """MC-RPA (``tda=True``: MC-TDA) excitations of a converged CASSCF.

    Returns a dict with energies (Eh), eigenvectors, residuals, transition
    moments, strengths and the :class:`Response` object under 'response'.
    """
    response = Response(mc, triplet=triplet, core=core, **kwargs)
    result = response.kernel(nstates, tda=tda, dense=dense, conv_tol=conv_tol,
                             max_cycle=max_cycle)
    if not result['converged'].all():
        lib.logger.warn(mc, 'MC-RPA roots not converged: residuals %s', result['residual'])
    result.update(response.moments(result), response=response)
    return result


def polarizability(mc, omega=0., *, conv_tol=1e-7, max_cycle=200, **kwargs):
    """Static or dynamic CASSCF dipole polarizability (a.u.)."""
    return Response(mc, **kwargs).polarizability(omega, conv_tol=conv_tol, max_cycle=max_cycle)
