"""One-electron CASPT2-K response including the CASCI vector.

Hold the input orbitals fixed. Reverse the contractions through the active
density, fitted operators and the truncated external subspaces, then solve
for a same-spin CASCI multiplier. See docs/M5_CASPT2K_CASCI.md.
"""
from math import comb
from types import SimpleNamespace

import numpy as np
from pyscf.fci import direct_spin1, spin_op
from scipy import linalg, sparse

from electrolites import caspt2_gpu as C
from electrolites import caspt2k as K
from electrolites import caspt2k_response as R
from electrolites import fic_nevpt_relax as maps
from electrolites._caspt2k_metric import MetricResponse
from electrolites._population import host
from electrolites.mrpt2_ref import embed_ci

__all__ = ['CASCIProperties']


def _check_memory(pt, max_memory):
    dims = pt._data.dims
    n, nc = sum(dims.values()), dims['c']
    na, nb = pt.mc.nelecas
    if n >= 64 or pt.ci.size > 2000:
        raise NotImplementedError('CASCI response requires <64 correlated orbitals '
                                  'and at most 2000 active determinants')
    ndet = comb(n, na+nc)*comb(n, nb+nc)
    nraw = sum(s.m*s.next for s in pt._subs)
    # Sparse E maps, raw supports, active Hamiltonian and operator images.
    mb = 8.e-6 * (32*n*n*ndet + 12*pt.ci.size**2 + 32*nraw*pt.ci.size + 8*n**4)
    if mb > max_memory:
        raise MemoryError(f'CASPT2-K CASCI response needs about {mb:.1f} MB for '
                          f'{ndet} correlated determinants (max_memory={max_memory} MB)')


def _resolvent(h, g, ci, nelec, gap_tol):
    """Inverse of H-E in the spin block orthogonal to the selected state."""
    n, k = len(h), ci.size
    c = ci.ravel()
    addr, matrix = direct_spin1.pspace(h, g, n, nelec, np=k)
    order = np.argsort(addr)
    matrix = matrix[np.ix_(order, order)]
    e = c @ matrix @ c
    residual = np.linalg.norm(matrix @ c-e*c)
    if abs(c @ c-1.) > 1.e-9 or residual > 1.e-8:
        raise ValueError('expected a converged CASCI eigenstate of the PT integrals, '
                         f'residual {residual:.3g} Eh')
    s2 = np.array([spin_op.contract_ss(a, n, nelec).ravel()
                   for a in np.eye(k).reshape((k,)+ci.shape)])
    spin = c @ s2 @ c
    if np.linalg.norm(s2 @ c-spin*c) > 1.e-8:
        raise ValueError('expected a spin eigenstate')
    w, u = np.linalg.eigh(s2)
    v = u[:, abs(w-spin) < 1.e-7]
    v = v @ linalg.null_space((c @ v)[None])
    w, u = np.linalg.eigh(v.T @ matrix @ v)
    w -= e
    gap = np.min(abs(w), initial=np.inf)
    if gap <= gap_tol:
        raise ValueError(f'near-degenerate same-spin CASCI roots, gap {gap:.3g} Eh')
    basis = v @ u
    return (basis/w) @ basis.T, gap


def _strings_adjoint(pt, gradients, d):
    """Adjoints of D and <E E> from the two packed coefficient matrices."""
    n, u = len(d), pt.fit_rotation
    t, v = np.tril_indices(n)
    a = np.zeros((n,)*4)
    gd, gee = np.zeros_like(d), np.zeros_like(a)
    for sign, (_, gx) in gradients.items():
        a[t[:, None], v[:, None], t, v] = gx
        b = .5*sign*(a + a.swapaxes(0, 1))
        b = b + b.swapaxes(2, 3)
        gd -= sign*np.einsum('tuvu->tv', b)
        gee -= b
    gee = np.einsum('abcd,ia,jb,kc,ld->ijkl', gee, u, u, u, u, optimize=True)
    gd = u @ gd @ u.T - 2.*np.einsum('ijkl,kl->ij', gee, d)
    return gd, gee


def _occupation_adjoint(d, f, u, torque, axes):
    """Response of natural fitting orbitals to the CI density."""
    occ, vec = np.linalg.eigh(d)
    occ, vec = occ[::-1], vec[:, ::-1]
    # Across occupation groups the natural eigenvectors move with D.
    # Inside each group the tie-breaking projected Fock also rotates.
    ff = u.T @ f @ u
    total = torque + ff @ axes - axes @ ff
    rot = vec.T @ u
    grad = rot @ total @ rot.T
    gaps = occ[None, :] - occ[:, None]
    i = 0
    while i < len(d):
        end = i+1
        while end < len(d) and occ[i]-occ[end] < 1.e-4:
            end += 1
        gaps[i:end, i:end] = 0.
        i = end
    g = np.divide(grad, gaps, out=np.zeros_like(grad), where=gaps != 0.)
    return vec @ R._sym(g) @ vec.T


class _Block:
    """Raw determinant map for a subcase in the solver's original order."""

    def __init__(self, pt, sub, raw_map, addresses, metric_tol):
        self.sub = sub
        xp = pt.xp
        tr, _ = pt._raw_transform(sub, pt.mc.ncas)
        raw = (raw_map @ pt.ci.ravel()).reshape(sub.next, sub.m, addresses.shape[1])
        packed = tr @ raw
        vals, vecs = np.linalg.eigh(packed[0] @ packed[0].T)
        cut = pt._lindep()[0]
        self.margin = np.min(abs(vals-cut))
        if self.margin <= metric_tol:
            raise ValueError(f'{sub.name} overlap near the rank cutoff, margin {self.margin:.3g}')
        keep = vals > cut
        if keep.sum() != sub.rank:
            raise ArithmeticError(f'{sub.name} contracted rank mismatch')
        self.raw = xp.asarray(raw)
        self.basis = sub.W.T @ self.raw
        self.kept = xp.asarray(tr.T @ vecs[:, keep])
        self.drop = xp.asarray(tr.T @ vecs[:, ~keep])
        # Rows of the raw transform are orthogonal, with norms 1 or sqrt(2).
        dual = tr / np.sum(tr**2, axis=1)[:, None]
        self.left = xp.asarray(vecs[:, keep].T @ dual)
        self.gap = xp.asarray(vals[keep][None, :] - vals[~keep, None])
        self.map = maps._device(raw_map, xp)
        self.addresses = xp.asarray(addresses)

    def add(self, pt, raw, psi):
        self.coeff = pt._gather(raw, self.sub).T
        psi[self.addresses] = (self.coeff[:, None, :] @ self.raw)[:, 0, :]

    def pullback(self, residual):
        """(dR) x plus discarded-kept mixing of the packed Gram matrix."""
        q = residual[self.addresses][:, :, None]
        q -= self.basis.swapaxes(1, 2) @ (self.basis @ q)
        direct = self.coeff[:, :, None] @ q.swapaxes(1, 2)
        if self.drop.shape[1]:
            cross = (self.drop.T @ self.raw @ direct.swapaxes(1, 2) @ self.left.T) / self.gap
            ds = self.drop @ cross @ self.kept.T
            direct += (ds+ds.swapaxes(1, 2)) @ self.raw
        return self.map.T @ direct.ravel()


class _Relaxation(MetricResponse):
    """Differentiate the moving raw vectors at fixed canonical coordinates."""

    def __init__(self, pt, gap_tol, metric_tol, max_memory):
        _check_memory(pt, max_memory)
        _, scaled, diagonal = pt._lindep()
        if scaled or diagonal:
            raise ValueError('CASCI response requires an unscaled metric without diagonal screening')
        super().__init__(pt, False)
        dims, xp = pt._data.dims, pt.xp
        n, nc, na = sum(dims.values()), dims['c'], dims['a']
        self.active = a = slice(nc, nc+na)
        self.ha, self.ga, self.dm = pt._active_hamiltonian(pt.ci)
        self.inverse, self.gap = _resolvent(self.ha, self.ga, pt.ci, pt.mc.nelecas, gap_tol)
        self.margin = np.inf
        ids, ne = embed_ci(np.arange(1, pt.ci.size+1).reshape(pt.ci.shape),
                           nc, na, pt.mc.nelecas, n)
        address = np.flatnonzero(ids)
        embed = address[np.argsort(ids.ravel()[address])]
        self.embed = xp.asarray(embed)
        links = maps._excitations(n, ne)
        self.blocks = []
        shapes = {p: C._shape(p, dims) for p in pt._V}
        space = SimpleNamespace(data=pt._data, shapes=shapes)
        self.masks = {k: np.zeros(ids.size, bool) for k in ('+', '-')}
        for sub in pt._subs:
            # Obtain the labels on the host even for a device solve.
            local = next(s for s in C._subcases(sub.cls, na, nc, dims['v']) if s.name == sub.name)
            patterns = maps._patterns(space, local)
            matrix, support = maps._raw_map(links, embed, patterns)
            block = _Block(pt, sub, matrix, support, metric_tol)
            self.margin = min(self.margin, block.margin)
            if not sub.rank:
                continue
            self.blocks.append(block)
            if sub.cls in K.SECTOR:
                self.masks[K.SECTOR[sub.cls]][support] = True
        self.links = maps._device(sparse.vstack(list(links.values()), format='csr'), xp)
        self.masks = {k: xp.asarray(v) for k, v in self.masks.items()}
        if pt._data.L is None:
            self.eri = pt._data.eri
        else:
            c = pt.mo_coeff[:, pt.nfrozen:]
            factors = pt._data.L.gdf.lmo(c, c).reshape(n*n, -1)
            self.eri = (factors @ factors.T).reshape((n,)*4)
        self.f = pt._data.tensors['f']
        self.intra = xp.zeros_like(self.f)
        for part in (slice(0, nc), a, slice(a.stop, n)):
            self.intra[part, part] = self.f[part, part]
        self.c0 = xp.zeros(ids.size)
        self.c0[self.embed] = xp.asarray(pt.ci.ravel())
        self.h0 = self._hamiltonian(self._images(self.c0))
        self.gradient = xp.zeros(pt.ci.size)
        self.center = xp.zeros((na, na))
        self.transition = xp.zeros_like(self.f)

    def _images(self, psi):
        n = len(self.f)
        return (self.links @ psi).reshape(n, n, -1)

    def _hamiltonian(self, q):
        return maps._action(self.pt.xp, self.links, q[None], self.pt._data.tensors['h1'],
                            self.eri)[0]

    def add(self, raw, weight, coupled, linear):
        super().add(raw, weight, coupled, linear)
        pt, a = self.pt, self.active
        xp = pt.xp
        psi = xp.zeros_like(self.c0)
        for block in self.blocks:
            block.add(pt, raw, psi)
        q = self._images(psi)
        # Scalar reference subtractions drop out of the normal residual.
        rho = xp.einsum('pq,pqd->d', self.f if coupled else self.intra, q)
        self.center -= weight * (psi @ psi) * self.f[a, a]
        for key, select in self.masks.items():
            delta = xp.asarray(pt._sector[key][0]) - self.f[a, a]
            rho[select] += xp.einsum('pq,pqd->d', delta, q[a, a][:, :, select])
            self.center -= weight * (psi[select] @ psi[select]) * delta
        if linear:
            rho += self.h0
            self.gradient += 2.*weight*self._hamiltonian(q)[self.embed]
            o = q @ self.c0
            self.transition += weight*(o+o.T)
        for block in self.blocks:
            self.gradient += 2.*weight*block.pullback(rho)
        return q

    def correction(self, derivative, fit, adjoints):
        """Return the additional active density from the same-spin multiplier."""
        pt, a, d = self.pt, self.active, self.dm
        n, u = len(d), pt.fit_rotation
        gradients, torque, axes = adjoints
        gd, gee = _strings_adjoint(pt, gradients, d)
        # h_act and the active ERIs are fixed. The ordinary Fock responds
        # through J-K/2. The direct reference-to-first-order term does not.
        gf = derivative - host(self.transition)
        gf[a, a] += 2.*gradients[1][0] + u @ axes @ u.T - fit
        gd += host(maps._jk(pt.xp, self.eri, pt.xp.asarray(gf))[a, a] + self.center)
        if pt.active_basis == 'natural':
            gd += _occupation_adjoint(d, host(self.f[a, a]), u, torque, axes)
        # Reverse K- = -D h - g.(<E E> - delta D), K+ = 2 f + K-.
        z = gradients[1][0] + gradients[-1][0]
        self.fock_adjoint, self.kminus_adjoint = gf, z
        d2 = -np.einsum('tu,uvwx->tvwx', z, self.ga)
        gd -= z @ self.ha + np.einsum('tvvx->tx', d2)
        gee += d2

        # <E_tu E_vw> = (E_ut c).T (E_vw c)
        e = sparse.vstack(list(maps._excitations(n, pt.mc.nelecas).values()), format='csr')
        t = (e @ pt.ci.ravel()).reshape(n*n, -1)
        g = gee.swapaxes(0, 1).reshape(n*n, n*n)
        rhs = host(self.gradient) + 2.*R._sym(gd).ravel() @ t
        rhs += e.T @ ((g+g.T) @ t).ravel()
        self.z = -self.inverse @ rhs
        return R._sym((t @ self.z).reshape(n, n))


class CASCIProperties(R.FixedReferenceProperties):
    """One-body derivative with CI response, fixed molecular orbitals."""

    def __init__(self, pt, *, gap_tol, metric_tol, max_memory):
        for value in (gap_tol, metric_tol, max_memory):
            if (isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer))
                    or not np.isfinite(value) or value <= 0.):
                raise ValueError('gap_tol, metric_tol and max_memory must be positive and finite')
        self._params = gap_tol, metric_tol, max_memory
        super().__init__(pt)

    def _densities(self, pt):
        response = _Relaxation(pt, *self._params)
        result = R._densities(pt, False, response)
        self.casci_gap, self.metric_margin = response.gap, response.margin
        self.ci_multiplier = response.z.reshape(pt.ci.shape)
        return result
