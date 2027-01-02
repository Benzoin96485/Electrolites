"""Field differentiation of relaxed conventional and RI-MP2 nuclear gradients."""
from itertools import combinations_with_replacement
from types import SimpleNamespace

import numpy as np

from ._mp2_vcd import (
    _fock,
    _jk,
    _mp2_eri,
    _one_body,
    _pair_sym,
    _Response,
    _rotate,
    _transform,
)
from ._mp2_vcd_hessian import Curvature, pair_density
from ._population import host


def _fit(mf, auxbasis, moving):
    if auxbasis is None:
        return None
    from ._mp2_ri_response import Interactions
    return Interactions(mf, auxbasis, moving)


def _comm(a, b):
    return a @ b-b @ a


class Static(_Response):
    """Orthonormal frame C exp(K). Only rotations between subspaces are solved."""

    def __init__(self, mf, frozen, hessian, nuclear, *, work_arrays=22, interactions=None,
                 c_os=1., c_ss=1.):
        if hessian and interactions is not None:
            raise NotImplementedError('RI-MP2 spectra require an external Cartesian Hessian')
        super().__init__(mf, frozen, hessian, work_arrays=work_arrays, interactions=interactions,
                         c_os=c_os, c_ss=c_ss)
        self.dip = self.c.T @ self.xp.asarray(self.mol.intor('int1e_r', 3)) @ self.c
        self.full = self.d0+self.relaxed
        self.nuclear = nuclear
        if nuclear:
            self._nuclear_data(hessian)
            self.gamma = pair_density(self, .5*self.d0+self.relaxed, self.tau)

    def _nuclear_data(self, hessian):
        from pyscf import scf

        mol, c, xp = self.mol, self.c, self.xp
        grad = scf.RHF(mol).nuc_grad_method()
        hd = grad.hcore_generator(mol)
        ds = -xp.asarray(mol.intor('int1e_ipovlp', 3))
        dr = -xp.asarray(mol.intor('int1e_irp', 9)).reshape(3, 3, len(c), len(c))
        dr = dr.transpose(1, 0, 3, 2)
        if self.interactions is None:
            self.ip = ip = -xp.asarray(mol.intor('int2e_ip1', 3, aosym='s1'))
        self.slices = mol.aoslice_by_atom()[:, 2:]
        frame, core, dip = [], [], []
        if hessian:
            cur = Curvature(self)
        for atom, (p, q) in enumerate(self.slices):
            hcore = xp.asarray(hd(atom))
            for axis in range(3):
                b = c.T @ ds[axis, p:q].T @ c[p:q]
                frame.append(b)
                core.append(c.T @ hcore[axis] @ c-b.T @ self.h-self.h @ b)
                left = c[p:q].T @ dr[axis, :, p:q] @ c-b.T @ self.dip
                dip.append(left+left.swapaxes(-2, -1))
                if hessian:
                    self._nuclear(atom, axis, hcore, ip, ds, cur)
        self.b, self.dh, self.dv = map(xp.stack, (frame, core, dip))
        if hessian:
            self.hessian, self.hess_error = cur.kernel()

    def operators(self, direction):
        """Linear nuclear perturbation in a parallel transported AO frame."""
        xp, c = self.xp, self.c
        u = xp.asarray(direction.ravel())
        b = xp.tensordot(u, self.b, axes=1)
        h = xp.tensordot(u, self.dh, axes=1)
        r = xp.tensordot(u, self.dv, axes=1)
        if self.interactions is None:
            count = self.slices[:, 1]-self.slices[:, 0]
            velocities = xp.asarray(np.repeat(direction, count, axis=0))
            left = xp.einsum('ix,xijkl->ijkl', velocities, self.ip)
            g = _pair_sym(_transform(left, [c]*4))
        else:
            g = self.interactions.derivative(direction)
        return b, h, r, g-_rotate(self.g, b)

    def _density(self, result, cross=(), multiplicity=1):
        """Differentiate both adjoint equations in moving (noncanonical) MOs."""
        a, i, k, o, xp = self.a, self.i, self.k, self.o, self.xp
        p = xp.zeros_like(self.p)
        w = xp.zeros_like(self.p)
        # The occupied and virtual Fock blocks are matrices after a
        # perturbation. Their commutators enter the differentiated equations.
        terms = [(result, self, 1), *((x, y, multiplicity) for x, y in cross)]
        for left, right, factor in [*terms, (self, result, 1)]:
            tau, t, g = left.tau, right.t, _mp2_eri(right.g)
            if factor > 1:
                tau = tau*factor
            p[i, i] -= 2*xp.einsum('ikab,jkab->ij', tau, t)
            p[a, a] += 2*xp.einsum('ijac,ijbc->ab', tau, t)
            w[:, a] += 4*xp.einsum('ijab,pibj->pa', tau, g[:, i, a, i])
            w[:, i] += 4*xp.einsum('ijab,apbj->pi', tau, g[a, :, a, i])
        rhs = .5*(w-w.T)
        for left, right, factor in terms:
            rhs += factor*_comm(left.f, right.relaxed)
        if self.frozen:
            p[i, k] = -rhs[i, k]/(self.e[i, None]-self.e[k])
            p[k, i] = p[i, k].T
        rhs += 2*_jk(self.g, p, xp)
        for left, right, factor in terms:
            rhs += 2*factor*_jk(left.g, right.relaxed, xp)
        p[a, o] = self._solve(rhs[a, o], False)
        p[o, a] = p[a, o].T
        result.relaxed = p

    def first(self, v, *, pair=True, eri=None):
        """Response to a one-body and optional two-body perturbation."""
        z, _, f = self.orbitals(v if eri is None else v+_fock(eri, self.o, self.xp))
        g = _rotate(self.g, z)
        if eri is not None:
            g += eri
        t = self.amplitudes(self._pair(g), f)
        x = SimpleNamespace(v=v, z=z, f=f, g=g, t=t, tau=self.weight(t), eri=eri)
        self._density(x)
        x.d = x.relaxed+_comm(z, self.full)
        if self.nuclear and pair:
            # Half the frame derivative is shared between the two field orders.
            x.gamma = pair_density(self, x.relaxed, x.tau)-.5*_rotate(self.gamma, z)
        return x

    def second(self, x, y, *, pair=True, mixed=None):
        """Include both mixed products, even for two equal field directions."""
        xp, i, a = self.xp, self.i, self.a
        cross = [(x, y), (y, x)]
        h = xp.zeros_like(self.h) if mixed is None else mixed.copy()
        g = xp.zeros_like(self.g)
        for lft, rgt in cross:
            h += _comm(lft.v+.5*_comm(self.h, lft.z), rgt.z)
            # An explicit integral derivative carries full weight. Only
            # the rotation of the original integrals has weight one half.
            dg = lft.g if lft.eri is None else lft.g+lft.eri
            g += .5*_rotate(dg, rgt.z)
        z, _, f = self.orbitals(h+_fock(g, self.o, xp))
        g += _rotate(self.g, z)
        rhs = self._pair(g).copy()
        for lft, rgt in cross:
            rhs += _one_body(lft.f, rgt.t, i, a, xp)
        t = self.amplitudes(rhs, f)
        xy = SimpleNamespace(z=z, f=f, g=g, t=t, tau=self.weight(t))
        self._density(xy, cross)
        # Transform the densities back to the original orthonormal basis.
        d = xy.relaxed+_comm(z, self.full)
        for lft, rgt in cross:
            d += _comm(lft.z, .5*(rgt.d+rgt.relaxed))
        xy.d = d
        if not self.nuclear or not pair:
            return xy
        gamma = pair_density(self, xy.relaxed, xy.tau)
        gamma -= _rotate(self.gamma, z)
        for lft, rgt in cross:
            gamma -= _rotate(lft.gamma, rgt.z)
        xy.gamma = gamma
        return xy

    def _forces(self, d, gamma, terms):
        """Contract static field densities with the three nuclear AO derivatives."""
        xp, c = self.xp, self.c
        derivative = xp.einsum('rij,ij->r', self.dh, d)
        for field, density in terms:
            derivative += xp.einsum('rij,ij->r', field, density)
        # Four equivalent bra/ket terms and the connection of the nuclear frame.
        if self.interactions is not None:
            metric = xp.zeros_like(self.h)
            for eri, pair in zip(self.g, gamma, strict=True):
                metric += eri.reshape(len(c), -1) @ pair.reshape(len(c), -1).T
            derivative -= 4*xp.einsum('rij,ij->r', self.b, metric)
            return -derivative.reshape(-1, 3)-self.interactions.gradient(gamma)
        metric = 4*self.g.reshape(len(c), -1) @ gamma.reshape(len(c), -1).T
        derivative -= xp.einsum('rij,ij->r', self.b, metric)
        ao = _transform(gamma, [c.T]*4)
        for atom, (p, q) in enumerate(self.slices):
            derivative[3*atom:3*atom+3] += 4*xp.einsum(
                'xpqrs,pqrs->x', self.ip[:, p:q], ao[p:q])
        return -derivative.reshape(-1, 3)

    def kernel(self):
        xp = self.xp
        fields = [self.first(v) for v in self.dip]
        alpha = -xp.einsum('xij,yij->xy', self.dip, xp.stack([r.d for r in fields]))
        beta = xp.zeros((3, 3, 3))
        if self.nuclear:
            da = xp.zeros((self.mol.natm, 3, 3, 3))
        for x, y in combinations_with_replacement(range(3), 2):
            xy = self.second(fields[x], fields[y])
            beta[:, x, y] = beta[:, y, x] = -xp.einsum('xij,ij->x', self.dip, xy.d)
            if self.nuclear:
                terms = [(self.dv[:, x], fields[y].d), (self.dv[:, y], fields[x].d)]
                da[:, :, x, y] = da[:, :, y, x] = self._forces(xy.d, xy.gamma, terms)
            del xy
        alpha, beta = host(alpha), host(beta)
        asym = (float(abs(alpha-alpha.T).max()), float(abs(beta-beta.swapaxes(0, 1)).max()))
        if not np.all(np.isfinite(asym)) or max(asym) > 1.e-6:
            raise RuntimeError(f'asymmetric MP2 response ({asym})')
        moment = self.mol.atom_charges() @ self.mol.atom_coords()
        moment -= host(xp.einsum('pq,xpq->x', self.full, self.dip))
        data = dict(dipole=moment, alpha=.5*(alpha+alpha.T),
                    beta=(beta+beta.transpose(1, 0, 2)+beta.transpose(1, 2, 0))/3,
                    alpha_asymmetry=asym[0], beta_asymmetry=asym[1],
                    frozen=self.frozen, e_corr=self.emp2, response_residual=self.residual,
                    canonical_residual=self.canonical, backend='cpu' if xp is np else 'gpu')
        if self.nuclear:
            data['derivative'] = host(da)
        if hasattr(self, 'hessian'):
            data.update(hessian=self.hessian, hessian_asymmetry=self.hess_error)
        return data
