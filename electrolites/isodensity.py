"""Isodensity-DROP: the level set of the electron density as a molecular cavity.

``Isodensity`` offers the interface of ``drop.SvdW`` for S = -ln(rho/rho0), which
has the same zero level, gradient on the surface and Lagrange multipliers as the
published S = 1-rho/rho0, but is well scaled far from the surface. ``build``
projects the Lebedev points of the atomic spheres onto it. The adjoint of the
surface gives nuclear derivatives at a fixed density matrix and, by ``response``,
the Fock matrix of the density dependence. Equations: ``docs/M3_CAVITY_TERMS.md``.
"""
import numpy as np

from . import drop
from ._population import host

#: density of the surface in atomic units
DENSITY = 1e-3
#: numbers per array in one block of points times orbitals
BLOCK = 20_000_000
#: positions of the xx, xy, ... components of the second and third derivatives
SECOND = np.array([[4, 5, 6], [5, 7, 8], [6, 8, 9]])
THIRD = np.array([[[10, 11, 12], [11, 13, 14], [12, 14, 15]],
                  [[11, 13, 14], [13, 16, 17], [14, 17, 18]],
                  [[12, 14, 15], [14, 17, 18], [15, 18, 19]]])


class Isodensity:
    """S = -ln(rho/rho0) of an AO density matrix.

    bulge : distance (bohr) from the atomic spheres that is searched for further
        solutions of an anchor.
    Nuclei with an effective core potential lack density. As published, their
    interior is filled within half the sphere radius, at most 2 bohr.
    """
    bulge = 3.
    depth = np.inf

    def __init__(self, mol, dm, radii, rho0=DENSITY, xp=np):
        self.mol, self.xp = mol, xp
        dm = xp.asarray(dm)
        if dm.shape != (mol.nao, mol.nao):
            raise ValueError('an isodensity surface needs a total AO density matrix')
        if dm.dtype.kind == 'c':
            raise NotImplementedError('real densities only')
        if not xp.isfinite(dm).all():
            raise ValueError('the AO density matrix must be finite')
        if not (np.isfinite(rho0) and rho0 > 0.):
            raise ValueError('the density of the surface must be positive')
        self.dm = .5*(dm+dm.T)
        self.centers, self.radii = drop.checked(mol.atom_coords(), radii)
        self.rho0 = float(rho0)
        self.core = np.flatnonzero([mol.atom_nelec_core(i) for i in range(mol.natm)])
        self.fill = np.minimum(.5*self.radii[self.core], 2.)
        self._opt = None

    def _blocks(self, n, words):
        """Slices for arrays of points times atoms, as in ``drop.SvdW``."""
        step = max(1, drop.BLOCK//(words*len(self.radii)))
        return [slice(i, min(i+step, n)) for i in range(0, n, step)]

    def _orbitals(self, r, deriv):
        """Yield (slice, AO values and derivatives (component, point, AO))."""
        words = self.mol.nao*((deriv+1)*(deriv+2)*(deriv+3)//6)
        step = max(16, BLOCK//words)
        for i in range(0, len(r), step):
            block = slice(i, i+step)
            if self.xp is np:
                kind = 'cart' if self.mol.cart else 'sph'
                ao = self.mol.eval_gto(f'GTOval_{kind}_deriv{deriv}', r[block])
            else:
                from gpu4pyscf.dft import numint
                if self._opt is None:
                    self._opt = numint._GDFTOpt.from_mol(self.mol)
                ao = numint.eval_ao(self.mol, self.xp.asarray(r[block]), deriv=deriv,
                                    gdftopt=self._opt)
            yield block, ao.reshape(-1, len(r[block]), self.mol.nao)

    def _filled(self, r, rho, g=None, h=None):
        """Add the filling (rho0 units of 100(1-d/X)^5) of the cores with an ECP."""
        for a, x in zip(self.core, self.fill):
            d = r-self.centers[a]
            rho_a = np.maximum(np.linalg.norm(d, axis=1), 1e-10)
            i = np.flatnonzero(rho_a < x)
            if not len(i):
                continue
            t, e = 1.-rho_a[i]/x, d[i]/rho_a[i, None]
            f1 = -500.*self.rho0*t**4/x
            rho[i] += 100.*self.rho0*t**5
            if g is not None:
                g[i] += f1[:, None]*e
                ee = e[:, :, None]*e[:, None]
                h[i] += ((2000.*self.rho0*t**3/x**2)[:, None, None]*ee
                         +(f1/rho_a[i])[:, None, None]*(np.eye(3)-ee))

    def _density(self, r):
        """Density with its gradient and Hessian."""
        out = np.empty((10, len(r)))
        for b, ao in self._orbitals(r, 2):
            c = ao[:4] @ self.dm
            rho = 2.*self.xp.einsum('cgi,gi->cg', ao, c[0])
            rho[0] *= .5
            for x in range(3):
                for y in range(x, 3):
                    rho[SECOND[x, y]] += 2.*self.xp.einsum('gi,gi->g', ao[1+x], c[1+y])
            out[:, b] = host(rho)
        return out[0], out[1:4].T.copy(), out[SECOND].transpose(2, 0, 1).copy()

    def value(self, r):
        rho = np.empty(len(r))
        for b, ao in self._orbitals(r, 0):
            rho[b] = host(self.xp.einsum('gi,gi->g', ao[0] @ self.dm, ao[0]))
        self._filled(r, rho)
        return -np.log(np.maximum(rho, 1e-200)/self.rho0)

    def jet(self, r):
        """Value, gradient and Hessian at the points r."""
        rho, g, h = self._density(r)
        self._filled(r, rho, g, h)
        rho = np.maximum(rho, 1e-200)
        g = -g/rho[:, None]
        h = g[:, :, None]*g[:, None]-h/rho[:, None, None]
        return -np.log(rho/self.rho0), g, h

    def _linear(self, r, s0, g0, h0):
        """Weights of the density, its gradient and Hessian for those of S."""
        for a, x in zip(self.core, self.fill):
            if (np.linalg.norm(r-self.centers[a], axis=1) < x).any():
                raise RuntimeError('the isodensity surface enters the core region of an atom '
                                   'with an effective core potential; lower the density')
        rho, g, h = self._density(r)
        hg = np.einsum('gxy,gy->gx', h0, g)
        a = (-s0+(np.einsum('gx,gx->g', g0, g)+np.einsum('gxy,gxy->g', h0, h))/rho
             -2.*np.einsum('gx,gx->g', hg, g)/rho**2)/rho
        return a, (2.*hg/rho[:, None]-g0)/rho[:, None], -h0/rho[:, None, None]

    def _mixed(self, ao, weights):
        """psi = (a/2+b.grad+c:grad grad)phi and chi_x = c_xy grad_y phi."""
        xp = self.xp
        a, b, c = (xp.asarray(w) for w in weights)
        psi = .5*a[:, None]*ao[0]+xp.einsum('gx,xgi->gi', b, ao[1:4])
        for x in range(3):
            for y in range(3):
                psi += c[:, x, y, None]*ao[SECOND[x, y]]
        return psi, xp.einsum('gxy,ygi->xgi', c, ao[1:4])

    def contract(self, r, s0, g0, h0):
        """Derivative of s0 S + g0.grad S + h0:grad grad S for moving atoms.

        As ``drop.SvdW.contract``, at a fixed density matrix. The level set does
        not depend on the radii.
        """
        xp = self.xp
        atoms, point = np.zeros_like(self.centers), np.empty_like(r)
        weights = self._linear(r, s0, g0, h0)
        slices = self.mol.aoslice_by_atom()[:, 2:]
        for block, ao in self._orbitals(r, 3):
            w = [x[block] for x in weights]
            psi, chi = self._mixed(ao, w)
            c0, cpsi, cchi = ao[0] @ self.dm, psi @ self.dm, chi @ self.dm
            a, b, c = (xp.asarray(x) for x in w)
            for z in range(3):
                dpsi = .5*a[:, None]*ao[1+z]
                for x in range(3):
                    dpsi += b[:, x, None]*ao[SECOND[z, x]]
                    for y in range(3):
                        dpsi += c[:, x, y, None]*ao[THIRD[z, x, y]]
                t = 2.*(dpsi*c0+ao[1+z]*cpsi)
                for x in range(3):
                    t += 4.*ao[SECOND[z, x]]*cchi[x]
                point[block, z] = host(t.sum(axis=1))
                t = host(t.sum(axis=0))
                atoms[:, z] -= [t[i:j].sum() for i, j in slices]
        return atoms, point, np.zeros_like(self.radii)

    def fock(self, r, s0, g0, h0):
        """Derivative of the same contraction with respect to the density matrix."""
        out = self.xp.zeros_like(self.dm)
        weights = self._linear(r, s0, g0, h0)
        for block, ao in self._orbitals(r, 2):
            psi, chi = self._mixed(ao, [x[block] for x in weights])
            out += psi.T @ ao[0]
            for x in range(3):
                out += chi[x].T @ ao[1+x]
        return out+out.T


def build(mol, dm, radii, points=302, *, rho0=DENSITY, xp=np, **settings):
    """Isodensity surface of an AO density (total), see ``drop.build``.

    radii : radii (bohr) of the spheres that carry the anchors.
    rho0 : density of the surface in atomic units.
    """
    return drop.project(Isodensity(mol, dm, radii, rho0, xp), points, **settings)
