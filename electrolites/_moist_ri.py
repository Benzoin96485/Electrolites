"""Coulomb-fit point potentials and their moving-basis derivatives."""
import numpy as np
from scipy.linalg import solve_triangular

from pyscf import df, gto, lib

from ._population import host


def _basis(mf, settings):
    """Select the same auxiliary functions as the Coulomb-only fit."""
    if settings.get('esp') != 'ri':
        return
    if not getattr(mf, 'only_dfj', False) or getattr(mf, 'with_df', None) is None:
        raise ValueError("ESP ri needs density_fit(..., only_dfj=True) before moist.attach")
    names = [c.__name__ for c in type(mf).__mro__]
    if any('ROHF' in name or 'ROKS' in name for name in names):
        raise NotImplementedError('ESP ri requires a restricted closed shell or unrestricted SCF')
    aux = mf.with_df.auxbasis
    if aux is None:
        raise ValueError('specify the RI-J auxiliary basis on density_fit')
    if settings.get('ri_auxbasis') is not None and settings['ri_auxbasis'] != aux:
        raise ValueError('RI-J and ESP ri must share the auxiliary basis')
    settings['ri_auxbasis'] = aux


class Fit:
    """Two whitened factors for the density-to-point map and its transpose."""

    def __init__(self, solvent):
        self.mol = mol = solvent.mol
        self.aux = aux = df.addons.make_auxmol(mol, solvent.ri_auxbasis)
        self.coords = solvent._host['grid_coords']
        self.exponent = solvent._exponent
        self.xp = xp = solvent._xp
        n, m, k = mol.nao, aux.nao, len(self.coords)
        tri = n*(n+1)//2
        # Bound the largest in-core host factors and the metric factorization.
        words = 2*m*(tri+k)+3*m*m
        if words*8.e-6 > solvent.max_memory:
            raise MemoryError(f'ESP ri in-core fit requires about {words*8.e-6:.1f} MB')
        self.low = np.linalg.cholesky(aux.intor('int2c2e', hermi=1))
        b = df.incore.aux_e2(mol, aux, intor='int3c2e', aosym='s2ij')
        self.ao = xp.asarray(solve_triangular(self.low, b.T, lower=True).T, order='C')
        del b
        grid = self._grid(slice(None))
        t = gto.intor_cross('int2c2e', aux, grid)
        self.points = xp.asarray(solve_triangular(self.low, t, lower=True), order='C')
        self.i, self.j = xp.tril_indices(n)
        self.weight = xp.where(self.i == self.j, .5, 1.)

    def _grid(self, block):
        grid = gto.fakemol_for_charges(self.coords[block], expnt=self.exponent[block])
        grid.cart = self.aux.cart
        return grid

    def _density(self, dm):
        """Contraction with symmetric AO pairs, including arbitrary response densities."""
        i, j = self.i, self.j
        return ((dm[:, i, j]+dm[:, j, i])*self.weight) @ self.ao

    def potential(self, dm):
        return -(self._density(dm) @ self.points)

    def fock(self, q):
        tri = -(q @ self.points.T) @ self.ao.T
        mat = self.xp.empty((len(q), self.mol.nao, self.mol.nao), dtype=tri.dtype)
        mat[:, self.i, self.j] = mat[:, self.j, self.i] = tri
        return mat

    def gradient(self, dm, q, max_memory):
        """Derivative of -q.T G.T M^-1 B[D] with fixed D and fixed point charges.

        The auxiliary centers move with their parent nuclei. Derivative
        integrals enter one shell block at a time and are contracted on the
        host. The point derivative subsequently moves with the cavity.
        """
        mol, aux = self.mol, self.aux
        q = self.xp.asarray(q)
        columns = self.xp.stack((self._density(dm[None])[0], self.points @ q), axis=1)
        rho, eta = solve_triangular(self.low, host(columns), lower=True, trans='T').T
        d = host(dm)
        d = .5*(d+d.T)
        q = host(q)
        # A derivative on a basis center is minus the spatial derivative
        # returned by libcint. The metric term has the opposite sign.
        metric = np.outer(rho, eta)
        a = -np.einsum('xpq,pq->xp', aux.intor('int2c2e_ip1'), metric+metric.T)
        ao = np.zeros((3, mol.nao))
        combined = mol+aux
        nbas, loc = mol.nbas, aux.ao_loc
        step = min(int(128.e6), max(1, int(max_memory*2.e5)))
        target = max(1, step//(24*mol.nao**2))
        for k0, k1 in _shells(loc, target):
            block = slice(loc[k0], loc[k1])
            shells = (0, nbas, 0, nbas, nbas+k0, nbas+k1)
            ip = combined.intor('int3c2e_ip1', shls_slice=shells)
            ao += 2.*np.einsum('xijp,ij,p->xi', ip, d, eta[block], optimize=True)
            del ip
            ip = combined.intor('int3c2e_ip2', shls_slice=shells)
            a[:, block] += np.einsum('xijp,ij->xp', ip, d, optimize=True)*eta[block]
            del ip
        points = np.empty((len(q), 3))
        for i, j in lib.prange(0, len(q), max(1, step//(24*aux.nao))):
            b = slice(i, j)
            ip = gto.intor_cross('int2c2e_ip1', aux, self._grid(b))
            a += rho*np.einsum('xpg,g->xp', ip, q[b])
            points[b] = -np.einsum('xpg,p->gx', ip, rho)*q[b, None]

        def atoms(basis, values):
            return np.asarray([values[:, i:j].sum(axis=1)
                               for i, j in basis.aoslice_by_atom()[:, 2:]])

        return atoms(mol, ao)+atoms(aux, a), points, np.zeros_like(q), None


def _shells(loc, target):
    start = 0
    while start < len(loc)-1:
        stop = max(start+1, int(np.searchsorted(loc, loc[start]+target, side='right'))-1)
        yield start, stop
        start = stop


class _GPUJOnly:
    """Combine the GPU Coulomb-fit derivative with direct exchange.

    In GPU4PySCF 1.8.1 a DF gradient fits both J and K even when
    only_dfj is true. Intercept the two-electron contribution locally.
    """

    def jk_energy_per_atom(self, dm=None, j_factor=1, k_factor=1, omega=0,
                           hermi=0, verbose=None):
        from copy import copy
        from gpu4pyscf.df.grad.rhf import Gradients
        if dm is None:
            dm = self.base.make_rdm1()
        out = np.zeros((self.mol.natm, 3))
        if j_factor:
            # The DF gradient resets with_df. Keep the SCF caches intact.
            fit = copy(self.base)
            fit.with_df = copy(fit.with_df)
            if fit.with_df.auxmol is None:
                fit.with_df.auxmol = df.addons.make_auxmol(fit.mol, fit.with_df.auxbasis)
            total = dm if dm.ndim == 2 else dm[0]+dm[1]
            out += Gradients(fit).jk_energy_per_atom(
                total, j_factor, 0., omega, hermi=1, verbose=verbose)
        if k_factor:
            out += super().jk_energy_per_atom(dm, 0., k_factor, omega, hermi, verbose)
        return out


def gpu_gradient(mf):
    from gpu4pyscf.solvent.grad.pcm import WithSolventGrad
    direct = mf.undo_solvent().undo_df().Gradients()
    direct.base = mf
    fitted = lib.set_class(direct, (_GPUJOnly, type(direct)), 'RIJ'+type(direct).__name__)
    return lib.set_class(WithSolventGrad(fitted), (WithSolventGrad, type(fitted)),
                         'Continuum'+type(fitted).__name__)
