"""Zerner NDDO/1 and /2 with Slater-product Coulomb integrals.

The same-site terms, resonance and SCF machinery are shared with NDO.
Two-site Coulomb tensors retain all multipoles of s, p and d products.
Energies use Eh and gradients use Eh/bohr. See docs/M6_ZNDDO.md.
"""
import numpy as np

from ._ndo_integrals import resonance
from ._ndo_parameters import parameters as atomic_parameters
from ._ndo_scf import _ValenceSCF, _transform_pairs
from ._population import host
from .ndo import _scale
from .znddo_integrals import interaction, onsite

__all__ = ['ZNDDO']


# Only elements checked against ZNDDO references. Other NDO families may
# carry additional shells or effective valence charges.
_ELEMENTS = frozenset('H Li Be B C N O F Na Mg Al Si P S Cl Sc Ti V Cr Mn Fe Co Ni Cu Zn Br'.split())


def _population(atom):
    """Spherical neutral valence occupation per orbital."""
    return np.array([atom.population[k]/(2*k+1) for k in atom.angular])


class ZNDDO(_ValenceSCF):
    """Molecular ZNDDO/1 or /2 RHF and UHF in an orthogonal valence basis.

    ``parameters`` follows the ZINDO convention, including positive beta
    in eV. The Gaussian basis in ``mol`` is ignored. For ``backend='gpu'``
    the SCF arrays are on the GPU and integral construction and gradient
    assembly run on the CPU.
    """
    def __init__(self, mol, method='ZNDDO/1', *, unrestricted=None, parameters=None,
                 backend="cpu", pp_sigma=None, pp_pi=None):
        if not isinstance(method, str) or method.upper().replace('_', '/') not in (
                'ZNDDO/1', 'ZNDDO/2'):
            raise ValueError('ZNDDO: choose ZNDDO/1 or ZNDDO/2')
        self.method = method.upper().replace('_', '/')
        self.pp_scale = (_scale("pp_sigma", pp_sigma, 1.), _scale("pp_pi", pp_pi, 1.))
        self._init_scf(mol, backend, parameters, unrestricted)
        if any(a.nbf == 9 for a in self._atoms):
            self.damp = .8

    def _atom(self, symbol):
        if symbol not in _ELEMENTS:
            raise ValueError(f'no validated ZNDDO parameters for element {symbol}')
        return atomic_parameters(symbol, 'ZINDO/'+self.method[-1], self.parameters.get(symbol))

    def _reset_integrals(self):
        self._width = max(a.nbf for a in self._atoms)
        self._active = self._xp.asarray([i*self._width+k for i, atom in enumerate(self._atoms)
                                         for k in range(atom.nbf)])
        starts = np.cumsum([0]+[a.nbf for a in self._atoms])
        self._slices = [slice(i, j) for i, j in zip(starts, starts[1:])]
        self._population = [_population(a) for a in self._atoms]

    def _build(self):
        if self._eri is not None:
            return
        n, width = self.mol.natm, self._width
        if 8.e-6*(width**4*n*n + (40+4*self.diis_space)*self.nao**2) > self.max_memory:
            raise MemoryError('ZNDDO: in-core integral blocks exceed max_memory')
        eri = np.zeros((n, n, width, width, width, width))
        h = np.zeros((self.nao, self.nao))
        nuc = 0.
        for i, a in enumerate(self._atoms):
            p, ia = a.nbf, self._slices[i]
            eri[i, i, :p, :p, :p, :p] = onsite(a)
            h[ia, ia] = np.diag(np.array(a.u)[a.angular])
            for j, b in enumerate(self._atoms[:i]):
                q, jb = b.nbf, self._slices[j]
                vector = self._coords[j]-self._coords[i]
                g = interaction(a, b, vector)
                eri[i, j, :p, :p, :q, :q] = g
                eri[j, i, :q, :q, :p, :p] = g.transpose(2, 3, 0, 1)
                h[ia, ia] -= np.einsum('pqrr,r->pq', g, self._population[j])
                h[jb, jb] -= np.einsum('pprs,p->rs', g, self._population[i])
                ab, _ = resonance(a, b, vector, self.pp_scale, derivative=False)
                h[ia, jb], h[jb, ia] = ab, ab.T
                nuc += a.core*b.core/np.linalg.norm(vector)
        self._eri = self._xp.asarray(eri)
        self._hcore = self._xp.asarray(h)
        self._nuc = float(nuc)

    def _veff(self, spins):
        xp = self._xp
        n, width, ns = self.mol.natm, self._width, len(spins)
        ix = self._active[:, None], self._active
        full = xp.zeros((ns, n*width, n*width))
        full[:, ix[0], ix[1]] = spins
        density = full.reshape(ns, n, width, n, width)
        i = xp.arange(n)
        diag = self._fac*density.sum(axis=0)[i, :, i]
        j = xp.einsum('abijkl,bkl->aij', self._eri, diag)
        v = -xp.einsum('abijkl,sajbl->saibk', self._eri, density)
        v[:, i, :, i] += j[:, None]
        return v.reshape(full.shape)[:, ix[0], ix[1]]

    def _mo_eri(self, c1, c2, c3, c4):
        self._check_state()
        self._build()
        return _transform_pairs(self._xp, self._eri, self._active, c1, c2, c3, c4)

    def _guess(self):
        pop = self._xp.asarray(np.concatenate(self._population))
        diag = .5*self._xp.diag(pop)
        return self._xp.stack([diag]*len(self._occupied))

    def gradient(self):
        """Stationary Cartesian energy derivative in Eh/bohr."""
        self._check_state()
        if not self.converged:
            raise ValueError('ZNDDO: converge the SCF before computing a gradient')
        spins = host(self._spins(self.make_rdm1()))
        dm = self._fac*spins.sum(axis=0)
        result = np.zeros_like(self._coords)
        for i, a in enumerate(self._atoms):
            ia = self._slices[i]
            for j, b in enumerate(self._atoms[:i]):
                jb = self._slices[j]
                vector = self._coords[j]-self._coords[i]
                dg = interaction(a, b, vector, derivative=True)
                _, dh = resonance(a, b, vector, self.pp_scale)
                w = np.einsum('ij,kl->ijkl', dm[ia, ia], dm[jb, jb])
                p, q = np.arange(a.nbf), np.arange(b.nbf)
                w[p, p] -= self._population[i][:, None, None]*dm[jb, jb]
                w[:, :, q, q] -= dm[ia, ia][:, :, None]*self._population[j]
                cross = spins[:, ia, jb]
                w -= self._fac*np.einsum('sik,sjl->ijkl', cross, cross)
                v = np.einsum('xijkl,ijkl->x', dg, w)
                v += 2*np.einsum('xij,ij->x', dh, dm[ia, jb])
                v -= a.core*b.core*vector/np.linalg.norm(vector)**3
                result[i] -= v
                result[j] += v
        return result
