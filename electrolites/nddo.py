"""Native valence s,p MNDO, AM1 and PM3 with analytic first derivatives.

The input PySCF molecule supplies only atoms, coordinates, charge and spin.
The orthonormal NDDO basis and electron count differ from Gaussian SCF.
All energies are absolute valence energies in Eh. See docs/M6_NDDO.md.
"""
import numpy as np

from ._population import host
from ._ndo_scf import _ValenceSCF, _transform_pairs
from .nddo_integrals import Atom, one_center, pair
from .nddo_params import TABLES, ORCA7

__all__ = ['NDDO']

# Principal quantum number and number of valence electrons.
_VALENCE = {'H': (1, 1)}
for _n, _first, _symbols in ((2, 1, 'Li Be B C N O F'), (3, 1, 'Na Mg Al Si P S Cl'),
                             (4, 3, 'Ga Ge As Se Br'), (5, 3, 'In Sn Sb Te I')):
    _VALENCE.update({s: (_n, k) for k, s in enumerate(_symbols.split(), _first)})
_UNITS = {'mopac': (27.211386245988, .529177210903),
          'orca7': (27.2113834, .5291772083)}


def _atom(name, method, profile, overrides):
    table = (ORCA7 if profile == "orca7" else TABLES)[method]
    if name not in table:
        raise NotImplementedError(f'NDDO: no {profile} {method} parameters for {name}')
    p = table[name]
    if name in overrides:
        changes = dict(overrides[name])
        if not changes.keys() <= set(p._fields):
            raise ValueError(f'NDDO: unknown {name} parameters {changes.keys()-set(p._fields)}')
        try:
            for k, v in changes.items():
                if k == 'gaussians':
                    changes[k] = tuple(tuple(map(float, row)) for row in v)
                else:
                    changes[k] = float(v)
            p = p._replace(**changes)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'NDDO: invalid {name} parameters') from exc
        if (not np.isfinite(p[:-1]).all() or min(p.zs, p.gss) <= 0 or p.alpha < 0 or
                any(len(g) != 3 or not np.isfinite(g).all() or g[1] <= 0
                    for g in p.gaussians) or
                (name != 'H' and min(p.zp, p.hsp) <= 0) or
                (name == 'H' and p.zp != 0) or
                (name != 'H' and profile == 'orca7' and p.gpp <= p.gp2)):
            raise ValueError(f'NDDO: invalid {name} parameters')
    return Atom(name, *_VALENCE[name], p, method, *_UNITS[profile], profile)


class NDDO(_ValenceSCF):
    """RHF or UHF NDDO single point, with independent molecular gradients.

    ``mol`` is a PySCF molecule. The driver maintains only a minimal valence
    space in s,px,py,pz order per atom (s for H). With ``backend='gpu'`` the
    integral blocks, Fock contractions, diagonalizations and densities stay
    on the GPU. Integral construction and molecular gradients run on the CPU.
    """
    def __init__(self, mol, method='MNDO', *, unrestricted=None, profile='mopac',
                 parameters=None, backend='cpu'):
        if method.upper() not in TABLES:
            raise ValueError('NDDO: choose MNDO, AM1 or PM3')
        if profile not in _UNITS:
            raise ValueError('NDDO: choose the mopac or orca7 profile')
        self.method, self.profile = method.upper(), profile
        self._init_scf(mol, backend, parameters, unrestricted)

    def _atom(self, symbol):
        return _atom(symbol, self.method, self.profile, self.parameters)

    def _reset_integrals(self):
        self._active = self._xp.asarray([4*i+j for i, a in enumerate(self._atoms)
                                        for j in range(a.nbf)])

    def _compact(self, full):
        return full[..., self._active[:, None], self._active]

    def _blocks(self, spins):
        n = self.mol.natm
        full = self._xp.zeros((len(spins), 4*n, 4*n))
        full[:, self._active[:, None], self._active] = spins
        return full.reshape(len(spins), n, 4, n, 4).transpose(0, 1, 3, 2, 4)

    def _build(self):
        if self._eri is not None:
            return
        n = self.mol.natm
        if 8.e-6*(256*n*n + (40+4*self.diis_space)*self.nao**2) > self.max_memory:
            raise MemoryError('NDDO: in-core integral blocks exceed max_memory')
        eri = np.zeros((n, n, 4, 4, 4, 4))
        h = np.zeros((n, n, 4, 4))
        nuc = 0.
        for i, a in enumerate(self._atoms):
            eri[i, i] = one_center(a)
            h[i, i] = np.diag([a.p.uss, a.p.upp, a.p.upp, a.p.upp])/a.ev
            for j, b in enumerate(self._atoms[:i]):
                e, v, rep = pair(a, b, self._coords[j]-self._coords[i])
                eri[i, j] = e
                eri[j, i] = e.transpose(2, 3, 0, 1)
                h[i, i] -= b.core*e[:, :, 0, 0]
                h[j, j] -= a.core*e[0, 0]
                h[i, j], h[j, i] = v, v.T
                nuc += rep
        self._eri = self._xp.asarray(eri)
        self._hcore = self._compact(self._xp.asarray(h.transpose(0, 2, 1, 3).reshape(4*n, 4*n)))
        self._nuc = float(nuc)

    def _veff(self, spins):
        xp = self._xp
        n = self.mol.natm
        d = self._blocks(spins)
        ii = xp.arange(n)
        diag = self._fac*d[:, ii, ii].sum(axis=0)
        j = xp.einsum('abijkl,bkl->aij', self._eri, diag)
        # Exchange uses the *off-diagonal* density between each pair.
        v = -xp.einsum('abijkl,sabjl->sabik', self._eri, d)
        v[:, ii, ii] += j
        return self._compact(v.transpose(0, 1, 3, 2, 4).reshape(len(d), 4*n, 4*n))

    def _mo_eri(self, c1, c2, c3, c4):
        return _transform_pairs(self._xp, self._eri, self._active, c1, c2, c3, c4)

    def _guess(self):
        # Spherical valence populations leave no artificial preference
        # for a doubly occupied s orbital on a bonded atom.
        pop = [a.core/a.nbf for a in self._atoms for _ in range(a.nbf)]
        diag = self._xp.diag(self._xp.asarray(pop))/sum(pop)
        return self._xp.stack([n*diag for n in self._occupied])

    def gradient(self):
        """Variational Cartesian derivative in hartree per bohr."""
        if not self.converged:
            raise ValueError('NDDO: converge the SCF before computing a gradient')
        block = host(self._blocks(self._spins(self.make_rdm1())))
        d = self._fac*block.sum(axis=0)
        result = np.zeros_like(self._coords)
        for i, a in enumerate(self._atoms):
            for j, b in enumerate(self._atoms[:i]):
                e, h, g = pair(a, b, self._coords[j]-self._coords[i], gradient=True)
                w = np.einsum('ij,kl->ijkl', d[i, i], d[j, j])
                w[:, :, 0, 0] -= b.core*d[i, i]
                w[0, 0, :, :] -= a.core*d[j, j]
                cross = block[:, i, j]
                w -= self._fac*np.einsum('sik,sjl->ijkl', cross, cross)
                g += np.einsum('xijkl,ijkl->x', e, w)
                g += 2*np.einsum('xij,ij->x', h, d[i, j])
                result[i] -= g
                result[j] += g
        return result
