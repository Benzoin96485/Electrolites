"""Native valence s,p MNDO, AM1 and PM3 with analytic first derivatives.

The input PySCF molecule supplies only atoms, coordinates, charge and spin.
The orthonormal NDDO basis and electron count differ from Gaussian SCF.
All energies are absolute valence energies in Eh. See docs/M6_NDDO.md.
"""
import numpy as np
from pyscf import lib

from ._population import host
from ._ndo_scf import _DIIS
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


class NDDO(lib.StreamObject):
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
        if backend not in ('cpu', 'gpu'):
            raise ValueError('NDDO: choose cpu or gpu')
        if backend == 'gpu':
            import cupy as xp
        else:
            xp = np
        self._xp = xp
        self.method, self.backend, self.profile = method.upper(), backend, profile
        self.parameters = parameters or {}
        self.unrestricted = bool(mol.spin) if unrestricted is None else unrestricted
        self._fac = 1 if self.unrestricted else 2
        self.verbose, self.stdout, self.max_memory = mol.verbose, mol.stdout, mol.max_memory
        self.conv_tol, self.conv_tol_grad, self.max_cycle = 1e-11, 1e-9, 150
        self.diis_space = 10
        self.reset(mol)

    def reset(self, mol=None):
        if mol is None:
            mol = self.mol
        if hasattr(mol, 'lattice_vectors') or mol.has_ecp() or getattr(mol, 'pseudo', None):
            raise NotImplementedError('NDDO: use a molecular geometry without ECPs')
        if not mol.natm or any(mol.atom_charge(i) <= 0 for i in range(mol.natm)):
            raise ValueError('NDDO: expected a nonempty molecule without ghosts')
        if (not np.isfinite(mol.atom_coords()).all() or int(mol.charge) != mol.charge or
                int(mol.spin) != mol.spin):
            raise ValueError('NDDO: expected finite coordinates and integer charge and spin')
        unknown = set(self.parameters) - {mol.atom_pure_symbol(i) for i in range(mol.natm)}
        if unknown:
            raise ValueError(f'NDDO: parameter overrides for absent elements {unknown}')
        self.mol = mol
        atoms = [_atom(mol.atom_pure_symbol(i), self.method, self.profile, self.parameters)
                 for i in range(mol.natm)]
        self._atoms = atoms
        self._coords = mol.atom_coords()
        self.nao = sum(a.nbf for a in atoms)
        n = self.nelectron = sum(a.core for a in atoms)-int(mol.charge)
        if not self.unrestricted and mol.spin:
            raise ValueError('NDDO: nonzero spin requires UHF')
        self.nelec = ((n+int(mol.spin))//2, (n-int(mol.spin))//2)
        if sum(self.nelec) != n or min(self.nelec) < 0 or max(self.nelec) > self.nao:
            raise ValueError('NDDO: invalid charge or spin for the valence basis')
        self._active = self._xp.asarray([4*i+j for i, a in enumerate(atoms)
                                        for j in range(a.nbf)])
        self._occupied = self.nelec if self.unrestricted else self.nelec[:1]
        self._eri = self._hcore = self._nuc = None
        self.mo_coeff = self.mo_energy = self.mo_occ = self.e_tot = None
        self.scf_summary = {}
        self.converged = False
        self.cycles = 0
        return self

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

    def get_ovlp(self):
        """Metric in the SCF equations. STO overlaps enter resonance alone."""
        return self._xp.eye(self.nao)

    def spin_square(self):
        """Expectation of S² and corresponding effective multiplicity."""
        if not self.converged:
            raise ValueError('NDDO: converge the SCF before computing S²')
        if not self.unrestricted:
            return 0., 1.
        na, nb = self.nelec
        a = self.mo_coeff[0, :, :na]
        b = self.mo_coeff[1, :, :nb]
        s = abs(na-nb)*.5
        ss = max(s*(s+1), s*(s+1) + min(na, nb) - float(((a.T @ b)**2).sum()))
        return ss, float(np.sqrt(4*ss+1))

    def get_hcore(self):
        self._build()
        return self._hcore

    def energy_nuc(self):
        self._build()
        return self._nuc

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

    def _spins(self, dm):
        dm = self._xp.asarray(dm)
        if dm.shape != ((2, self.nao, self.nao) if self.unrestricted else (self.nao, self.nao)):
            raise ValueError('NDDO: density must be in the valence basis')
        if dm.dtype.kind == 'c' or not bool(self._xp.isfinite(dm).all()):
            raise ValueError('NDDO: expected finite real densities')
        if not bool(self._xp.allclose(dm, dm.swapaxes(-2, -1), atol=1e-10, rtol=1e-10)):
            raise ValueError("NDDO: density must be symmetric")
        dm = dm.astype(self._xp.float64, copy=False)
        return dm if self.unrestricted else dm[None]*.5

    def get_veff(self, dm):
        self._build()
        v = self._veff(self._spins(dm))
        return v if self.unrestricted else v[0]

    def energy_tot(self, dm=None):
        if dm is None:
            dm = self.make_rdm1()
        h = self.get_hcore()
        spins = self._spins(dm)
        v = self._veff(spins)
        return self._fac*float((spins*(h + .5*v)).sum()) + self._nuc

    def _guess(self):
        # Spherical valence populations leave no artificial preference
        # for a doubly occupied s orbital on a bonded atom.
        pop = [a.core/a.nbf for a in self._atoms for _ in range(a.nbf)]
        diag = self._xp.diag(self._xp.asarray(pop))/sum(pop)
        return self._xp.stack([n*diag for n in self._occupied])

    def _diagonalize(self, f):
        xp = self._xp
        eps, c = xp.linalg.eigh(f)
        occ = xp.asarray(self._occupied)[:, None] > xp.arange(self.nao)
        spins = (c * occ[:, None, :]) @ c.transpose(0, 2, 1)
        return spins, eps, c, occ

    def kernel(self, dm0=None):
        xp = self._xp
        self.converged = False
        if not (isinstance(self.max_cycle, int) and isinstance(self.diis_space, int) and
                self.max_cycle >= 1 and self.diis_space >= 1 and
                self.conv_tol > 0 and self.conv_tol_grad > 0):
            raise ValueError('NDDO: invalid SCF controls')
        h = self.get_hcore()
        spins = self._guess() if dm0 is None else self._spins(dm0)
        diis = _DIIS(xp, self.diis_space)
        prev = np.inf
        f = h + self._veff(spins)
        for cycle in range(1, self.max_cycle+1):
            spins, eps, c, occ = self._diagonalize(f)
            v = self._veff(spins)
            e1 = self._fac*float((h*spins).sum())
            e2 = .5*self._fac*float((v*spins).sum())
            energy = e1+e2+self._nuc
            f = h+v
            r = f @ spins
            err = r-r.transpose(0, 2, 1)
            residual = float(xp.linalg.norm(err))
            if residual < self.conv_tol_grad and abs(energy-prev) < self.conv_tol:
                self.converged = True
                break
            prev = energy
            f = diis.update(f, err)
        self.cycles, self.e_tot = cycle, energy
        self.scf_summary = dict(e1=e1, e2=e2, nuc=self._nuc, residual=residual)
        # Recompute orbital energies from the final physical Fock matrix.
        # Rotating each subspace independently leaves the converged
        # determinant invariant even for a degenerate frontier.
        if self.converged:
            for i, nocc in enumerate(self._occupied):
                for low, high in ((0, nocc), (nocc, self.nao)):
                    if low == high:
                        continue
                    q = c[i, :, low:high]
                    w, u = xp.linalg.eigh(q.T @ f[i] @ q)
                    c[i, :, low:high] = q @ u
                    eps[i, low:high] = w
        self.mo_coeff = c if self.unrestricted else c[0]
        self.mo_energy = eps if self.unrestricted else eps[0]
        self.mo_occ = occ.astype(float) if self.unrestricted else 2.*occ[0]
        if not self.converged:
            raise RuntimeError(f'NDDO: unconverged SCF in {cycle} cycles, residual {residual:.3g}')
        return energy

    def make_rdm1(self):
        if self.mo_coeff is None:
            raise ValueError('NDDO: run the SCF first')
        c = self.mo_coeff
        return (c*self.mo_occ[..., None, :]) @ c.swapaxes(-2, -1)

    def charges(self):
        """Net valence charges in the orthonormal NDDO basis."""
        d = host(self.make_rdm1()).reshape(-1, self.nao, self.nao).sum(axis=0)
        starts = np.cumsum([0]+[a.nbf for a in self._atoms])
        return np.array([a.core-d.diagonal()[lo:hi].sum()
                         for a, lo, hi in zip(self._atoms, starts, starts[1:])])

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
