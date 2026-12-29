"""Shared orthonormal valence-space SCF and Pulay mixer for NDO methods."""
from collections.abc import Mapping

import numpy as np
from pyscf import lib

from ._population import host


class _DIIS:
    """Pulay extrapolation of both spin blocks using a joint residual."""
    def __init__(self, xp, size):
        self.xp, self.size = xp, size
        self.values, self.errors = [], []

    def update(self, value, error):
        xp = self.xp
        if len(self.values) == self.size:
            self.values.pop(0)
            self.errors.pop(0)
        self.values.append(value)
        self.errors.append(error.ravel())
        if len(self.values) == 1:
            return value
        r = xp.stack(self.errors)
        g = host(r @ r.T)
        scale = max(float(g.max()), 1.e-30)
        n = len(g)
        b = np.ones((n+1, n+1))
        b[:n, :n] = g/scale
        b[n, n] = 0.
        rhs = np.zeros(n+1)
        rhs[n] = 1.
        weights = np.linalg.lstsq(b, rhs, rcond=1e-13)[0][:-1]
        return xp.tensordot(xp.asarray(weights), xp.stack(self.values), axes=1)


def _transform_pairs(xp, eri, indices, c1, c2, c3, c4):
    """Transform same-atom AO products to a chemist-ordered MO block.

    eri[A,B,p,q,r,s] holds (Ap Aq|Br Bs). The padded AO stride can
    exceed the actual basis size for lighter atoms. Never expand a
    four-index tensor over the entire AO space.
    """
    nat, _, width = eri.shape[:3]

    def product(first, second):
        def padded(c):
            out = xp.zeros((nat*width, c.shape[1]), dtype=c.dtype)
            out[indices] = c
            return out.reshape(nat, width, -1)
        a = padded(first)
        b = a if first is second else padded(second)
        return xp.einsum('api,aqj->apqij', a, b).reshape(nat, width, width, -1)

    left = product(c1, c2)
    right = left if c1 is c3 and c2 is c4 else product(c3, c4)
    tmp = xp.einsum('abpqrs,brsk->apqk', eri, right, optimize=True)
    result = left.reshape(-1, left.shape[-1]).T @ tmp.reshape(-1, tmp.shape[-1])
    return result.reshape(c1.shape[1], c2.shape[1], c3.shape[1], c4.shape[1])


class _ValenceSCF(lib.StreamObject):
    """Common driver. Subclasses supply atom data, integrals, Fock and gradients."""

    def _init_scf(self, mol, backend, parameters, unrestricted):
        if parameters is not None and not isinstance(parameters, Mapping):
            raise ValueError('expected parameters by element')
        if unrestricted is not None and not isinstance(unrestricted, (bool, np.bool_)):
            raise ValueError('unrestricted must be a boolean or None')
        if backend not in ('cpu', 'gpu'):
            raise ValueError('NDO: choose cpu or gpu')
        if backend == 'gpu':
            import cupy as xp
        else:
            xp = np
        self._xp = xp
        self.backend = backend
        self._auto_spin = unrestricted is None
        self.parameters = parameters or {}
        self.unrestricted = bool(unrestricted)
        self.verbose, self.stdout, self.max_memory = mol.verbose, mol.stdout, mol.max_memory
        self.conv_tol, self.conv_tol_grad, self.max_cycle = 1e-11, 1e-9, 150
        self.diis_space = 10
        self.damp = 0.
        self.level_shift = 0.
        self.reset(mol)

    def reset(self, mol=None):
        if mol is None:
            mol = self.mol
        if hasattr(mol, 'lattice_vectors') or mol.has_ecp() or getattr(mol, 'pseudo', None):
            raise NotImplementedError('NDO: use a molecular geometry without ECPs')
        if not mol.natm or any(mol.atom_charge(i) <= 0 for i in range(mol.natm)):
            raise ValueError('NDO: expected a nonempty molecule without ghosts')
        if (not np.isfinite(mol.atom_coords()).all() or int(mol.charge) != mol.charge or
                int(mol.spin) != mol.spin):
            raise ValueError('NDO: expected finite coordinates and integer charge and spin')
        unknown = set(self.parameters) - {mol.atom_pure_symbol(i) for i in range(mol.natm)}
        if unknown:
            raise ValueError(f'NDO: parameter overrides for absent elements {unknown}')
        if self._auto_spin:
            self.unrestricted = bool(mol.spin)
        self._fac = 1 if self.unrestricted else 2
        atoms = [self._atom(mol.atom_pure_symbol(i)) for i in range(mol.natm)]
        self.mol = mol
        self._state = (mol.charge, mol.spin, tuple(mol.atom_charges()))
        self._atoms = atoms
        self._coords = mol.atom_coords()
        self.nao = sum(a.nbf for a in atoms)
        n = self.nelectron = sum(a.core for a in atoms)-int(mol.charge)
        if not self.unrestricted and mol.spin:
            raise ValueError('NDO: nonzero spin requires UHF')
        self.nelec = ((n+int(mol.spin))//2, (n-int(mol.spin))//2)
        if sum(self.nelec) != n or min(self.nelec) < 0 or max(self.nelec) > self.nao:
            raise ValueError('NDO: invalid charge or spin for the valence basis')
        self._occupied = self.nelec if self.unrestricted else self.nelec[:1]
        self._eri = self._hcore = self._nuc = None
        self.mo_coeff = self.mo_energy = self.mo_occ = self.e_tot = None
        self.scf_summary = {}
        self.converged = False
        self.cycles = 0
        self._reset_integrals()
        return self

    def _check_state(self):
        mol = self.mol
        if ((mol.charge, mol.spin, tuple(mol.atom_charges())) != self._state
                or not np.array_equal(mol.atom_coords(), self._coords)):
            raise ValueError('molecule changed, call reset before running a new calculation')

    def get_ovlp(self):
        """Metric in the SCF equations. STO overlaps enter resonance alone."""
        return self._xp.eye(self.nao)

    def spin_square(self):
        """Expectation of S² and corresponding effective multiplicity."""
        self._check_state()
        if not self.converged:
            raise ValueError('NDO: converge the SCF before computing S²')
        if not self.unrestricted:
            return 0., 1.
        na, nb = self.nelec
        a = self.mo_coeff[0, :, :na]
        b = self.mo_coeff[1, :, :nb]
        s = abs(na-nb)*.5
        ss = max(s*(s+1), s*(s+1) + min(na, nb) - float(((a.T @ b)**2).sum()))
        return ss, float(np.sqrt(4*ss+1))

    def get_hcore(self):
        self._check_state()
        self._build()
        return self._hcore

    def energy_nuc(self):
        self._check_state()
        self._build()
        return self._nuc

    def _spins(self, dm):
        dm = self._xp.asarray(dm)
        if dm.shape != ((2, self.nao, self.nao) if self.unrestricted else (self.nao, self.nao)):
            raise ValueError('NDO: density must be in the valence basis')
        if dm.dtype.kind == 'c' or not bool(self._xp.isfinite(dm).all()):
            raise ValueError('NDO: expected finite real densities')
        if not bool(self._xp.allclose(dm, dm.swapaxes(-2, -1), atol=1e-10, rtol=1e-10)):
            raise ValueError("NDO: density must be symmetric")
        dm = dm.astype(self._xp.float64, copy=False)
        return dm if self.unrestricted else dm[None]*.5

    def get_veff(self, dm):
        self._check_state()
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

    def _diagonalize(self, f, previous=None):
        xp = self._xp
        eps, c = xp.linalg.eigh(f)
        if previous is not None:
            # Rank eigenvectors by projection onto the previous occupied
            # subspace. Preserve energy order within each partition.
            score = (c*(previous @ c)).sum(axis=1)
            for spin, n in enumerate(self._occupied):
                ranking = xp.argsort(-score[spin])
                order = xp.concatenate((xp.sort(ranking[:n]), xp.sort(ranking[n:])))
                c[spin] = c[spin][:, order]
                eps[spin] = eps[spin, order]
        occ = xp.asarray(self._occupied)[:, None] > xp.arange(self.nao)
        spins = (c * occ[:, None, :]) @ c.transpose(0, 2, 1)
        return spins, eps, c, occ

    def _canonicalize(self, f, c, eps):
        """Diagonalize the physical Fock operator inside both subspaces."""
        ordered = True
        for i, n in enumerate(self._occupied):
            for lo, hi in ((0, n), (n, self.nao)):
                if lo == hi:
                    continue
                q = c[i, :, lo:hi]
                w, u = self._xp.linalg.eigh(q.T @ f[i] @ q)
                c[i, :, lo:hi] = q @ u
                eps[i, lo:hi] = w
            if (0 < n < self.nao
                    and float(eps[i, n]-eps[i, n-1])+self.level_shift < -self.conv_tol_grad):
                ordered = False
        return ordered

    def kernel(self, dm0=None, *, mom=False):
        """Run SCF, optionally following the previous occupied space.

        mom=True requires an explicit determinant density in this valence
        basis. Overlap tracking and explicit level shifting can converge
        to excited or unstable determinants. Reported gaps are unshifted.
        """
        self._check_state()
        xp = self._xp
        self.converged = False
        if not isinstance(mom, (bool, np.bool_)) or (mom and dm0 is None):
            raise ValueError('NDO: mom must be a boolean and requires an initial determinant')
        if not (isinstance(self.max_cycle, int) and isinstance(self.diis_space, int) and
                self.max_cycle >= 1 and self.diis_space >= 1 and
                0 <= self.damp < 1 and 0 <= self.level_shift < np.inf and
                0 < self.conv_tol < np.inf and 0 < self.conv_tol_grad < np.inf):
            raise ValueError('NDO: invalid SCF controls')
        h = self.get_hcore()
        spins = self._guess() if dm0 is None else self._spins(dm0)
        if mom:
            norm = xp.linalg.norm(spins @ spins-spins)
            traces = xp.trace(spins, axis1=1, axis2=2)
            if float(norm) > 1.e-4 or not np.allclose(host(traces), self._occupied, atol=1.e-4):
                raise ValueError('NDO: mom needs a determinant with the requested spin populations')
        diis = _DIIS(xp, self.diis_space)
        prev = np.inf
        f = h + self._veff(spins)
        for cycle in range(1, self.max_cycle+1):
            trial = f
            spins, eps, c, occ = self._diagonalize(f, spins if mom else None)
            v = self._veff(spins)
            e1 = self._fac*float((h*spins).sum())
            e2 = .5*self._fac*float((v*spins).sum())
            energy = e1+e2+self._nuc
            f = h+v
            r = f @ spins
            err = r-r.transpose(0, 2, 1)
            residual = float(xp.linalg.norm(err))
            if residual < self.conv_tol_grad:
                # Symmetry can make the commutator exactly zero even when
                # the wrong shell is occupied. DIIS then has no information
                # about which determinant to choose. Refill from the physical
                # Fock matrix unless overlap tracking was explicitly requested.
                ordered = self._canonicalize(f, c, eps)
                if (ordered or mom) and abs(energy-prev) < self.conv_tol:
                    self.converged = True
                    break
                prev = energy
                diis = _DIIS(xp, self.diis_space)
                if self.level_shift:
                    f -= self.level_shift*spins
                continue
            prev = energy
            if self.level_shift:
                f -= self.level_shift*spins
            if self.damp and cycle <= 15 and residual > 1.e-2:
                f = self.damp*trial+(1-self.damp)*f
            else:
                f = diis.update(f, err)
        self.cycles, self.e_tot = cycle, energy
        self.scf_summary = dict(e1=e1, e2=e2, nuc=self._nuc, residual=residual)
        self.mo_coeff = c if self.unrestricted else c[0]
        self.mo_energy = eps if self.unrestricted else eps[0]
        self.mo_occ = occ.astype(float) if self.unrestricted else 2.*occ[0]
        if not self.converged:
            why = (', inverted occupation' if residual < self.conv_tol_grad
                   and not ordered and not mom else '')
            raise RuntimeError(f'NDO: unconverged SCF in {cycle} cycles, residual {residual:.3g}{why}')
        self.scf_summary['mom'] = bool(mom)
        self.scf_summary['gaps'] = tuple(
            float(e[n]-e[n-1]) if 0 < n < self.nao else None
            for e, n in zip(eps, self._occupied))
        return energy

    def make_rdm1(self):
        self._check_state()
        if self.mo_coeff is None:
            raise ValueError('NDO: run the SCF first')
        c = self.mo_coeff
        return (c*self.mo_occ[..., None, :]) @ c.swapaxes(-2, -1)

    def charges(self):
        """Net valence charges in the orthonormal valence basis."""
        d = host(self.make_rdm1()).reshape(-1, self.nao, self.nao).sum(axis=0)
        starts = np.cumsum([0]+[a.nbf for a in self._atoms])
        return np.array([a.core-d.diagonal()[lo:hi].sum()
                         for a, lo, hi in zip(self._atoms, starts, starts[1:])])

    def cis(self, nroots=None, *, singlet=None, dipole='gaussian', frozen=0, nvir=None,
            solver='dense', **solver_options):
        """RHF or UHF valence CIS. See ndo_post.cis for Davidson options."""
        from .ndo_post import cis
        return cis(self, nroots, singlet=singlet, dipole=dipole, frozen=frozen, nvir=nvir,
                   solver=solver, **solver_options)

    def cis_gradient(self, root=1, **kwargs):
        """Analytic gradient and response diagnostics for one isolated CIS root."""
        from .ndo_cis_grad import cis_gradient
        return cis_gradient(self, root, **kwargs)

    def mp2(self, *, frozen=0, nvir=None):
        """Canonical valence MP2 correlation energy at the converged density."""
        from .ndo_post import mp2
        return mp2(self, frozen=frozen, nvir=nvir)

    def mp2_gradient(self, *, frozen=0, nvir=None, **kwargs):
        """Analytic total and correlation gradients of the valence MP2 state."""
        from .ndo_mp2_grad import mp2_gradient
        return mp2_gradient(self, frozen=frozen, nvir=nvir, **kwargs)

    def stability(self, *, spin_breaking=False, solver='dense', **solver_options):
        """Test real orbital rotations with dense or matrix-free A+B."""
        from .ndo_post import stability
        return stability(self, spin_breaking=spin_breaking, solver=solver, **solver_options)
