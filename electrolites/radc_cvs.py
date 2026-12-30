"""Spin-adapted core spectra for real molecular RHF on one GPU.

CVSIP gives the ionized doublets. CVSEE gives neutral singlets. Both
project the restricted ADC(2) action in an orthonormal physical basis
and return *full* active-space PySCF coordinates normalized in the
restricted metric. See docs/M1_RADC_CVS.md for the two CVS conventions.
"""
from copy import copy
from types import SimpleNamespace
import warnings

import cupy as cp
import numpy as np
from pyscf import scf
from pyscf.lib import logger

from .adc_gpu import RADC, _ERIs
from .uadc_cvs import _Spectrum
from .uadc_gpu import _device_transform, _integer, _orth, _solve_block

__all__ = ['CVSIP', 'CVSEE']


class _Space:
    """Orthonormal doublet IP or singlet EE coordinates for selected holes.

    B inserts the selected rows and for EE symmetrizes (ia) <-> (jb).
    In these coordinates the doubles metric G is 2-Pij (IP) or 1-Pab/2
    (EE). Expand with B G^(-1/2), reduce with G^(1/2) B.T. The two
    operations are inverses on the retained physical subspace.
    """
    def __init__(self, kind, selected, nv, include_double_core):
        self.xp = np
        no = len(selected)
        both = np.logical_or if include_double_core else np.logical_xor
        keep = both(selected[:, None], selected[None, :])
        if kind == 'ip':
            self.full = no + nv*no**2
            self.singles = np.flatnonzero(selected)
            i, j = np.nonzero(keep)
            offsets = no + no**2 * np.arange(nv)[:, None]
            first = (offsets + (i*no + j)).ravel()
            swap = (offsets + (j*no + i)).ravel()
            self.mirror = None
            plus, minus = 1., 3.
        else:
            self.full = no*nv + (no*nv)**2
            self.singles = np.flatnonzero(np.repeat(selected, nv))
            # Retain one representative per joint (ijab, jiba) orbit.
            ij = np.flatnonzero(np.tril(keep))
            ijab = (ij[:, None]*nv**2 + np.arange(nv**2)).ravel()
            i, j, a, b = np.unravel_index(ijab, (no, no, nv, nv))
            use = (i > j) | (a >= b)
            first = no*nv + ijab[use]
            self.mirror = no*nv + (((j*no+i)*nv+b)*nv+a)[use]
            # Swap only the two particles, then canonicalize again.
            swap = np.where((i == j)[use], first, first + (b-a)[use]*(nv-1))
            self.mult = np.where(first == self.mirror, 1., np.sqrt(2.))
            plus, minus = .5, 1.5
        self.first = first
        self.exchange = np.searchsorted(first, swap)
        self.size = len(self.singles) + len(first)
        self.plus, self.minus = np.sqrt(plus), np.sqrt(minus)

    def device(self):
        result = copy(self)
        result.xp = cp
        for name, array in vars(self).items():
            if isinstance(array, np.ndarray):
                setattr(result, name, cp.asarray(array))
        return result

    def _mix(self, doubles, even, odd):
        return (.5*(even + odd))*doubles + (.5*(even - odd))*doubles[self.exchange]

    def expand(self, vector):
        n = len(self.singles)
        out = self.xp.zeros(self.full)
        out[self.singles] = vector[:n]
        pairs = self._mix(vector[n:], 1./self.plus, 1./self.minus)
        if self.mirror is not None:
            pairs /= self.mult
            out[self.mirror] = pairs
        out[self.first] = pairs
        return out

    def reduce(self, full):
        pairs = full[self.first]
        if self.mirror is not None:
            pairs = .5*self.mult*(pairs + full[self.mirror])
        return self.xp.concatenate((full[self.singles], self._mix(pairs, self.plus, self.minus)))


def _indices(values, limit, name):
    if (not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1
            or not all(_integer(i) and 0 <= i < limit for i in values)
            or len(set(values)) != len(values)):
        raise ValueError(f'{name} requires distinct indices in [0, {limit})')
    return tuple(sorted(map(int, values)))


class _CVS(_Spectrum, RADC):
    def __init__(self, mf, ncvs, core_orbitals, frozen, correlate_core, include_double_core,
                 method, compute_properties, approx_trans_moments):
        if getattr(mf, 'device', 'cpu') == 'gpu':
            mf = mf.to_cpu()
        if (not isinstance(mf, scf.hf.RHF) or mf.istype('KohnShamDFT') or mf.istype('ROHF')
                or mf.mol.spin or hasattr(mf.mol, 'lattice_vectors')):
            raise TypeError('restricted CVS requires a closed-shell molecular RHF reference')
        if not mf.converged:
            raise RuntimeError('converge RHF before CVS')
        if not np.isrealobj(mf.mo_coeff) or not np.isrealobj(mf.mo_energy):
            raise NotImplementedError('restricted CVS needs real RHF orbitals')
        if not all(isinstance(x, (bool, np.bool_)) for x in (correlate_core, include_double_core)):
            raise ValueError('correlate_core and include_double_core must be boolean')
        if str(method).lower() != 'adc(2)':
            raise NotImplementedError('restricted CVS supports adc(2) only')
        if (ncvs is None) == (core_orbitals is None):
            raise ValueError('specify exactly one of ncvs and core_orbitals')
        occ = mf.mol.nelectron // 2
        if ncvs is not None:
            if not _integer(ncvs) or not 1 <= ncvs <= occ:
                raise ValueError('ncvs must be a positive occupied count')
            core_orbitals = tuple(range(ncvs))
        core = _indices(core_orbitals, occ, 'core_orbitals')
        if not core:
            raise ValueError('select at least one occupied core orbital')
        if _integer(frozen):
            if not 0 <= frozen < occ:
                raise ValueError('frozen must leave active occupied orbitals')
            frozen = tuple(range(frozen))
        if frozen is not None:
            frozen = _indices(frozen, len(mf.mo_occ), 'frozen')
            if set(frozen).intersection(core):
                raise ValueError('a selected core orbital cannot be frozen')
        super().__init__(mf, frozen, self._kind, method, compute_properties, approx_trans_moments)
        self._check_reference(1, None)
        self._frozen = self.frozen
        self._selector = self.ncvs = ncvs
        self._core = core
        self._correlate_core = bool(correlate_core)
        self._include_double_core = bool(include_double_core)
        selected = np.zeros(len(self.mo_occ), dtype=bool)
        selected[list(core)] = True
        selected = selected[self.get_frozen_mask()][:self._nocc]
        self._holes = np.flatnonzero(selected)
        self._space = _Space(self._kind, selected, self._nvir, self.include_double_core)
        self.max_cycle, self.max_space = 100, 60
        self.conv_tol, self.tol_residual = 1.e-10, 1.e-8

    @property
    def core_orbitals(self):
        """Original occupied spatial MO indices, in ascending order."""
        return self._core

    @property
    def correlate_core(self):
        return self._correlate_core

    @property
    def include_double_core(self):
        return self._include_double_core

    @property
    def dimension(self):
        """Number of independent physical configurations after projection."""
        return self._space.size

    @property
    def configuration_indices(self):
        """All permitted rows of the full restricted vector, including EE partners."""
        s = self._space
        pairs = s.first if s.mirror is None else np.union1d(s.first, s.mirror)
        return np.concatenate((s.singles, pairs))

    def _clear(self):
        super()._clear()
        self.E = self.U = self.P = self.X = self.conv = self.residual = None
        self.truncated_multiplet = None

    def _check_options(self, nroots, eris):
        if self.method_type != self._kind:
            raise NotImplementedError(f'{type(self).__name__} only supports {self._kind}')
        if self.if_heri_eris:
            raise NotImplementedError('restricted CVS does not return MO integrals')
        if self.ncvs != self._selector or self.frozen != self._frozen:
            raise ValueError('construct a fresh solver to change a CVS or frozen selection')
        self._check_reference(nroots, eris)
        if nroots > self.dimension:
            raise ValueError(f'nroots exceeds the physical CVS dimension {self.dimension}')
        if not all(_integer(x) and x > 0 for x in (self.max_cycle, self.max_space)):
            raise ValueError('max_cycle and max_space must be positive integers')
        if not all(np.isfinite(x) and x > 0 for x in (self.conv_tol, self.tol_residual)):
            raise ValueError('use finite positive convergence tolerances')
        if self.mol.omega:
            raise NotImplementedError('restricted CVS requires full Coulomb integrals')
        c = cp.asarray(self.mo_coeff_hf)
        overlap = cp.asarray(self.mol.intor_symmetric('int1e_ovlp'))
        if not float(cp.max(abs(c.T @ overlap @ c - cp.eye(c.shape[1])))) < 1.e-7:
            raise ValueError('RHF orbitals must be orthonormal in the AO metric')

    def _conventional(self, with_vvvv):
        return _ERIs(self, with_vvvv, transform=_device_transform(self))

    def transform_integrals(self):
        if self.with_df is None:
            return self._conventional(self._kind == 'ee' and self._full_moments(None))
        return super().transform_integrals()

    def _full_moments(self, log):
        return self.compute_properties and not self.approx_trans_moments

    def compute_amplitudes(self, eris):
        if self.correlate_core:
            return super().compute_amplitudes(eris)
        # Canonical MP1 doubles have exactly two occupied endpoints.
        # Mask the driving term privately before the MP2 contractions.
        keep = SimpleNamespace(**vars(eris))
        core = cp.asarray(self._holes)
        keep.ovvo = eris.ovvo.copy()
        keep.ovvo[core] = 0.
        keep.ovvo[..., core] = 0.
        t1, t2, ladder = super().compute_amplitudes(keep)
        if t1[0] is not None:
            t1[0][core] = 0.
        if t2[1] is not None:
            t2[1][core] = 0.
            t2[1][:, core] = 0.
        return t1, t2, ladder

    def _solve_es(self, es, nroots, guess, eris):
        space = self._space.device()
        if guess is not None:
            guess = cp.asarray(guess)
            if guess.ndim == 1 and nroots == 1:
                guess = guess[None, :]
            if guess.shape == (space.full, nroots):
                guess = guess.T
            if guess.shape != (nroots, space.full) or guess.dtype.kind not in 'fiu':
                raise ValueError(f'guess needs {nroots} real vectors of length {space.full}')
            if not bool(cp.isfinite(guess).all()):
                raise ValueError('trial vectors must be finite')
            guess = cp.stack([space.reduce(x) for x in guess.astype(cp.float64, copy=False)])
            if len(_orth(guess, None)) != nroots:
                raise ValueError('trial vectors must be independent after CVS and spin projection')

        imds = es.get_imds(eris)
        action = es.matvec(imds, eris)
        diag = es.get_diag(imds, eris)
        diag = cp.concatenate((diag[space.singles], diag[space.first]))

        def sigma(x):
            return space.reduce(action(space.expand(x)))

        sizes = (len(space.singles), len(space.first))
        # Check one root beyond the window. An arbitrary last vector from
        # a degenerate subspace cannot define the intensity of the group.
        count = min(nroots + 1, space.size)
        w, y, conv, res = _solve_block(es, sigma, diag, count, guess, sizes, nsingles=sizes[0])
        if not bool(cp.isfinite(w).all() & cp.isfinite(y).all() & cp.isfinite(res).all()):
            raise ArithmeticError('nonfinite CVS eigenpair')
        if not bool(conv.all() & (res < self.tol_residual).all()):
            raise RuntimeError(f'CVS-{self._kind.upper()} did not converge. Residuals {cp.asnumpy(res)}')
        es.cvs_core_orbitals = self.core_orbitals
        es.cvs_group_tol = 1.e-8
        split = count > nroots and float(abs(w[nroots]-w[nroots-1])) <= es.cvs_group_tol
        if split:
            warnings.warn('nroots cuts a degenerate CVS group. Increase nroots and sum '
                          'strengths over the complete group.', RuntimeWarning, stacklevel=4)
        w, y, conv, res = (a[:nroots] for a in (w, y, conv, res))
        es.U = cp.empty((space.full, nroots))
        for i, x in enumerate(y):
            es.U[:, i] = space.expand(x)
        es.E = w
        es.X = es.P = None
        if self.compute_properties:
            p, x = es.get_properties(nroots)
            if not bool(cp.isfinite(p).all() & cp.isfinite(x).all()):
                raise ArithmeticError('nonfinite CVS transition properties')
            if self._kind == 'ee':
                es.transition_dipole = np.sqrt(2.) * cp.einsum(
                    'xpq,npq->nx', cp.asarray(self.dip_mom), x)
            self.P = es.P = cp.asnumpy(p)
            self.X = es.X = cp.asnumpy(x)
        self.E = es.E = cp.asnumpy(w)
        self.U = es.U = cp.asnumpy(es.U)
        self.conv = es.conv = cp.asnumpy(conv)
        self.residual = es.residual = cp.asnumpy(res)
        self.truncated_multiplet = es.truncated_multiplet = split
        for k, energy in enumerate(self.E):
            logger.info(self, 'CVS-%s-ADC(2) root %d  %.10f Eh  |r|=%.3g',
                        self._kind.upper(), k, energy, self.residual[k])
        return self.E, self.U, self.P, self.X

    def _require(self, properties=True):
        if self._adc_es is None:
            raise RuntimeError('run the CVS kernel first')
        if properties and self.P is None:
            raise ValueError('run with compute_properties=True')

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError('use the restricted CVS kernel with the selected sector')

    ip_adc = ip_cvs_adc = ea_adc = ee_adc = _unsupported

    def _unsupported_density(self, *args, **kwargs):
        raise NotImplementedError('for fixed-orbital densities of CVS-IP or isolated CVS-EE roots '
                                  'use electrolites.adc_population.solve')

    make_ref_rdm1 = make_rdm1 = _unsupported_density


class CVSIP(_CVS):
    """Doublet core ionizations. P contains spin-summed factors 2 ||X||².

    Select the first ncvs occupied spatial orbitals or core_orbitals in
    the original zero-based RHF order. The default correlates the selected
    orbitals and includes configurations with two selected holes.
    """
    _kind = 'ip'

    def __init__(self, mf, ncvs=None, *, core_orbitals=None, frozen=None,
                 correlate_core=True, include_double_core=True, method='adc(2)',
                 compute_properties=True, approx_trans_moments=False):
        super().__init__(mf, ncvs, core_orbitals, frozen, correlate_core, include_double_core,
                         method, compute_properties, approx_trans_moments)

    def one_hole_weights(self):
        """Squared single-hole coefficients per selected spatial MO and root."""
        self._require(False)
        return self.U[self._holes]**2

    def spectrum(self, grid_ev, fwhm_ev):
        """Spin-summed sudden XPS strength per eV with Lorentzian lines."""
        self._require()
        return self._spectrum(grid_ev, fwhm_ev, self.P)


class CVSEE(_CVS):
    """Neutral singlets with a selected core hole and length-gauge XAS.

    Select the first ncvs occupied spatial orbitals or core_orbitals in
    the original zero-based RHF order. By default the MP ground state
    excludes these orbitals and every excited configuration has one
    selected core hole.
    """
    _kind = 'ee'

    def __init__(self, mf, ncvs=None, *, core_orbitals=None, frozen=None,
                 correlate_core=False, include_double_core=False, method='adc(2)',
                 compute_properties=True, approx_trans_moments=False):
        super().__init__(mf, ncvs, core_orbitals, frozen, correlate_core, include_double_core,
                         method, compute_properties, approx_trans_moments)

    def single_weights(self):
        """1h1p weights by selected spatial hole, summed over particles."""
        self._require(False)
        single = self.U[self._space.singles].reshape(len(self._holes), self._nvir, -1)
        return (single**2).sum(axis=1)

    def transition_dipole(self):
        """Electronic length-gauge transition dipole per root in atomic units."""
        self._require()
        return cp.asnumpy(self._adc_es.transition_dipole)

    def transition_density_ao(self):
        """Spin-summed AO densities (root, particle, hole), in 0k convention."""
        self._require()
        c = cp.asarray(self.mo_coeff)
        return cp.asnumpy(np.sqrt(2.) * (c @ cp.asarray(self.X).swapaxes(1, 2) @ c.T))

    def oscillator_strengths(self, *, polarization=None):
        """Isotropic strengths or absorption for a real linear polarization."""
        self._require()
        if polarization is None:
            return self.P.copy()
        mu = self.transition_dipole() @ self._polarization(polarization)
        return 2.*self.E*mu**2

    def spectrum(self, grid_ev, fwhm_ev, *, polarization=None):
        """XAS oscillator strength per eV with Lorentzian lines."""
        return self._spectrum(grid_ev, fwhm_ev, self.oscillator_strengths(polarization=polarization))
