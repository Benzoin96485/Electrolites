"""Molecular CVS-IP-ADC(2) and sudden-approximation XPS from UHF.

Use the active IP intermediate states of :mod:`electrolites.uadc_gpu`.
CVS acts only on the ionized configurations. The ground-state amplitudes
and the external MO index of the transition matrix are unprojected.
"""
import numpy as np
from pyscf.data.nist import HARTREE2EV

from .uadc_gpu import UADC, _blocks, _integer

__all__ = ['CVSIP']


def _core_indices(ncvs, core_orbitals, occupations, masks):
    """Require exactly one selector in the original, occupied-first UHF MOs."""
    if (ncvs is None) == (core_orbitals is None):
        raise ValueError('specify exactly one of ncvs and core_orbitals')
    if ncvs is not None:
        if not _integer(ncvs) or not 1 <= ncvs <= min(int(n.sum()) for n in occupations):
            raise ValueError('ncvs must be a positive occupied count valid for both spins')
        core_orbitals = (tuple(range(ncvs)),) * 2
    if (not isinstance(core_orbitals, (list, tuple, np.ndarray))
            or (isinstance(core_orbitals, np.ndarray) and core_orbitals.ndim == 0)
            or len(core_orbitals) != 2):
        raise ValueError('core_orbitals needs alpha and beta index lists')
    result = []
    for group, occ, active in zip(core_orbitals, occupations, masks):
        if (not isinstance(group, (list, tuple, np.ndarray))
                or (isinstance(group, np.ndarray) and group.ndim != 1)
                or not len(group)
                or not all(_integer(i) and 0 <= i < int(occ.sum()) for i in group)
                or len(set(group)) != len(group)):
            raise ValueError('each spin needs distinct occupied core orbital indices')
        indices = tuple(sorted(map(int, group)))
        if not active[list(indices)].all():
            raise ValueError('a selected core orbital cannot be frozen')
        result.append(indices)
    return tuple(result)


def _projector(occ, vir, core):
    """Full IP indices by block, retaining at least one selected hole.

    For equal spins the packed pairs have i > j. For opposite spins the
    first hole has the spin of the particle. Leave the original ordering
    intact so that no antisymmetric-pair sign conversion is needed.
    """
    edges = np.cumsum((0, *_blocks('ip', occ, vir)))
    a, b = core
    va, vb = vir

    def same(mask):
        i, j = np.tril_indices(len(mask), -1)
        return mask[i] | mask[j]

    def repeat(start, keep, n):
        base = start + np.flatnonzero(keep)
        return (base + np.arange(n)[:, None] * keep.size).ravel()

    mixed = a[:, None] | b[None, :]
    return (np.flatnonzero(a), edges[1] + np.flatnonzero(b),
            repeat(edges[2], same(a), va), repeat(edges[3], mixed.T, vb),
            repeat(edges[4], mixed, va), repeat(edges[5], same(b), vb))


class _Spectrum:
    @staticmethod
    def _polarization(polarization):
        """Real unit vector. Scale before taking the norm to avoid overflow."""
        vec = np.asarray(polarization)
        if vec.shape != (3,) or vec.dtype.kind not in 'fiu' or not np.isfinite(vec).all():
            raise ValueError('polarization must be a finite real three-vector')
        vec = vec.astype(float)
        scale = max(abs(vec))
        if not 0. < scale < np.inf:
            raise ValueError('polarization must be a nonzero direction')
        vec /= scale
        return vec / np.linalg.norm(vec)

    def _spectrum(self, grid_ev, fwhm_ev, strengths, channels=None):
        grid, width = np.asarray(grid_ev), np.asarray(fwhm_ev)
        if (grid.ndim != 1 or not grid.size or grid.dtype.kind not in 'fiu'
                or not np.isfinite(grid).all()):
            raise ValueError('provide a finite one-dimensional real grid in eV')
        if (width.ndim != 0 or width.dtype.kind not in 'fiu'
                or not np.isfinite(width) or float(width) <= 0.):
            raise ValueError('provide a finite positive FWHM in eV')
        gamma = .5 * float(width)
        grid = grid.astype(float, copy=False)
        if not np.finfo(float).tiny <= gamma < np.inf or not np.isfinite(grid).all():
            raise ValueError('grid and half-width must fit in double precision')
        result = np.zeros_like(grid)
        with np.errstate(over='ignore'):  # distant tails can safely round to zero
            for i, (center, strength) in enumerate(zip(self.E * HARTREE2EV, strengths)):
                if channels is None or channels[i]:
                    result += (strength / np.pi / gamma) / (1. + ((grid - center) / gamma)**2)
        return result


class _CVS(_Spectrum, UADC):
    """Common orbital selection and broadening for charged and neutral CVS."""

    def _select_core(self, ncvs, core_orbitals):
        self._core = _core_indices(ncvs, core_orbitals, self.mo_occ, self._masks)
        self._ncvs = None if ncvs is None else int(ncvs)
        keep = []
        for indices, active, count in zip(self._core, self._masks, self._nocc):
            selected = np.zeros_like(active)
            selected[list(indices)] = True
            keep.append(selected[active][:count])
        self._core_masks = tuple(keep)

    @property
    def ncvs(self):
        """Prefix count or None for explicit orbital selections."""
        return self._ncvs

    @property
    def core_orbitals(self):
        """Selected original occupied MO indices for each spin."""
        return self._core

    @property
    def configuration_indices(self):
        """Retained rows of the active ISR basis in increasing order."""
        return np.concatenate(self._indices)


class CVSIP(_CVS):
    """Spin-resolved core ionization from a canonical molecular UHF reference.

    Choose the first ``ncvs`` occupied orbitals of each spin or supply
    ``core_orbitals=(alpha_indices, beta_indices)``. Both selectors refer
    to zero-based **original** UHF orbitals, before freezing. Each spin
    must have at least one selected occupied orbital. Only nonselected
    orbitals may be frozen. The choice is fixed at construction.

    The inherited kernel returns the lowest roots over both spin sectors.
    Guesses and returned columns use the standard full active IP vector
    order. Guesses must remain independent after projection. Residuals
    are measured in the selected space. Energies are in Hartree.

    >>> from electrolites.uadc_cvs import CVSIP
    >>> solver = CVSIP(uhf, ncvs=1)
    >>> energies, vectors, poles, amplitudes = solver.kernel(nroots=2)
    >>> dyson_alpha, dyson_beta = solver.compute_dyson_mo()
    """

    def __init__(self, mf, ncvs=None, *, core_orbitals=None, frozen=None,
                 method='adc(2)', compute_properties=True, approx_trans_moments=False):
        super().__init__(mf, frozen=frozen, method_type='ip', method=method,
                         compute_properties=compute_properties,
                         approx_trans_moments=approx_trans_moments)
        self._select_core(ncvs, core_orbitals)
        self._indices = _projector(self._nocc, self._nvir, self._core_masks)

    def _ip_projection(self):
        if self.method_type.lower() != 'ip':
            raise NotImplementedError('CVSIP supports ionization potentials (ip) only')
        return self._indices

    _projection = _ip_projection

    def one_hole_weights(self):
        """Squared 1h coefficients, one row per selected MO of each spin."""
        if self.U is None:
            raise RuntimeError('run the CVSIP kernel first')
        return tuple(self.U[rows]**2 for rows in self._indices[:2])

    def spectrum(self, grid_ev, fwhm_ev, *, spin=None):
        """Lorentzian XPS envelope in pole strength per eV.

        Positive binding energies and the full width at half maximum are
        in eV. By default sum both removal channels. Select 'alpha' or
        'beta' for a single channel. Each line integrates to its pole
        strength over the real axis, with no finite-grid renormalization.
        """
        self._state()
        if spin is not None and (not isinstance(spin, str) or spin not in ('alpha', 'beta')):
            raise ValueError('spin must be alpha, beta or None')
        channels = None if spin is None else tuple(label == spin for label in self.spin_channels)
        return self._spectrum(grid_ev, fwhm_ev, self.P, channels)
