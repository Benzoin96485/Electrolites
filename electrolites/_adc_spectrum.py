"""Host broadening and core-hole weights shared by CPU and CUDA spectra."""
import numpy as np
from pyscf.data.nist import HARTREE2EV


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


class _IP(_Spectrum):
    def _require_ip(self, properties=True):
        if getattr(self, 'U', None) is None:
            raise RuntimeError('run the CVSIP kernel first')
        if properties and self.P is None:
            raise ValueError('run with compute_properties=True')


class _RestrictedIP(_IP):
    def one_hole_weights(self):
        """Squared single-hole coefficients per selected spatial MO and root."""
        self._require_ip(False)
        return self.U[self._holes]**2

    def spectrum(self, grid_ev, fwhm_ev):
        """Spin-summed sudden XPS strength per eV with Lorentzian lines."""
        self._require_ip()
        return self._spectrum(grid_ev, fwhm_ev, self.P)


class _UnrestrictedIP(_IP):
    def one_hole_weights(self):
        """Squared 1h coefficients, one row per selected MO of each spin."""
        self._require_ip(False)
        return tuple(self.U[rows]**2 for rows in self._indices[:2])

    def spectrum(self, grid_ev, fwhm_ev, *, spin=None):
        """Lorentzian XPS envelope in pole strength per eV.

        Positive binding energies and the full width at half maximum are
        in eV. By default sum both removal channels. Select 'alpha' or
        'beta' for a single channel. Each line integrates to its pole
        strength over the real axis, with no finite-grid renormalization.
        """
        self._require_ip()
        if spin is not None and (not isinstance(spin, str) or spin not in ('alpha', 'beta')):
            raise ValueError('spin must be alpha, beta or None')
        channels = None if spin is None else tuple(label == spin for label in self.spin_channels)
        return self._spectrum(grid_ev, fwhm_ev, self.P, channels)
