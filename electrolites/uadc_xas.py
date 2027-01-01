"""Molecular core excitations and length-gauge XAS from spin-conserving UADC(2).

The default keeps exactly one selected core hole in the excited manifold
and correlates only the remaining occupied orbitals in the reference.
See docs/M1_UADC_XAS.md for the two independent CVS choices.
"""
import cupy as cp

from .uadc_cvs import _CVS
from ._uadc_ee import _Window, projector as _projector, single_weights as _single_weights

__all__ = ['CVSEE']


class CVSEE(_CVS):
    """Spin-conserving CVS-EE-ADC(2) from a real molecular UHF reference.

    Choose either a prefix count ncvs or core_orbitals=(alpha, beta)
    with original, zero-based occupied MO indices. A selected core MO
    cannot be frozen. Both spin selections must be nonempty.

    correlate_core=True retains selected core orbitals in the MP ground
    amplitudes. include_double_core=True also retains 2h2p configurations
    with two selected holes. The two options are fixed at construction.

    The inherited kernel returns energies in hartree, column vectors in
    the full active EE basis, oscillator strengths and spin-resolved
    transition densities. Dark states count toward nroots.
    """

    def __init__(self, mf, ncvs=None, *, core_orbitals=None, frozen=None,
                 correlate_core=False, include_double_core=False, method='adc(2)',
                 compute_properties=True, approx_trans_moments=False):
        super().__init__(mf, frozen=frozen, method_type='ee', method=method,
                         compute_properties=compute_properties,
                         approx_trans_moments=approx_trans_moments)
        self._select_core(ncvs, core_orbitals, correlate_core, include_double_core)
        self._indices = _projector(self._nocc, self._nvir, self._core_masks, include_double_core)

    def _projection(self):
        if self.method_type.lower() != 'ee':
            raise NotImplementedError('CVSEE supports neutral EE only')
        return self._indices

    single_weights = _single_weights

    def transition_dipole(self):
        """Spin-summed electronic transition dipoles in atomic units, (nroots, 3)."""
        return cp.asnumpy(self._state().transition_dipole)

    def oscillator_strengths(self, *, polarization=None):
        """Isotropic or linearly polarized length-gauge oscillator strengths."""
        dev = self._state()
        if polarization is None:
            return cp.asnumpy(dev.P)
        mu = dev.transition_dipole @ cp.asarray(self._polarization(polarization))
        return cp.asnumpy(2. * dev.E * mu**2)

    def spectrum(self, grid_ev, fwhm_ev, *, polarization=None):
        """Unit-area Lorentzians weighted by oscillator strength, per eV."""
        strengths = self.oscillator_strengths(polarization=polarization)
        return self._spectrum(grid_ev, fwhm_ev, strengths)

class _WindowCVSEE(_Window, CVSEE):
    """The rank-checked adc_ee.solve entry point retains two guard roots."""
    def _secular(self, es, mod, eris, nroots, guess, projection):
        imds = mod.get_imds(es, eris)
        sigma = mod.matvec(es, imds, eris)
        diag = mod.get_diag(es, imds, eris)
        if not isinstance(diag, cp.ndarray) or not bool(cp.isfinite(diag).all()):
            raise ArithmeticError('UADC requires a finite device diagonal')
        return self._projected_pairs(es, eris, nroots, sigma, diag, cp)
