"""Molecular CVS-IP-ADC(2) and sudden-approximation XPS from UHF.

Use the active IP intermediate states of :mod:`electrolites.uadc_gpu`.
By default CVS acts only on the ionized configurations. The external
MO index of the transition matrix always spans the full active space.
"""
from ._adc_spectrum import _Spectrum, _UnrestrictedIP
from .uadc_gpu import UADC
from ._uadc_space import _Core, _projector

__all__ = ['CVSIP']


class _CVS(_Core, _Spectrum, UADC):
    """Common orbital selection and broadening for charged and neutral CVS."""

    @property
    def ncvs(self):
        """Prefix count or None for explicit orbital selections."""
        return self._ncvs

    def _amplitudes(self, amp, dev, eris):
        if self.correlate_core:
            return super()._amplitudes(amp, dev, eris)

        import cupy as cp
        from ._uadc_ee import masked_amplitudes
        return masked_amplitudes(dev, eris, self._core_masks, amp.compute_amplitudes, cp)


class CVSIP(_UnrestrictedIP, _CVS):
    """Spin-resolved core ionization from a canonical molecular UHF reference.

    Choose the first ``ncvs`` occupied orbitals of each spin or supply
    ``core_orbitals=(alpha_indices, beta_indices)``. Both selectors refer
    to zero-based **original** UHF orbitals, before freezing. Each spin
    must have at least one selected occupied orbital. Only nonselected
    orbitals may be frozen. The choice is fixed at construction.

    By default correlate the selected occupied orbitals and retain all
    two-hole configurations with at least one core hole. Set correlate_core
    or include_double_core to False to exclude the selected orbitals from
    the MP reference or require exactly one selected hole, respectively.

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
                 correlate_core=True, include_double_core=True,
                 method='adc(2)', compute_properties=True, approx_trans_moments=False):
        super().__init__(mf, frozen=frozen, method_type='ip', method=method,
                         compute_properties=compute_properties,
                         approx_trans_moments=approx_trans_moments)
        self._select_core(ncvs, core_orbitals, correlate_core, include_double_core)
        self._indices = _projector(self._nocc, self._nvir, self._core_masks, include_double_core)

    def _ip_projection(self):
        if self.method_type.lower() != 'ip':
            raise NotImplementedError('CVSIP supports ionization potentials (ip) only')
        return self._indices

    _projection = _ip_projection
