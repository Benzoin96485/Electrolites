"""Shared amplitude equations and explicit fitting choices for ADC(2) solves."""
from types import MethodType

import numpy as np
from pyscf.adc import uadc

from . import _uadc_ee
from ._population import host


class _Amplitudes:
    """PySCF ground state with unambiguous packed virtual pairs."""
    def compute_amplitudes(self, eris):
        # PySCF 2.13 can misread the first axis as a triangular virtual
        # pair. Bind the last-axis version only on local ADC instances.
        fn = super().compute_amplitudes.__func__
        return _uadc_ee._bound(fn, eris)(self, eris)


def _run(adc, nroots, backend, auxbasis, root_tol):
    """Common solve with an explicit HF and correlation integral choice."""
    mf = adc._scf
    adc.compute_properties, adc.approx_trans_moments = True, False
    adc.tol_residual, adc.conv_tol = root_tol, min(1.e-12, root_tol)
    adc.max_cycle, adc.max_space = 160, max(80, 4*nroots)
    if auxbasis is not None:
        adc.density_fit(auxbasis=auxbasis)
    if backend == 'cpu' and auxbasis is None and getattr(mf, 'with_df', None) is not None:
        # With eris=None PySCF would inherit the J/K fit for correlation.
        # Pass conventional integrals explicitly and use the same transform
        # for residual checks. Preserve the fitted HF object for response.
        from pyscf.adc import radc_ao2mo, uadc_ao2mo
        transform = (uadc_ao2mo if isinstance(adc, uadc.UADC) else radc_ao2mo).transform_integrals_outcore
        adc.transform_integrals = MethodType(transform, adc)
        adc.kernel(nroots=nroots, eris=adc.transform_integrals())
    else:
        adc.kernel(nroots=nroots)
    es = adc._adc_es
    energies = host(es.E)
    if (energies.shape != (nroots,) or not np.isfinite(energies).all()
            or np.any(np.diff(energies) < 0.) or not np.all(getattr(es, 'guard_converged', True))):
        raise RuntimeError('incomplete, unordered or unconverged ADC root window')
    if (adc.with_df is not None) != (auxbasis is not None):
        raise RuntimeError('the calculated ADC fit differs from the requested fit')
    return adc
