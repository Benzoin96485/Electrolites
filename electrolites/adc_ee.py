"""Valence EE-ADC(2) with physical trial spaces and independent rank checks.

See docs/M3_ADC_EE.md for the spin convention and cost of window checks.
"""
from numbers import Integral, Real
from types import MethodType

import numpy as np
from pyscf import scf
from pyscf.adc import radc, radc_ee, uadc, uadc_ee

from . import _adc_symmetric, _uadc_ee, radc_count, uadc_count
from ._adc_solve import _Amplitudes, _run
from ._population import host
from ._radc_space import _Space

__all__ = ['solve']


def _frozen(spec, nocc, nmo):
    """Resolve one spin or spatial selection in the original MO numbering."""
    if spec is None:
        return ()
    if isinstance(spec, Integral) and not isinstance(spec, bool):
        if not 0 <= spec < nocc:
            raise ValueError('frozen core count must leave an occupied orbital')
        return tuple(range(spec))
    if (not isinstance(spec, (tuple, list, np.ndarray)) or np.ndim(spec) != 1
            or any(isinstance(i, bool) or not isinstance(i, Integral)
                   or not 0 <= i < nmo for i in spec) or len(set(spec)) != len(spec)):
        raise ValueError('use distinct frozen orbital indices in the original MO range')
    if len([i for i in spec if i < nocc]) >= nocc or len([i for i in spec if i >= nocc]) >= nmo-nocc:
        raise ValueError('leave occupied and virtual orbitals active')
    return tuple(sorted(map(int, spec)))


class _EE(_Amplitudes):
    """PySCF amplitudes, sigma and full moments in a physical EE space."""
    def ee_adc(self, nroots, guess, eris):
        es = self.excited(self)
        es.matvec = MethodType(_uadc_ee._bound(es.matvec.__func__, eris), es)
        _eigenpairs(es, nroots, eris, isinstance(self, uadc.UADC))
        es.P, es.X = es.get_properties(nroots)
        return es.E, es.U, es.P, es.X, es


class _RADC(_EE, radc.RADC):
    excited = radc_ee.RADCEE


class _UADC(_EE, uadc.UADC):
    excited = uadc_ee.UADCEE


def _eigenpairs(es, nroots, eris, uhf):
    sigma, diag = es.gen_matvec(eris=eris)
    occ, vir = es._nocc, es._nvir
    ns = int(np.dot(occ, vir))
    if uhf:
        i, j = occ
        a, b = vir
        blocks = (i*a, j*b, i*(i-1)*a*(a-1)//4, i*j*a*b, j*(j-1)*b*(b-1)//4)
        action = sigma
    else:
        space = _Space.valence('ee', occ, vir)
        diag = np.concatenate((diag[space.singles], diag[space.first]))
        blocks = (ns, len(space.first))

        def action(v):
            return space.reduce(sigma(space.expand(v)))

    if nroots > len(diag):
        raise ValueError(f'nroots exceeds the physical EE dimension {len(diag)}')
    count = min(nroots+2, len(diag))
    e, v, conv, res = _adc_symmetric.solve_block(
        es, action, diag, count, None, blocks, xp=np, nsingles=ns)
    if not np.all(conv) or not np.all(res < es.tol_residual):
        raise RuntimeError('incomplete or unconverged EE root window')
    es.E = e[:nroots]
    es.U = v[:nroots].T if uhf else np.column_stack([space.expand(x) for x in v[:nroots]])
    # Tracking recomputes the residual in the original coordinates for every candidate.


def _solve(mf, uhf, frozen, nroots, backend, auxbasis, root_tol):
    if backend == 'cpu':
        adc = (_UADC if uhf else _RADC)(mf, frozen=frozen)
    else:
        from . import adc_gpu, uadc_gpu
        adc = (uadc_gpu.UADC if uhf else adc_gpu.RADC)(mf, frozen=frozen)
    adc.method_type = 'ee'
    return _run(adc, nroots, backend, auxbasis, root_tol)
