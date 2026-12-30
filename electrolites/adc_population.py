"""Fixed-orbital state populations from closed-shell EE-ADC(2) singlets.

Use solve(adc, indices=(0, 1)) after a PySCF or Electrolites RADC kernel
with compute_properties=True and approx_trans_moments=False.
"""
from copy import copy
from numbers import Integral

import numpy as np
from pyscf.adc import radc, radc_ee

from ._population import array_module
from ._state_population import NDO, NTO, State

__all__ = ['solve', 'State', 'NDO', 'NTO']


def _reference(es, xp):
    """One spin of the second-order ground density in the active MO space."""
    doubles = xp.asarray(es.t2[0])
    singles = xp.asarray(es.t1[0])
    a = 2*doubles - doubles.swapaxes(2, 3)
    oo = xp.eye(es._nocc) - xp.einsum('ijab,kjab->ik', a, doubles)
    vv = xp.einsum('ijab,ijcb->ac', a, doubles)
    return xp.vstack((xp.hstack((oo, singles)), xp.hstack((singles.T, vv))))


def _check_roots(es, indices):
    if not indices or any(isinstance(i, bool) or not isinstance(i, Integral) or
                          i < 0 or i >= len(es.E) for i in indices):
        raise ValueError('select one or more computed zero-based ADC roots')
    if len(set(indices)) != len(indices):
        raise ValueError('select each ADC index once')
    if any(not np.isrealobj(x) or not np.isfinite(x).all() for x in (es.E, es.P, es.U, es.X)):
        raise ValueError('expected finite real EE eigenpairs and moments')
    tolerance = getattr(es, 'cvs_group_tol', 1.e-9)
    for i in indices:
        if (np.count_nonzero(abs(es.E-es.E[i]) <= tolerance) > 1
                or (i == len(es.E)-1 and getattr(es, 'truncated_multiplet', False))):
            raise ValueError('state populations require isolated EE roots')
    if hasattr(es, 'conv'):
        if not np.atleast_1d(es.conv)[list(indices)].all():
            raise RuntimeError('requested EE-ADC roots did not converge')
    else:
        # PySCF 2.13 logs the convergence flags without storing them.
        action, _ = es.gen_matvec(eris=es.transform_integrals())
        for i in indices:
            v = es.U[:, i]
            residual = np.linalg.norm(action(v.copy()) - es.E[i]*v)
            if not np.isfinite(residual) or residual > es.tol_residual * max(1., np.linalg.norm(v)):
                raise RuntimeError('requested EE-ADC root exceeds the residual tolerance')


def solve(adc, indices=(0,)):
    """Analyze selected roots without changing the stored Davidson vectors.

    Return a tuple of State objects in the requested order on the ADC
    backend. Each state uses the full AO basis, including any frozen core.
    The transition density is spin adapted to reproduce the oscillator
    strength of the singlet. No orbital response is included.
    """
    if not isinstance(adc, radc.RADC):
        raise TypeError('use a restricted ADC object')
    if not adc._scf.converged:
        raise RuntimeError('converge the reference first')
    es = getattr(adc, '_adc_es', None)
    if es is None or es.E is None:
        raise RuntimeError('run the ADC kernel first')
    if (es.method.lower() != 'adc(2)' or es.method_type.lower() != 'ee'
            or es.mol.spin or es._scf.istype('KohnShamDFT')):
        raise NotImplementedError('only closed-shell EE-ADC(2) singlets are supported')
    if es.P is None or es.X is None or es.t1[0] is None or es.t2[1] is None:
        raise ValueError('run with compute_properties=True and approx_trans_moments=False')
    indices = tuple(indices)
    _check_roots(es, indices)
    xp = array_module(es.t2[0])
    if xp is np:
        kernel = radc_ee
    else:
        from .adc_gpu import EE as kernel
    # The singlet metric for doubles differs from the Euclidean norm.
    # The normalization in get_properties is in-place, so use a new array.
    es = copy(es)
    es.U = xp.asarray(es.U[:, list(indices)].copy())
    vectors = kernel.renormalize_eigenvectors(es, len(indices))
    c = xp.asarray(es.mo_coeff)
    mask = ~adc.get_frozen_mask() & (adc.mo_occ > 0)
    core = xp.asarray(es.mo_coeff_hf[:, mask])
    frozen = core @ core.T

    def pair(d):
        return xp.stack((d, d))

    ground = pair(frozen + c @ _reference(es, xp) @ c.T)
    states = []
    mol = es.mol.copy()
    method = 'CVS-EE-ADC(2)' if hasattr(es, 'cvs_core_orbitals') else 'EE-ADC(2)'
    for i, v in zip(indices, vectors.T):
        one = kernel.make_rdm1_eigenvectors(es, v, v)
        excited = pair(frozen + c @ (.5*one) @ c.T)
        # PySCF's leading singles occupy the ov block and f = 4/3 w |r.X|^2.
        # Use the same particle-row, hole-column convention as EOM 0k.
        td = pair(c @ (xp.asarray(es.X[i]).T / np.sqrt(2.)) @ c.T)
        omega = float(es.E[i])
        energy = float(adc.scf_energy + es.e_corr) + omega
        states.append(State(mol, int(i), energy, omega, float(es.P[i]), ground, excited,
                            ground, excited, td, td.swapaxes(1, 2), method=method))
    return tuple(states)
