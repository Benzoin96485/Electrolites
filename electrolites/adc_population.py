"""Fixed-orbital state populations from closed-shell ADC(2).

Use solve(adc, indices=(0, 1)) after a PySCF or Electrolites RADC kernel
with compute_properties=True and approx_trans_moments=False.
"""
from copy import copy
from numbers import Integral

import numpy as np
from pyscf import scf
from pyscf.adc import radc, radc_ee, radc_ip_cvs

from ._population import array_module
from ._radc_charged import ChargedState, states as _charged_states
from ._state_population import NDO, NTO, State
from .uadc_population import _groups

__all__ = ['solve', 'State', 'ChargedState', 'NDO', 'NTO']


def _reference(es, xp):
    """One spin of the second-order ground density in the active MO space."""
    doubles = xp.asarray(es.t2[0])
    singles = xp.asarray(es.t1[0])
    a = 2*doubles - doubles.swapaxes(2, 3)
    oo = xp.eye(es._nocc) - xp.einsum('ijab,kjab->ik', a, doubles)
    vv = xp.einsum('ijab,ijcb->ac', a, doubles)
    return xp.vstack((xp.hstack((oo, singles)), xp.hstack((singles.T, vv))))


def _isolated_ee(es, indices):
    if not indices or any(isinstance(i, bool) or not isinstance(i, Integral) or
                          i < 0 or i >= len(es.E) for i in indices):
        raise ValueError('select one or more computed zero-based ADC roots')
    if len(set(indices)) != len(indices):
        raise ValueError('select each ADC index once')
    tolerance = getattr(es, 'cvs_group_tol', 1.e-9)
    for i in indices:
        if (np.count_nonzero(abs(es.E-es.E[i]) <= tolerance) > 1
                or (i == len(es.E)-1 and getattr(es, 'truncated_multiplet', False))):
            raise ValueError('state populations require isolated EE roots')


def _root_norm(es, vector):
    """Use the same EE metric as the physical solver for host residuals."""
    if es.method_type != 'ee':
        return np.linalg.norm(vector)
    o, v = es._nocc, es._nvir
    d = vector[o*v:].reshape(o, o, v, v)
    return np.sqrt(np.vdot(vector, vector).real-.5*np.vdot(d, d.swapaxes(2, 3)).real)


def _check_roots(es, indices, *, recheck=False):
    if not np.isfinite(es.tol_residual) or es.tol_residual <= 0.:
        raise ValueError('use a finite positive ADC residual tolerance')
    if es.method_type == 'ee':
        # PySCF stores a redundant ijab block. A vector outside the
        # simultaneous (i,a) <-> (j,b) symmetry can satisfy the redundant
        # equation exactly at a doubles pole, yet give spurious moments.
        o, v = es._nocc, es._nvir
        if es.U.shape[0] != o*v+(o*v)**2:
            raise ValueError('inconsistent restricted EE vector dimension')
        for i in indices:
            doubles = es.U[o*v:, i].reshape(o, o, v, v)
            if np.max(abs(doubles-doubles.transpose(1, 0, 3, 2))) > 1.e-7:
                raise ValueError(f'EE root {i} violates simultaneous pair symmetry')
    if hasattr(es, 'conv'):
        if not np.atleast_1d(es.conv)[list(indices)].all():
            raise RuntimeError('requested ADC roots did not converge')
        if hasattr(es, 'residual'):
            r = es.residual[list(indices)]
            if not np.isfinite(r).all() or np.any(r > es.tol_residual):
                raise RuntimeError('requested ADC root exceeds the residual tolerance')
    # Reapply the host action for EE and signed charged configurations.
    # A changed E or U invalidates a stored residual.
    if not hasattr(es, 'conv') or ((recheck or es.method_type == 'ee') and array_module(es.t2[0]) is np):
        action, _ = es.gen_matvec(eris=es.transform_integrals())
        space = getattr(es, '_cvs_space', None)
        if recheck and es.method_type in ('ip', 'ea') and space is None:
            from ._radc_space import _Space
            space = _Space.valence(es.method_type, es._nocc, es._nvir)
        for i in indices:
            v = es.U[:, i]
            error = action(v.copy()) - es.E[i]*v
            if space is not None:
                # The projected residual has already been reduced to
                # orthonormal coordinates.
                residual = np.linalg.norm(space.projected_residual(v, error))
            else:
                residual = _root_norm(es, error)
            if not np.isfinite(residual) or residual > es.tol_residual * max(1., _root_norm(es, v)):
                raise RuntimeError('requested ADC root exceeds the residual tolerance')


def _spectrum(adc, *, allow_charged_df=False):
    """Common full-moment RADC input checks for populations and tracking."""
    if not isinstance(adc, radc.RADC):
        raise TypeError('use a restricted ADC object')
    if not adc._scf.converged:
        raise RuntimeError('converge the reference first')
    es = getattr(adc, '_adc_es', None)
    if es is None or es.E is None:
        raise RuntimeError('run the ADC kernel first')
    if es is adc:
        raise TypeError('pass the parent RADC solver')
    if (es.method.lower() != 'adc(2)' or es.method_type not in ('ee', 'ip', 'ea')
            or str(adc.method).lower() != es.method or str(adc.method_type).lower() != es.method_type
            or es.mol.spin or not isinstance(es._scf, scf.hf.RHF)
            or es._scf.istype('KohnShamDFT') or es._scf.istype('ROHF')
            or hasattr(es.mol, 'lattice_vectors')):
        raise NotImplementedError('use a completed molecular RHF ADC(2) solve')
    if (es.P is None or es.X is None or es.approx_trans_moments or es.t1[0] is None
            or (es.method_type == 'ee' and es.t2[1] is None)):
        raise ValueError('run with compute_properties=True and approx_trans_moments=False')
    if any(not np.isrealobj(x) or not np.isfinite(x).all() for x in
           (es.E, es.P, es.U, es.X, es.mo_coeff, es.mo_coeff_hf)):
        raise ValueError('expected finite real ADC eigenpairs, moments and orbitals')
    active = adc.get_frozen_mask()
    if not np.array_equal(es.mo_coeff_hf[:, active], es.mo_coeff):
        raise ValueError('frozen selection changed after the ADC solve')
    n = es._nocc + es._nvir
    shape = (len(es.E), n, n) if es.method_type == 'ee' else (n, len(es.E))
    if (es.E.ndim != 1 or not es.E.size or es.P.shape != es.E.shape or es.X.shape != shape
            or es.U.ndim != 2 or es.U.shape[1] != len(es.E)):
        raise ValueError('inconsistent ADC spectrum dimensions')
    xp = array_module(es.t2[0])
    if es.method_type != 'ee':
        if xp is np and not allow_charged_df and (getattr(adc, 'with_df', None) is not None
                                                  or getattr(adc._scf, 'with_df', None) is not None):
            raise NotImplementedError('CPU charged ADC residuals require conventional integrals')
        if not np.allclose(2.*np.sum(es.X**2, axis=0), es.P, rtol=1.e-7, atol=1.e-8):
            raise ValueError('ADC Dyson amplitudes disagree with the reported strengths')
    if isinstance(es, radc_ip_cvs.RADCIPCVS):
        ncvs = es.ncvs
    elif hasattr(es, 'cvs_core_orbitals'):
        ncvs = adc._selector
    else:
        ncvs = None
    if adc.ncvs != ncvs:
        raise ValueError('CVS selection changed after the solve')
    return xp, es


def solve(adc, indices=(0,), *, component=None, group_degenerate=False, degeneracy_tol=None):
    """Analyze selected roots without changing the stored Davidson vectors.

    Return a tuple of State (EE) or ChargedState (IP, EA, CVS-IP) objects
    in the requested order. The AO densities include any frozen core.
    For charged states select the removed or added electron spin with
    component='alpha' or 'beta'. The default 'average' averages both
    doublet densities and sums both intensities. To average a complete
    degenerate spatial group, request all members with group_degenerate=True.
    The default clustering tolerance is 1.e-8 hartree. EE requires isolated
    singlets. All densities are fixed-orbital.
    """
    xp, es = _spectrum(adc)
    if es.method_type != 'ee':
        tol = 1.e-8 if degeneracy_tol is None else degeneracy_tol
        groups = _groups(es.E, indices, group_degenerate, tol)
        selected = [i for group in groups for i in group]
        if getattr(es, 'truncated_multiplet', False) and len(es.E)-1 in selected:
            raise ValueError('incomplete degenerate CVS group, increase nroots')
        _check_roots(es, selected)
        return _charged_states(adc, es, xp, _reference(es, xp), groups, component)
    if component is not None or group_degenerate or degeneracy_tol is not None:
        raise ValueError('component and degenerate groups are for charged roots only')
    indices = tuple(indices)
    _isolated_ee(es, indices)
    _check_roots(es, indices)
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
