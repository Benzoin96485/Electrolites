"""Track full-moment RHF ADC(2) roots by cross-geometry AO overlap."""
import numpy as np
from pyscf.adc import radc_ip_cvs

from ._population import host
from .adc_population import _check_roots, _spectrum
from .uadc_tracking import Selection, _ADCTracker, _Frame, _check_charged_transform, _gram

__all__ = ['RADCTracker', 'Selection']


def _frame(adc):
    xp, es = _spectrum(adc, allow_charged_df=True)
    _check_charged_transform(adc, es, xp)
    if getattr(es, 'truncated_multiplet', False):
        raise ValueError('complete the last degenerate CVS group before tracking')
    _check_roots(es, range(len(es.E)))
    mol = es.mol
    overlap = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    c = xp.asarray(es.mo_coeff)
    if not bool(xp.allclose(c.T @ overlap @ c, xp.eye(c.shape[1]), rtol=0., atol=1.e-7)):
        raise ValueError('expected orthonormal active RHF orbitals')
    x = xp.asarray(es.X)
    ee = es.method_type == 'ee'
    if ee:
        # Two equal transition blocks X/sqrt(2) have the same direct-sum
        # metric as a single copy of X. The physical dipole uses sqrt(2) X.
        ao = c @ x.swapaxes(1, 2) @ c.T
        if not bool(xp.allclose(xp.einsum('npq,pq->n', ao, overlap), 0., atol=1.e-7)):
            raise ValueError('nonzero EE transition electron count')
        mu = xp.einsum('npq,xpq->nx', ao, xp.asarray(mol.intor('int1e_r', comp=3)))
        strength = 4./3 * es.E * host((mu**2).sum(axis=1))
    else:
        # Spin-summed Dyson metric for the two members of a doublet.
        ao = np.sqrt(2.) * (x.T @ c.T)
    ao = ao[:, None]
    gram = _gram(ao, ao, overlap)
    gram = .5 * (gram + gram.T)
    if not np.allclose(strength if ee else gram.diagonal(), es.P, rtol=1.e-7, atol=1.e-8):
        raise ValueError('ADC transition moments disagree with their strengths')
    core = ()
    model = ()
    if isinstance(es, radc_ip_cvs.RADCIPCVS):
        core = (es.mo_coeff[:, :es.ncvs].copy(),)
        model = (True, True)
    elif hasattr(es, 'cvs_core_orbitals'):
        core = (es.mo_coeff_hf[:, list(es.cvs_core_orbitals)].copy(),)
        model = (adc.correlate_core, adc.include_double_core)
    atoms = tuple((mol.atom_pure_symbol(i), mol.atom_charge(i)) for i in range(mol.natm))
    problem = (es.method_type, mol.charge, mol.spin, atoms, model, tuple(q.shape[1] for q in core))
    return es.E, _Frame(mol, problem, core, ao, gram)


class RADCTracker(_ADCTracker):
    """Follow isolated RHF ADC(2) roots or one complete spatial subspace.

    Use update(adc) for a completed step or with tracker.trial(adc) to
    defer commitment until successful exit. Indices start at zero.
    Weights are spin-summed pole strengths for IP/EA and squared
    transition norms for singlet EE. See docs/M3_RADC_CHARGED.md.
    """
    _frame = staticmethod(_frame)
