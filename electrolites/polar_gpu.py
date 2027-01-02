"""Static and frequency-dependent dipole polarizability on the GPU, RHF/RKS
and UHF/UKS (`docs/FEATURE_TARGETS_PYSCF_2.13.md` O3).

The dipole operator is relative to the nuclear charge centre. The
coupled response solver in _polar_response also supports quadrupoles
and imaginary frequencies through electrolites.multipole.

    a = electrolites.polar_gpu.polarizability(gpu_mf, freq=0.05)  # (3, 3)
    b = electrolites.polar_gpu.hyperpolarizability(gpu_mf)        # (3, 3, 3)

Static first hyperpolarizabilities share the spin-resolved XC third
derivative contractions with the CPU implementation.
"""
import numpy as np
import cupy as cp


def _dipole_ints(mol):
    charges = mol.atom_charges()
    coords = mol.atom_coords()
    centre = np.einsum('i,ix->x', charges, coords) / charges.sum()
    with mol.with_common_orig(centre):
        return cp.asarray(mol.intor_symmetric('int1e_r', comp=3))


def polarizability(mf, freq=0., tol=1e-9, max_cycle=50, *, tau='canonical'):
    """alpha(freq), (3, 3) a.u. Set tau='dobson' for meta-GGA current response."""
    from ._polar_response import susceptibility
    from .multipole import _prepare, _reference
    if not np.isscalar(freq) or not np.isfinite(freq) or (np.real(freq) and np.imag(freq)):
        raise ValueError('expected a real or purely imaginary frequency')
    if (tau != 'canonical' or mf.mol.has_ecp() or
            (mf.mol.nelectron == 2 and hasattr(mf, 'xc')
             and mf._numint._xc_type(mf.xc) == 'MGGA')):
        _reference(mf, tol, max_cycle, allow_single=True, allow_ecp=True)
    mf, current = _prepare(mf, cp, tau, odd=bool(freq))
    alpha, _ = susceptibility(mf, _dipole_ints(mf.mol), cp, tol, max_cycle, freq,
                              current=current)
    return cp.asnumpy(alpha)


def _response_U(mf, tol, max_cycle):
    """Static first-order orbital responses U_x (vo) to the three dipole
    perturbations, with h1 and the orbitals; per spin."""
    from ._polar_response import static_response
    return static_response(mf, _dipole_ints(mf.mol), cp, tol, max_cycle)


def hyperpolarizability(mf, tol=1e-10, max_cycle=50):
    """Static first hyperpolarizability beta, including the XC third derivative."""
    from .multipole import hyperpolarizability as beta
    z = mf.mol.atom_charges()
    return beta(mf, origin=z @ mf.mol.atom_coords()/z.sum(), tol=tol, max_cycle=max_cycle)
