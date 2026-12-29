"""Analytic restricted TDA and full TDHF/TDDFT derivatives in LR-C-PCM.

Both spin sectors use the same static ground-state relaxation. Singlet
transitions additionally polarize the surface at the TD dielectric.
See docs/M3_TD_CPCM.md for the energy, signs and derivative conventions.
"""
from . import triplet_grad

__all__ = ['analyze', 'kernel']


def analyze(td, state=1, *, grid_response=True, block_size=512, tol=1.e-10,
            max_cycle=80, root_tol=1.e-6, max_memory=None):
    """Total gradient (hartree/bohr) and relaxed spin-summed AO density.

    Supply an isolated one-based root on a conventional solvated RHF/RKS
    reference. The input TD object selects equilibrium or optical response.
    The cavity follows the nuclei even when grid_response=False freezes
    the KS quadrature. max_memory bounds estimated workspace in decimal MB
    and defaults to the SCF setting.

    Gradients are NumPy arrays. Density matrices stay on the SCF backend.
    cpcm['gradient'] contains the explicit solvent terms already included
    in the total. It is the sum of ground_gradient, difference_gradient
    and transition_gradient at fixed AO densities. The latter uses X+Y
    and vanishes for triplets. Use excited_population.densities(...,
    relaxed=True) for spin blocks without computing nuclear derivatives.
    """
    if getattr(td._scf, 'with_solvent', None) is None:
        raise NotImplementedError('supply an LR-C-PCM TD calculation')
    result = triplet_grad._restricted_gradient(
        td, state, grid_response, block_size, tol, max_cycle, root_tol,
        max_memory=max_memory, split=True)
    result['spin'] = 'singlet' if td.singlet else 'triplet'
    return result


def kernel(td, state=1, **kwargs):
    """Return the total LR-C-PCM state gradient, shape (natm, 3)."""
    return analyze(td, state, **kwargs)['gradient']
