"""Total TDA and TDHF/TDDFT gradients with molecular scalar ECPs in vacuum."""
from numbers import Integral

from . import excited_population, td_window_grad, utd_window_grad
from ._doubles_window import _SelectedResponse
from ._frozen_td import _SpinWindowResponse, _WindowResponse
from ._population import host

__all__ = ['analyze', 'kernel']


def analyze(td, state=1, *, grid_response=True, block_size=512, tol=1.e-10,
            max_cycle=80, root_tol=1.e-6, canonical_tol=1.e-6, max_memory=None):
    """Differentiate SCF plus one isolated excitation of the valence system.

    Supply a computed native RHF/RKS singlet or triplet, or a
    spin-conserving UHF/UKS root. Use a full orbital space in vacuum.
    State numbers start at one. Densities stay on the SCF backend and
    are spin-summed for restricted states or spin-resolved otherwise.
    The NumPy gradient includes effective nuclear repulsion and both AO
    and potential motion in the scalar ECP. See docs/M3_TD_ECP_GRAD.md.
    """
    if not excited_population._scalar_ecp(td):
        raise NotImplementedError('supply a molecular scalar-ECP reference in vacuum')
    frozen = getattr(td, 'frozen', None)
    if (isinstance(td, (_SelectedResponse, _WindowResponse, _SpinWindowResponse)) or
            (frozen is not None and not (isinstance(frozen, Integral) and frozen == 0))):
        raise NotImplementedError('supply a native root with the full orbital space')
    unrestricted = host(td._scf.mo_occ).ndim == 2
    driver = utd_window_grad if unrestricted else td_window_grad
    result = driver._analyze(td, state, grid_response=grid_response, block_size=block_size,
                             tol=tol, max_cycle=max_cycle, root_tol=root_tol, gap_tol=1.e-7,
                             canonical_tol=canonical_tol, max_memory=max_memory, scalar_ecp=True)
    if unrestricted:
        result['spin'] = 'unrestricted'
    return result


def kernel(td, state=1, **kwargs):
    """Return the total state gradient (natm, 3) in Eh/bohr."""
    return analyze(td, state, **kwargs)['gradient']
