"""Total nuclear second derivatives for isolated restricted full TDHF/TDDFT roots."""
from . import tda_hessian

__all__ = ['analyze', 'kernel', 'gradient']


def analyze(td, state=1, *, min_gap=1.e-6, block_size=512, root_tol=1.e-7, max_memory=None):
    """Analytic Hessian of the total excited energy in Hartree/bohr².

    Supply a converged singlet or triplet full TD root (one-based state)
    on a conventional RHF/RKS reference. The same-spin problem must be
    stable and the chosen frequency separated by min_gap in Hartree
    from all other signed frequencies, including the negative partner.
    Dense orbital and excitation responses are intended for small systems.
    max_memory is the estimated incremental workspace limit in decimal MB.
    root_tol bounds the supplied eigenvector residual in Hartree. Both
    CPU and GPU results are returned on the host. See docs/M3_TD_HESSIAN.md.
    """
    return tda_hessian._second(td, state, min_gap, block_size, root_tol, max_memory, full=True)


def kernel(td, state=1, **kwargs):
    """Return (atom, atom, xyz, xyz) total second derivatives in Hartree/bohr²."""
    return analyze(td, state, **kwargs)['hessian']


def gradient(td, state=1, *, block_size=512, root_tol=1.e-7, max_memory=None):
    """Total analytic full TD gradient (Hartree/bohr), without a dense spectrum check."""
    return tda_hessian._prepare(td, state, block_size, root_tol, max_memory,
                                second=False, full=True)[0]
