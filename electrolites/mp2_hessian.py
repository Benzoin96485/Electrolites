"""Analytic closed-shell MP2 and RI-MP2 nuclear force constants."""
import numpy as np

from ._mp2_raman import Static, _fit
from ._nuclear_response import _origin
from ._population import host

__all__ = ['kernel', 'gradient']


def _run(mf, frozen, auxbasis, c_os, c_ss, hessian):
    with _origin(mf.mol):
        fit = _fit(mf, auxbasis, True)
        ref = Static(mf, frozen, hessian, True, interactions=fit,
                     c_os=c_os, c_ss=c_ss, allow_ecp=True)
        g = -host(ref._forces(ref.full, ref.gamma, []))
        g += ref._gradient().grad_nuc()
        if not np.isfinite(g).all():
            raise RuntimeError('nonfinite MP2 nuclear gradient')
        if not hessian:
            return g
        return dict(gradient=g, hessian=ref.hessian, hessian_asymmetry=ref.hess_error,
                    e_corr=ref.emp2, frozen=ref.frozen, backend='cpu' if ref.xp is np else 'gpu',
                    canonical_residual=ref.canonical, response_residual=ref.residual)


def gradient(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Total nuclear gradient (atom, xyz) in Eh/bohr using the options of kernel."""
    return _run(mf, frozen, auxbasis, c_os, c_ss, False)


def kernel(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1.):
    """Total gradient and Hessian (atom, atom, xyz, xyz) in atomic units.

    Use a canonical closed-shell RHF reference. Specify an independent
    correlation fit in auxbasis for RI-MP2 with exact, RI-J or RI-JK SCF.
    Omitting it selects conventional MP2 with exact SCF. Frozen orbitals
    remain in the reference response. c_os and c_ss weight the opposite-
    and same-spin energies. Scalar molecular ECPs use effective ionic
    charges and include motion of each potential center. This in-core
    calculation returns host arrays.
    """
    return _run(mf, frozen, auxbasis, c_os, c_ss, True)
