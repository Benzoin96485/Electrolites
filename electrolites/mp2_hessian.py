"""Analytic MP2 and RI-MP2 nuclear force constants."""
import numpy as np

from ._mp2_raman import Static, _fit
from ._nuclear_response import _origin
from ._population import host

__all__ = ['kernel', 'gradient', 'directional', 'infrared']


def _run(mf, frozen, auxbasis, c_os, c_ss, hessian):
    if getattr(mf.mo_occ, 'ndim', None) == 2:
        from ._ump2_hessian import directional
        n = mf.mol.natm
        z = directional(mf, frozen=frozen, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss,
                        gradient_only=not hessian)
        if not hessian:
            return z.reshape(n, 3)
        a = z['hessian']
        z['hessian_asymmetry'] = float(np.max(abs(a-a.T)))
        z['hessian'] = a.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
        z['gradient'] = z['gradient'].reshape(n, 3)
        return z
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

    Use canonical RHF or all-electron UHF orbitals. Specify an independent
    correlation fit in auxbasis for RI-MP2 with exact, RI-J or RI-JK SCF.
    Omitting it selects conventional MP2 with exact SCF. Frozen orbitals
    remain in the reference response. c_os and c_ss weight the opposite-
    and same-spin energies. Scalar molecular ECPs on RHF use effective ionic
    charges and include motion of each potential center. This in-core
    calculation returns host arrays.
    """
    return _run(mf, frozen, auxbasis, c_os, c_ss, True)


def directional(mf, directions=None, *, fields=None, frozen=0, auxbasis=None, c_os=1.,
                c_ss=1., backend=None):
    """Joint energy derivatives using spin-resolved, all-electron MP2.

    directions in bohr has shape (n, natm, 3) or (natm, 3) for a single
    direction. Omit it for Cartesian derivatives. fields (n, 3) gives
    simultaneous uniform electric fields in atomic units. The nuclear
    dipole is included. components and gradients split the derivatives
    into reference, aa, ab and bb terms with the requested scaling.
    Explicitly select 'numpy' or 'cupy' to override the reference backend.
    """
    from ._ump2_hessian import directional as response
    return response(mf, directions, fields=fields, frozen=frozen, auxbasis=auxbasis,
                    c_os=c_os, c_ss=c_ss, backend=backend)


def infrared(mf, *, frozen=0, auxbasis=None, c_os=1., c_ss=1., mass=None, cutoff=0.,
             backend=None):
    """All-electron HF-based MP2 harmonic IR with an analytic polar tensor."""
    from .vibrations import ir_modes

    mol = mf.mol
    n = 3*mol.natm
    eye = np.eye(n+3)
    z = directional(mf, eye[:, :n].reshape(-1, mol.natm, 3), fields=eye[:, n:],
                    frozen=frozen, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss, backend=backend)
    h, g = z['hessian'], z['gradient']
    force = h[:n, :n].reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    apt = -h[:n, n:].reshape(mol.natm, 3, 3)
    modes = ir_modes(mol, force, apt, mass=mass, cutoff=cutoff)
    return dict(hessian=force, gradient=g[:n].reshape(-1, 3), dipole=-g[n:],
                polarizability=-h[n:, n:], apt=apt, response=z, **modes)
