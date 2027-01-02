"""Shared driver for directional curvatures of standalone RHF local MP2."""
import numpy as np

from ._second import Jet
from ._second_mp2 import SecondMP2
from ._second_orbitals import Orbitals
from .orbital_response import validate_reference
from .reference_cpu import boys_curvature


def prepare(parent, backend, energy_tolerance):
    if backend not in ('numpy', 'cupy'):
        raise ValueError("backend must be 'numpy' or 'cupy'")
    if not np.isfinite(energy_tolerance) or energy_tolerance < 0:
        raise ValueError('energy_tolerance must be finite and nonnegative')
    if getattr(parent, 'integral_backend', 'dense') != 'dense':
        raise NotImplementedError('second response requires dense correlation integrals')
    if hasattr(parent, 'build_solver'):
        if not getattr(parent, '_standalone_mp2', False):
            raise NotImplementedError('second response requires standalone DLPNO-MP2')
        if parent.solver is None:
            if parent.opts.get('fragments') is not None:
                raise NotImplementedError('second response requires standalone MP2 without fragments')
            if parent.mf.mol.spin or getattr(parent.mf.mo_occ, 'ndim', 0) != 1:
                raise NotImplementedError('second response requires a closed-shell RHF reference')
            # Follow the same localized solution as the energy driver.
            # Independent CPU and device localizations may find different
            # stationary points even at the same nuclear geometry.
            parent.kernel()
        base = parent.solver
    else:
        base = parent
    if getattr(base, 'stop_after', None) != 'mp2' or getattr(base, 'fragment_plan', None) is not None:
        raise NotImplementedError('second response requires standalone MP2 without fragments')
    validate_reference(base)
    if not base.e:
        base.kernel()
    if 'lmp2' not in base.e or 'tot' not in base.e:
        raise RuntimeError('a completed MP2 energy is required')
    if getattr(parent, 'e', {}) and not np.isclose(
            parent.e['tot'], base.e['tot'], atol=energy_tolerance, rtol=0.):
        raise RuntimeError('parent and solver MP2 energies disagree')
    orbitals = Orbitals(base)
    orbitals.boys_info = boys_curvature(base.mol, orbitals.l)[0]
    return base, orbitals


def curvature(base, orbitals, direction, backend, tolerance, info):
    response = SecondMP2(base, orbitals, direction, backend)
    terms = response.kernel()
    info.update(response.diagnostics, localization=orbitals.boys_info)
    delta = {k: float(x.v if isinstance(x, Jet) else x)-base.e[k] for k, x in terms.items()}
    delta['lmp2'] = float(sum(terms.values()).v) - base.e['lmp2']
    error = np.max(np.abs(list(delta.values())))
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError(f'MP2 response energy differs from parent by {error:.3e} Eh')
    info.update(energy_error=error, ranks=tuple(len(e) for e in response.e_pno))
    grad = {k: float(x.d) if isinstance(x, Jet) else 0. for k, x in terms.items()}
    hess = {k: float(x.h) if isinstance(x, Jet) else 0. for k, x in terms.items()}
    if not np.all(np.isfinite([*grad.values(), *hess.values()])):
        raise RuntimeError('nonfinite MP2 curvature')
    return grad, hess


def from_directions(n, evaluate):
    """Recover mixed entries by polarization of analytic directional derivatives."""
    hessian, gradient, diagnostics = {}, {}, []
    for i in range(n):
        for j in range(i, -1, -1):
            info = dict(indices=(i, j))
            d, h = evaluate(i, j, info)
            diagnostics.append(info)
            for k, value in h.items():
                if k not in hessian:
                    hessian[k] = np.empty((n, n))
                    gradient[k] = np.empty(n)
                a = hessian[k]
                if i == j:
                    a[i, i] = value
                    gradient[k][i] = d[k]
                else:
                    a[i, j] = a[j, i] = .5*(value - a[i, i] - a[j, j])
    return gradient, hessian, diagnostics
