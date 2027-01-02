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


def nuclear(base, orbitals, directions, fields, backend, energy_tolerance):
    """Coordinate Hessian with optional simultaneous electric perturbations."""
    from types import SimpleNamespace
    from ._second_integrals import Interactions, OneElectron
    from .orbital_response import rhf_response

    from pyscf import scf

    mf, c, e = orbitals.mf, orbitals.co, orbitals.e
    if not np.allclose(mf.get_hcore(), scf.hf.get_hcore(mf.mol), atol=1.e-10, rtol=1.e-12):
        raise NotImplementedError('nuclear curvature needs the bare all-electron core Hamiltonian')
    dm = 2*c @ c.T
    weighted = 2*(c*e) @ c.T
    jk = Interactions(mf, base.auxmol)
    ao = OneElectron(mf)
    charges, coords = mf.mol.atom_charges(), mf.mol.atom_coords()

    def evaluate(i, j, info):
        v = directions[i] if i == j else directions[i]+directions[j]
        field = fields[i] if i == j else fields[i]+fields[j]
        (ds, d2s), (dr, d2r), (dh, d2h), (dn, d2n) = ao.along(v)
        # h(R,F) = h(R) + F.r(R). The same laboratory origin is used
        # for the nuclear coupling and for both moving AO derivatives.
        dh += np.einsum('x,xij->ij', field, orbitals.r)
        d2h += 2*np.einsum('x,xij->ij', field, dr)
        dn -= charges @ coords @ field
        d2n -= 2*charges @ v @ field
        g1, g2, linear = jk.potential(v, dm)
        dc, df1, error = rhf_response(mf, ds, dh+g1)
        dm1 = 2*(dc @ c.T + c @ dc.T)
        explicit = d2h + g2 + 2*linear(dm1)
        d2c, df2, details = orbitals.curvature(dc, df1, ds, d2s, explicit)
        info.update(details, cphf_residual=error)
        dl, d2l = orbitals.localize(dc, d2c, dr, d2r, info)
        b, m = jk.correlation.along(v)
        direction = SimpleNamespace(ds=(ds, d2s), dc=(dc, d2c), dl=(dl, d2l),
                                    dr=(dr, d2r), df=(df1, df2), db=(b.d, b.h), dm=(m.d, m.h))
        d, h = curvature(base, orbitals, direction, backend, energy_tolerance, info)
        # Stationary HF. Differentiate both the density and the
        # energy-weighted density multiplying the overlap derivative.
        de = orbitals.occupied_derivative(dc, df1, ds)
        z = (dc*e) @ c.T
        w1 = 2*(z + z.T + c @ de @ c.T)
        d['reference'] = float(dn + np.sum(dm*(dh+.5*g1) - weighted*ds))
        h['reference'] = float(d2n + np.sum(dm1*(dh+g1) + dm*(d2h+.5*g2) - w1*ds - weighted*d2s))
        return d, h

    return from_directions(len(directions), evaluate)
