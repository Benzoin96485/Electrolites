"""Orbital response of a real spin-conserving UHF or UKS excitation."""
import numpy as np

from . import _td_grid, _td_response
from ._population import array_module, real_array


def _coupled(response, occupied, virtual, gaps, rhs, xp, tol, max_cycle):
    """Solve one coupled system, including occupied and virtual spectators."""
    gap = xp.concatenate([g.ravel() for g in gaps])
    source = xp.concatenate([a.ravel() for a in rhs])
    if not gap.size or not bool(xp.all(gap > 0)):
        raise ValueError('a positive reference orbital gap is required')

    def density(z):
        parts = xp.split(z.ravel(), [gaps[0].size])
        d = xp.stack([v @ a.reshape(g.shape) @ o.T
                      for a, g, o, v in zip(parts, gaps, occupied, virtual)])
        return d + d.swapaxes(1, 2)

    def potential(dm):
        f = response(dm)
        return xp.concatenate([(v.T @ a @ o).ravel()
                               for a, o, v in zip(f, occupied, virtual)])

    def aop(z):
        return (potential(density(z))/gap).reshape(z.shape)

    b = (-source/gap).reshape(1, -1)
    z = _td_response._adjoint(aop, b, tol, max_cycle, xp).ravel()
    d = density(z)
    residual = float(abs(source + gap*z + potential(d)).max())
    if not np.isfinite(residual) or residual > max(1e-8, 20*tol):
        raise RuntimeError(f'unconverged orbital response (residual {residual:.3g})')
    return d*.5, residual


def _frozen(c, energy, active, source, xp):
    """Response between active and frozen orbitals of the same occupation."""
    frozen = c[:, ~active]
    denom = energy[active] - energy[~active, None]
    if bool(xp.any(abs(denom) < 1e-9)):
        raise NotImplementedError('degenerate active and frozen orbitals')
    return frozen @ ((frozen.T @ source)/denom) @ c[:, active].T


def correction(td, state, c, occ, keep, amplitudes, tda, densities, *,
               block_size=4096, tol=1e-10, max_cycle=80, root_tol=1e-6):
    """Return the spin AO correction and both unpreconditioned residuals.

    Input amplitudes and densities have already passed the shape, reality
    and metric checks in excited_population.densities.
    """
    mf = td._scf
    _td_response._check_environment(td)
    if (mf.mol.has_ecp() or getattr(mf.mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'with_solvent', None) is not None
            or tuple(occ.sum(axis=1)) != mf.mol.nelec):
        raise NotImplementedError('requires molecular all-electron UHF or UKS in vacuum')
    energy = _td_response._energy(td, state)
    kind, exchange = _td_response._functional(mf)
    xp = array_module(c)
    eps = real_array(xp, mf.mo_energy, 'orbital energies')
    if eps.shape != occ.shape:
        raise ValueError('expected one energy per orbital and spin')

    # The transition returned to the caller has X in the ov block. Its
    # transpose minus itself is the antisymmetric X-Y channel in vo order.
    t = densities['transition']
    plus_dm = t + t.swapaxes(1, 2)
    response = mf.gen_response(hermi=1)
    fp = response(plus_dm)
    fm = xp.zeros_like(t)
    for coeff, omega in exchange:
        k = mf.get_k(mf.mol, t, hermi=0, omega=omega or None)
        fm += coeff*(k - k.swapaxes(1, 2))

    occupied, virtual, gaps, rhs, errors = [], [], [], [], []
    frozen = xp.zeros_like(t)
    for s, (x, y) in enumerate(amplitudes):
        io, iv = occ[s] > 0, occ[s] == 0
        o, v = c[s][:, io], c[s][:, iv]
        eo, ev = eps[s, io], eps[s, iv]
        ko, kv = keep[s, io], keep[s, iv]
        oa, va = o[:, ko], v[:, kv]
        gap = ev[kv, None]-eo[ko]
        p, m = (x+y).T, (x-y).T
        rp = gap*p + va.T @ fp[s] @ oa - energy*m
        rm = gap*m + va.T @ fm[s] @ oa - energy*p
        # TDA solves only the sum of the two channel equations.
        errors.extend([.5*(rp+rm)] if tda else [rp, rm])

        # Derivatives with respect to active occupied and virtual columns.
        do = fp[s].T @ va @ p + fm[s].T @ va @ m
        dv = fp[s] @ oa @ p.T + fm[s] @ oa @ m.T
        b = xp.zeros((v.shape[1], o.shape[1]))
        b[:, ko] += v.T @ do
        b[kv] -= dv.T @ o
        if not ko.all():
            frozen[s] += _frozen(o, eo, ko, do, xp)
        if not kv.all():
            frozen[s] += _frozen(v, ev, kv, dv, xp)
        occupied.append(o)
        virtual.append(v)
        gaps.append(ev[:, None]-eo)
        rhs.append(b)

    err = float(abs(xp.concatenate([r.ravel() for r in errors])).max())
    if not np.isfinite(err) or err > root_tol:
        raise RuntimeError(f'TD eigenvector residual {err:.3g} exceeds {root_tol:.3g}')
    frozen = .5*(frozen + frozen.swapaxes(1, 2))
    f0 = response(densities['difference'] + frozen)
    if kind:
        f0 += _td_grid.unrestricted_kxc(
            mf, kind, densities['ground'], .5*plus_dm, xp, block_size)
    for b, v, o, f in zip(rhs, virtual, occupied, f0):
        b += 2*v.T @ f @ o
    z, residual = _coupled(response, occupied, virtual, gaps, rhs, xp, tol, max_cycle)
    return z + frozen, residual, err
