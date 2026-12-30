"""Excited-to-excited double residues for restricted, adiabatic TD response.

In an orthonormal MO basis P is a *one-spin* occupied projector. The cross
coefficient H at w_j-w_i follows from P^2=P and i dP/dt = [F(P),P]. Both
first-order modes are in the same spin channel, so H is always a charge
response. See docs/M3_TD_ESA.md for conventions, poles and validation.
"""
from numbers import Integral, Real
import warnings

import numpy as np

from . import _td_grid, _td_resolvent, _td_response
from ._population import array_module, host
from .soc_td import _diagonalize, _read


def _controls(pole_tol, block_size):
    if (not isinstance(pole_tol, Real) or isinstance(pole_tol, bool)
            or not np.isfinite(pole_tol) or pole_tol < 1e-8):
        raise ValueError('pole_tol must be finite and at least 1e-8 hartree')
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')


def validate(td, no, nmo, pole_tol, block_size):
    _controls(pole_tol, block_size)
    xp = array_module(td._scf.mo_coeff)
    if xp is np:
        from pyscf.tdscf import rhf
    else:
        from gpu4pyscf.tdscf import rhf
    if not isinstance(td, rhf.TDHF):
        raise NotImplementedError('requires full X,Y TDHF/TDDFT roots')
    if td.xy is not None and any(np.isscalar(y) for _, y in td.xy):
        raise ValueError('each full X,Y root requires both amplitude arrays')
    e, _, p, _ = _read(td, no, nmo-no, xp)
    if p.dtype.kind == 'c':
        raise NotImplementedError('real X,Y amplitudes are required')
    return e


def _potential(mf, dm, singlet, xp):
    """Nonsymmetric G(dm) in MO coordinates. gen_response takes twice dm."""
    c = mf.mo_coeff
    response = mf.gen_response(singlet=singlet, hermi=0)
    out = xp.empty_like(dm)
    for start in range(0, len(dm), 32):
        sl = slice(start, start+32)
        out[sl] = c.T @ response(2*c @ dm[sl] @ c.T) @ c
    return out


def _orbital_products(o, v, xy, kind, xp):
    """One-spin transition densities, gradients and kinetic energy densities."""
    vo = v[0] @ xy
    rho = [xp.einsum('ngi,gi->ng', vo, o[0])]
    tau = 0.
    for a, b in zip(o[1:], v[1:]):
        dv = b @ xy
        rho.append(xp.einsum('ngi,gi->ng', dv, o[0])+xp.einsum('ngi,gi->ng', vo, a))
        if kind == 'MGGA':
            tau += .5*xp.einsum('ngi,gi->ng', dv, a)
    if kind == 'MGGA':
        rho.append(tau)
    return xp.stack(rho, axis=1)


def _project(o, v, u):
    """Adjoint of _orbital_products, returning only the required VO block."""
    vo = u[:, 0, :, None]*o[0]
    for n in range(1, len(o)):
        vo += u[:, n, :, None]*o[n]
    out = v[0].T @ vo
    for n in range(1, len(o)):
        t = u[:, n, :, None]*o[0]
        if u.shape[1] == 5:
            t += .5*u[:, 4, :, None]*o[n]
        out += v[n].T @ t
    return out


def _kxc(mf, kind, r, i, j, no, singlet, size, xp):
    """Mixed alpha potential, one XC evaluation per block for all lines."""
    c = mf.mo_coeff
    d0 = c[:, :no] @ c[:, :no].T
    xy = r[:, no:, :no]+r[:, :no, no:].swapaxes(1, 2)
    sign = 1 if singlet else -1
    out = xp.zeros((len(i), *xy.shape[1:]))
    for coords, w, _, _ in _td_grid._blocks(mf, xp, size, False):
        ao = _td_grid._ao(mf, coords, int(kind != 'LDA'), xp)
        rho = _td_grid._density(ao, d0, kind, xp)
        spin = xp.stack((rho, rho))
        if kind == 'LDA':
            spin = spin[:, 0]
        k = mf._numint.eval_xc_eff(mf.xc, spin, deriv=3, xctype=kind, spin=1)[3]
        k = k[0, :, 0] + sign*k[0, :, 1]
        k = k[:, :, 0] + sign*k[:, :, 1]
        o, v = ao @ c[:, :no], ao @ c[:, no:]
        p = _orbital_products(o, v, xy, kind, xp)
        for start in range(0, len(i), 32):
            sl = slice(start, start+32)
            tmp = xp.einsum('ijkg,nkg->nijg', k, p[j[sl]])
            u = xp.einsum('nijg,njg->nig', tmp, p[i[sl]])
            out[sl] += _project(o, v, w*u)
    if not bool(xp.isfinite(out).all()):
        raise RuntimeError('nonfinite third-order XC contribution to quadratic response')
    return out


def _spectrum(mf, no, gap, delta, i, j, pole_tol, xp):
    """The full singlet resolvent includes poles beyond the supplied TD roots."""
    c = mf.mo_coeff
    a, b = _td_resolvent.matrices(mf, True, c[:, :no], c[:, no:], gap, None)
    return _resolvent(a, b, delta, i, j, pole_tol, xp, 'singlet')


def _resolvent(a, b, delta, i, j, pole_tol, xp, channel):
    """Check all positive poles of the complete driven response space."""
    w, u, v = _diagonalize(a, b, False, len(a), xp, 1e-8)
    # w is positive and ordered. Locate nearest poles without a pair-by-pole array.
    pos = xp.searchsorted(w, delta)
    lo = w[xp.maximum(pos-1, 0)]
    hi = w[xp.minimum(pos, len(w)-1)]
    nearest = host(xp.where(abs(lo-delta) <= abs(hi-delta), lo, hi))
    distance = abs(nearest-host(delta))
    n = np.argmin(distance)
    if distance[n] <= pole_tol:
        raise ValueError(f'quadratic response pole near {i[n]+1}->{j[n]+1}. '
                         f'{channel.capitalize()} {nearest[n]:.10g} Eh, distance {distance[n]:.3g} Eh '
                         f'within pole_tol {pole_tol:.3g} Eh')
    if distance[n] < 1e-3:
        warnings.warn(f'quadratic response gap {i[n]+1}->{j[n]+1} lies only '
                      f'{distance[n]:.3g} Eh from a {channel} pole. Intensities may diverge. '
                      'Inspect pole_distance or increase pole_tol.', RuntimeWarning, stacklevel=4)
    return (a, b, w, u, v), dict(nearest_pole=nearest, pole_distance=distance, pole_tol=pole_tol)


def _solve(spectrum, sx, sy, delta, xp):
    """Solve [A-delta, B; B, A+delta] [x;y] = [sx;sy] for each line."""
    a, b, w, u, v = spectrum
    d = delta[:, None]
    pos = (sx @ u + sy @ v)/(w-d)
    neg = (sx @ v + sy @ u)/(w+d)
    x, y = pos @ u.T + neg @ v.T, pos @ v.T + neg @ u.T
    rx = x @ a + y @ b - d*x - sx
    ry = x @ b + y @ a + d*y - sy
    error = host(xp.maximum(abs(rx).max(axis=1), abs(ry).max(axis=1)))
    if not np.all(error < 1e-8):
        raise RuntimeError(f'quadratic response residual {error.max():.3g} exceeds tolerance')
    return x, y, error


def density(td, no, e, i, j, method, root_tol, pole_tol, block_size):
    """Spin-summed AO transition matrices with observables Tr(O D_ij)."""
    mf = td._scf
    c = mf.mo_coeff
    xp = array_module(c)
    kind = _td_response._functional(mf)[0] if method == 'quadratic' else None
    energies = xp.asarray(mf.mo_energy)
    gap = energies[no:, None]-energies[:no]
    if not bool(xp.all(gap > 0)):
        raise ValueError('a positive reference orbital gap is required')
    # Positive-frequency residues in PySCF's one-spin normalization.
    r = xp.zeros((len(e), len(energies), len(energies)))
    r[:, no:, :no] = xp.stack([x.T for x, _ in td.xy])
    r[:, :no, no:] = xp.stack([y for _, y in td.xy])
    g = _potential(mf, r, td.singlet, xp)
    omega = xp.asarray(e)[:, None, None]
    rx = (gap-omega)*r[:, no:, :no] + g[:, no:, :no]
    ry = (gap.T+omega)*r[:, :no, no:] + g[:, :no, no:]
    err = host(xp.maximum(abs(rx).max(axis=(1, 2)), abs(ry).max(axis=(1, 2))))*np.sqrt(2.)
    if not np.all(err <= root_tol):
        raise ValueError(f'full TD eigenvector residual {err.max():.3g} exceeds root_tol')
    info = dict(root_residual=err)
    # Mixed idempotency condition at (-w_i,+w_j).
    ia, ja = xp.asarray(i), xp.asarray(j)
    left, right = r[ia].swapaxes(1, 2), r[ja]
    h = left @ right + right @ left
    h[:, :no, :no] *= -1
    if method == 'quadratic':
        delta = xp.asarray(e[j]-e[i])
        spectrum, poles = _spectrum(mf, no, gap, delta, i, j, pole_tol, xp)
        info.update(poles)
        # Q = [G(H_diag)+K(R_i^T,R_j),P] + [G(R_i)^T,R_j] + [G(R_j),R_i^T].
        f = _potential(mf, h, True, xp)
        if kind:
            k = _kxc(mf, kind, r, ia, ja, no, td.singlet, block_size, xp)
            f[:, no:, :no] += k
            f[:, :no, no:] += k.swapaxes(1, 2)
        ga, gb = g[ia].swapaxes(1, 2), g[ja]
        q = ga @ right - right @ ga + gb @ left - left @ gb
        sx = -(f[:, no:, :no]+q[:, no:, :no])
        sy = (q[:, :no, no:]-f[:, :no, no:]).swapaxes(1, 2)
        x, y, residual = _solve(spectrum, sx.reshape(len(i), -1), sy.reshape(len(i), -1),
                                delta, xp)
        h[:, no:, :no] = x.reshape(sx.shape)
        h[:, :no, no:] = y.reshape(sy.shape).swapaxes(1, 2)
        info['response_residual'] = residual
    return 2*c @ h @ c.T, info
