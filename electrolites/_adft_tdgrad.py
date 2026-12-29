"""Relaxed total-energy gradients of isolated, real TDA and TD-ADFT roots.

Use a dense orbital Hessian including the entire SCF orbital space. Frozen
occupied and virtual TD windows require additional same-occupation rotations.
See docs/M6_ADFT_EXCITATION.md for the stationary Lagrangian.
"""
from numbers import Integral

import numpy as np
from pyscf import lib

from ._adft_response import _channels, _matrices, _spectrum
from .rpa import _by_atom


def _transpose(d):
    return d.swapaxes(-2, -1)


def _differences(td, state, occ, mask, gap_tol, residual_tol):
    """Validate the actual TD amplitudes, order and isolation of the root."""
    if td.e is None or td.xy is None or state > len(td.xy):
        raise ValueError('ADFT: solve for the requested excited state first')
    index = state-1
    if td.converged is None or not td.converged[index]:
        raise ValueError('ADFT: unconverged excited state')
    a, b = _matrices(td)
    e = _spectrum(td, a, b)[0]
    gap = np.min(abs(np.delete(e, index)-e[index]), initial=np.inf)
    if min(e[0], gap) <= gap_tol:
        raise ValueError('ADFT: near-zero or degenerate excitation')
    w = td.e[index]
    if not abs(w-e[index]) <= residual_tol:
        raise ValueError('ADFT: requested root does not match the ordered dense spectrum')
    xs, ys = td.xy[index]
    if td._scf._fac == 2:
        xs, ys = (xs,), (ys,)
    if len(xs) != len(occ) or len(ys) != len(occ):
        raise ValueError('ADFT: incompatible number of spin channels')
    d = np.zeros((*occ.shape, occ.shape[1]))
    t = np.zeros_like(d)
    xv, yv = [], []
    for i, (o, m, x, y) in enumerate(zip(occ, mask, xs, ys)):
        co, cv = o & m, ~o & m
        if np.ndim(y) == 0 and y == 0:
            y = np.zeros_like(x)
        if (np.shape(x) != (co.sum(), cv.sum()) or np.shape(y) != np.shape(x)
                or not np.isrealobj(x) or not np.isrealobj(y)):
            raise ValueError('ADFT: expected real amplitudes in the selected TD window')
        d[i][np.ix_(co, co)] = -(x @ x.T + y @ y.T)
        d[i][np.ix_(cv, cv)] = x.T @ x + y.T @ y
        t[i][np.ix_(co, cv)] = .5 * (x+y)
        xv.append(x.ravel())
        yv.append(y.ravel())
    x, y = np.concatenate(xv), np.concatenate(yv)
    rx = a @ x + b @ y - w*x
    ry = y if td._adft_tda else a @ y + b @ x + w*y
    residual = np.linalg.norm(np.concatenate((rx, ry)))
    if (not residual <= residual_tol
            or not abs(td._scf._fac * (x@x-y@y)-1) <= residual_tol):
        raise ValueError('ADFT: nonstationary or unnormalized TD amplitudes')
    return d, t+_transpose(t), float(gap), float(residual)


def _relax(td, d, t, e, c, occ, mask, third, gap_tol, residual_tol):
    """Solve the all-orbital Z equation for the relaxed difference density."""
    mf = td._scf
    triplet = mf._fac == 2 and not td.singlet
    response = mf.gen_response()

    def k(p, spin=False):
        ao = c @ p @ _transpose(c)
        if mf._fac == 2:
            apply = mf.gen_response(singlet=False) if spin else response
            v = apply(2*ao[0])[None]
        else:
            v = response(ao)
        return _transpose(c) @ v @ c

    # Half the orbital derivative of the excitation Lagrangian in MO space.
    kt = k(t, triplet)
    fixed = 2*kt @ t + (_transpose(c) @ third @ c) * occ[:, None, :]

    def orbital_gradient(p):
        return fixed + e[:, :, None] * p + k(p) * occ[:, None, :]

    g = orbital_gradient(d)
    skew = g-_transpose(g)
    delta = e[:, :, None]-e[:, None, :]
    cross = (mask[:, :, None] != mask[:, None, :]) & (occ[:, :, None] == occ[:, None, :])
    if np.any(abs(delta[cross]) <= gap_tol):
        raise ValueError('ADFT: degenerate orbitals across the frozen boundary')
    z = np.zeros_like(d)
    z[cross] = -skew[cross]/delta[cross]
    if np.any(cross):
        skew += k(z)
    rhs = -np.concatenate([s[np.ix_(o, ~o)].ravel() for s, o in zip(_transpose(skew), occ)])

    # The SCF orbital response is always the full density channel, also
    # for a restricted triplet excitation or a truncated TD active space.
    full = mf.TDDFT()
    full.max_memory = td.max_memory
    a, b = _matrices(full)
    hessian = a+b
    lowest = np.linalg.eigvalsh(hessian)[0]
    if lowest <= gap_tol:
        raise ValueError('ADFT: singular or unstable orbital response')
    dv = np.linalg.solve(hessian, rhs)
    start = 0
    for block, o in zip(z, occ):
        shape = (o.sum(), (~o).sum())
        end = start + int(np.prod(shape))
        block[np.ix_(o, ~o)] = dv[start:end].reshape(shape)
        block[np.ix_(~o, o)] = dv[start:end].reshape(shape).T
        start = end
    g = orbital_gradient(d+z)
    residual = abs(g-_transpose(g)).max()
    if not residual <= residual_tol:
        raise RuntimeError(f'ADFT: orbital response residual {residual:.3g} exceeds tolerance')
    return d+z, .5*(g+_transpose(g)), float(lowest), float(residual)


class ExcitedGradient(lib.StreamObject):
    """Analytical total gradient in Eh/bohr. State indices start at one."""

    _keys = {'base', 'de', 'state', 'gap_tol', 'residual_tol', 'excitation_gradient',
             'root_gap', 'min_curvature', 'td_residual', 'orbital_residual', 'scf_residual'}

    def __init__(self, td):
        self.base = td
        self.verbose, self.stdout = td.verbose, td.stdout
        self.gap_tol, self.residual_tol = 1e-6, 1e-7
        self.state = 1
        self.de = self.excitation_gradient = self.root_gap = self.min_curvature = None
        self.td_residual = self.orbital_residual = self.scf_residual = None

    def kernel(self, state=None, atmlst=None):
        """Return the relaxed gradient for state (0 for the ground state)."""
        td, mf = self.base, self.base._scf
        mol, f = mf.mol, mf._fac
        if state is None:
            state = self.state
        if not isinstance(state, Integral) or isinstance(state, bool) or state < 0:
            raise ValueError('ADFT: state must be a nonnegative integer')
        if not (0 < self.gap_tol < np.inf and 0 < self.residual_tol < np.inf):
            raise ValueError('ADFT: invalid response tolerances')
        self.state = state
        self.de = self.excitation_gradient = self.root_gap = self.min_curvature = None
        self.td_residual = self.orbital_residual = self.scf_residual = None
        grad = mf.Gradients()
        ground = grad.kernel()
        atoms = slice(None) if atmlst is None else list(atmlst)
        if state == 0:
            self.de = ground[atoms]
            self.excitation_gradient = np.zeros_like(self.de)
            return self.de

        c, e, occ, mask = _channels(td)
        fock = _transpose(c) @ mf.get_fock() @ c
        error = fock - np.array([np.diag(x) for x in e])
        self.scf_residual = float(abs(error).max())
        if not self.scf_residual <= self.residual_tol:
            raise ValueError('ADFT: canonical SCF residual exceeds tolerance')
        d, t, self.root_gap, self.td_residual = _differences(
            td, state, occ, mask, self.gap_tol, self.residual_tol)
        densities = mf._spins(mf.make_rdm1())
        transition = c @ t @ _transpose(c)
        gx, third = mf.fit.x_kernel_gradient(densities, mf._solve(densities), transition)
        p, w, self.min_curvature, self.orbital_residual = _relax(
            td, d, t, e, c, occ, mask, third, self.gap_tol, self.residual_tol)
        relaxed = c @ p @ _transpose(c)
        total = f * relaxed.sum(axis=0)
        weighted = f * (c @ w @ _transpose(c)).sum(axis=0)
        h1 = grad.hcore_generator(mol)
        g = np.array([np.einsum('xij,ij->x', h1(i), total) for i in range(mol.natm)])
        g -= 2 * _by_atom(mol, np.einsum('xij,ij->xi', grad.get_ovlp(mol), weighted))
        g += mf._adft_skeleton(densities, relaxed)
        g += f * gx
        if f != 2 or td.singlet:
            g += 2 * mf.fit.j_gradient(f * transition.sum(axis=0))
        self.excitation_gradient = g[atoms]
        self.de = ground[atoms] + self.excitation_gradient
        return self.de
