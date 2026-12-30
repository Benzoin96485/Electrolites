"""Damped CC2 electric-electric-magnetic response at fixed real orbitals.

The static leg is the field perturbation +L(O)/2. In particular, the
reported derivative of the physical electric polarizability and the
derivative of the CC linear response function have opposite signs.
See docs/M6_CC2_MCD.md for definitions, validation and limits.
"""
import copy

import numpy as np

from . import cc2_quadratic as qr
from . import cc2_response as lr
from . import _cc_mcd as common
from ._population import host

__all__ = ['mcd']


def _magnetic(q, point):
    """Static directions for K=(r-O) x grad / 2, with the -i factored out."""
    cc, xp = q.cc, q.cc.xp
    source = copy.copy(q)
    solver = qr._Solver(source)
    solver.check_memory([0j], False)
    k = common._orbital(q._mol, point)
    source.ops = [cc.operator(lr._blocks(
        xp, [c.T @ h @ c for c in q._active_coeff], q._index)) for h in xp.asarray(k)]
    source.xi = [lr._source(h, cc.t2) for h in source.ops]
    static = solver.legs(0j, False)[0j, False]
    return static, solver.errors


def _alpha(q, fields):
    """Re-use solved electric right and left responses at the incoming z."""
    t = q.cc.xp.empty((3, 3), dtype=complex)
    for i, (v, src) in enumerate(zip(q.ops, q.xi)):
        for j, x in enumerate(fields):
            t[i, j] = q.cc.eta(v, (x.a, x.t))+qr._inner(x.left, src)
    return -.5*host(t+t.T)


def _tensor(cc, minus, plus, static):
    """The three cyclic permutations of directions (-z,z,0), then time reversal."""
    def part(x, y, z):
        out = cc.xp.empty((3, 3, 3), dtype=complex)
        for j, b in enumerate(y):
            for k, c in enumerate(z):
                pair = qr._pair(cc, b, c)
                for i, a in enumerate(x):
                    out[i, j, k] = qr._contribution(cc, a, pair)
        return out

    g = part(minus, plus, static)
    g += part(plus, static, minus).transpose(2, 0, 1)
    g += part(static, minus, plus).transpose(1, 2, 0)
    return host(common._magnetic_tensor(g))


def _point(solver, static, z, slopes):
    # The static legs are live already, so this check sees the remaining
    # free memory. Distinct operators must stay distinct even when z = 0.
    solver.check_memory([z, -z], slopes)
    legs = solver.legs(z, slopes)
    if z:
        legs.update(solver.legs(-z, slopes))
    plus, minus = legs[z, False], legs[-z, False]
    alpha = _alpha(solver.q, plus)
    chi = _tensor(solver.cc, minus, plus, static) if z else np.zeros((3,)*3, complex)
    slope = None
    if slopes:
        # The magnetic frequency is held at precisely zero, even for z=i gamma.
        slope = _tensor(solver.cc, minus, legs[z, True], static)
        if z:
            slope -= _tensor(solver.cc, legs[-z, True], plus, static)
        else:
            slope *= 2.
    if not z.real:
        alpha, chi = alpha.real, chi.real+0j
        if slopes:
            slope = 1j*slope.imag
    return alpha, chi, slope


def mcd(model, freq, *, origin='charge', allow_unrestricted=False, derivatives=False, **options):
    """Evaluate the temperature-independent orbital response of an isolated molecule.

    Pass a converged canonical RHF reference with CC2 options, or a solved
    cc2_response.CC2 model. A UHF reference requires allow_unrestricted=True
    and describes only the fixed-M_S spin-conserving orbital contribution.
    No SOC, thermal C term, GIAOs or orbital reoptimization are included.

    freq is a scalar or one-dimensional array of omega + 1j*gamma in Eh
    (gamma >= 0). The common magnetic origin is 'charge', 'mass' or a vector
    in bohr. Returned NumPy arrays use atomic units with trailing Cartesian
    axes (electric, electric, static magnetic). dalpha_dB is the derivative
    of physical alpha for H(B)=H(0)+B.L/2. raw_mcd is minus its real
    Levi-Civita contraction and theta_mcd is -omega*raw_mcd. derivatives=True
    adds the complex analytic frequency derivative of dalpha_dB and the real
    frequency slope of theta_mcd at fixed gamma. See docs/M6_CC2_MCD.md.
    """
    freq_list = common._validate(freq, derivatives, allow_unrestricted)
    solved = isinstance(model, lr.CC2)
    if solved and options:
        raise ValueError('set solver and orbital options when constructing CC2')
    point = common._origin(model._mol if solved else model.mol, origin)
    unrestricted = model._unrestricted if solved else host(model.mo_occ).ndim == 2
    if unrestricted and not allow_unrestricted:
        raise ValueError('set allow_unrestricted=True for fixed-M_S orbital response only')
    q = qr._reference(model, options)
    static, errors = _magnetic(q, point)
    if q.cc.xp is not np:
        # The host check subtracts current RSS. The device cap in the
        # quadratic solver applies to new allocations, so debit the static
        # directions retained across optical frequencies. Views count too.
        q = copy.copy(q)
        q.cc = copy.copy(q.cc)
        live = sum(a.nbytes for d in static for a in (*vars(d).values(), *d.left)
                   if hasattr(a, 'nbytes'))
        q.cc.max_memory -= live/1.e6
    solver = qr._Solver(q)
    solver.errors[:] = errors
    out = common._collect('CC2', freq, freq_list, point, q._unrestricted, derivatives,
                          lambda z: _point(solver, static, z, derivatives))
    out.update(solver.metadata(), magnetic_residual=float(errors.max()))
    return out
