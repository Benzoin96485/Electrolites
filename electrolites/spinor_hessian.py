"""Nuclear response and analytic second derivatives of Dirac-Coulomb spinors."""
from dataclasses import dataclass

import numpy as np
from pyscf.hessian.rhf import hess_nuc

from . import _spinor_gradient as grad, _spinor_newton as newton, _spinor_raman as deriv
from . import spinor_response as sr, x2c_coulomb as fixed, x2c_spinor as sp
from ._population import host
from ._sf_dhf import adjoint

__all__ = ['response', 'kernel', 'Response', 'Result']


@dataclass(frozen=True)
class Response:
    """Derivatives of raw AO quantities in [atom, coordinate, row, column] order."""
    atoms: tuple
    rkb_density: object
    weighted_density: object
    fock: object
    metric: object
    explicit_fock: object
    dipole: np.ndarray
    residual: float
    nullity: int
    stationarity: float
    idempotency_error: float


@dataclass(frozen=True)
class Result:
    """Hessian components ordered [atom, atom, xyz, xyz] in Eh/bohr²."""
    atoms: tuple
    one: np.ndarray
    interaction: np.ndarray
    metric: np.ndarray
    relaxation: np.ndarray
    nuclear: np.ndarray
    response: Response
    asymmetry: float

    @property
    def total(self):
        h = self.one+self.interaction+self.metric+self.relaxation+self.nuclear
        return .5*(h+h.transpose(1, 0, 3, 2))


def _workspace(state, count, max_memory):
    sys = state._system
    budget = sys.max_memory if max_memory is None else fixed._positive(max_memory, 'max_memory')
    reserve = 16*(3072+144*count)*sys.m**2
    return newton._capacity(state, budget)*1.e-6, reserve


def response(state, atoms=None, *, max_memory=None):
    """Differentiate all occupied spinors, their metric and their Fock matrix.

    The reference and both response branches use the original spinor basis.
    The electric field and origin are fixed during differentiation.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    xp, m = sys.xp, 2*sys.m
    atoms = grad.centers(sys.mol, atoms, False)
    count = len(atoms)
    memory, reserve = _workspace(state, count, max_memory)
    rot, stat, h, _, position = sr._prepare(state, True, None, memory, reserve)
    ao = sys.ao
    d = rot.o@adjoint(rot.o)
    f = sys.h+sys.potential(d)
    s = xp.empty((count, 3, m, m), dtype=xp.complex128)
    core = xp.empty_like(s)
    op = grad._derivatives(sys)
    electric = deriv.electric(sys)
    apt = xp.zeros((count, 3, 3))
    for i, atom in enumerate(atoms):
        for j, (one, metric) in enumerate(op(atom)):
            s[i, j] = metric
            core[i, j] = one
        core[i] += deriv.potential(sys, state.rkb_density[None], atom,
                                   memory, state.workspace_mb*1.e6+reserve)[0]
        apt[i] = (sys.mol.atom_charge(atom)*xp.eye(3)
                  - xp.einsum('xaij,ji->xa', electric(atom), state.rkb_density).real)
    n = 3*count

    def orth(a):
        return ao.T @ a.reshape(n, m, m) @ ao

    def raw(a):
        return (ao@a@ao.T).reshape(s.shape)

    def induced(dm):
        v = xp.empty_like(dm)
        for start in range(0, n, 3):
            v[start:start+3] = sys.potential(dm[start:start+3])
        return v

    # A locally symmetric derivative of the metric inverse square root
    # supplies the particular idempotency solution and two Fock terms.
    a = -.5*orth(s)
    base = a@d+d@a
    source = orth(core)+induced(base)+a@f+f@a
    w, err, null = sr._solve(h, 0j, -sr._source(rot, source))
    dd = base+sr._density(rot, w)
    defect = float(xp.max(abs(dd-d@dd-dd@d+2*d@a@d)))
    if not defect < 1.e-8:
        raise ArithmeticError('inconsistent RKB metric response')
    dp = raw(dd)
    apt -= xp.einsum('bij,nji->nb', position, dd).real.reshape(count, 3, 3)
    df = core.copy()
    for i in range(count):
        j, k = sys.g.jk(dp[i])
        df[i] += j-k
    dw = raw(dd@f@d+d@orth(df)@d+d@f@dd)
    return Response(atoms, dp, dw, df, s, core, host(apt), err, null, stat, defect)


def kernel(state, atoms=None, *, components=False, max_memory=None):
    """Cartesian Dirac-Coulomb energy Hessian with full orbital response."""
    from . import _spinor_second as second

    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    atoms = grad.centers(state.mol, atoms, components)
    budget, reserve = _workspace(state, len(atoms), max_memory)
    r = response(state, atoms, max_memory=budget)
    sys = state._system
    xp = sys.xp
    one, metric = second.one_body(state, r)
    interaction = second.two_body(state, atoms, budget, state.workspace_mb*1.e6+reserve)
    relaxation = xp.einsum('axij,byji->abxy', r.explicit_fock, r.rkb_density)
    relaxation -= xp.einsum('axij,byji->abxy', r.metric, r.weighted_density)
    relax = host(relaxation.real)
    nuclear = hess_nuc(state.mol, list(atoms))
    h = one+metric+interaction+relax+nuclear
    error = float(np.max(abs(h-h.transpose(1, 0, 3, 2))))
    if not error < 1.e-7*max(1., float(np.max(abs(h)))):
        raise ArithmeticError(f'asymmetric Dirac-Coulomb Hessian ({error:.3g})')
    result = Result(atoms, one, interaction, metric, relax, nuclear, r, error)
    return result if components else result.total
