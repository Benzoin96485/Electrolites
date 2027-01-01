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
    """Raw AO derivatives with leading [atom, coordinate] or [direction] axes."""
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
    directions: np.ndarray | None = None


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


def response(state, atoms=None, *, directions=None, max_memory=None):
    """Differentiate all occupied spinors, their metric and their Fock matrix.

    The reference and both response branches use the original spinor basis.
    The electric field and origin are fixed during differentiation.
    For a direction or stack of directions over all nuclei, project the
    equations onto their span before solving. Output follows input order,
    without renormalization. Use either atoms or directions.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    return _response(state, atoms, directions, max_memory)


def _response(state, atoms, directions, max_memory, prepared=None):
    """Optionally share the dense orbital Hessian with a field derivative."""
    sys = state._system
    xp, m = sys.xp, 2*sys.m
    if directions is not None and atoms is not None:
        raise ValueError('choose displaced atoms or directions')
    atoms = grad.centers(sys.mol, atoms, False)
    axes = expansion = None
    count = len(atoms)
    if directions is None:
        n = 3*count
    else:
        from ._efg_hfc_grad import _directions
        axes, expansion = _directions(directions, count)
        directions = host(directions).reshape(-1, count, 3).astype(float)
        if not len(axes):
            axes = np.zeros((1, count, 3))
            expansion = np.zeros((len(directions), 1))
        n = len(axes)
        count = (n+len(directions)+2)//3
    memory, reserve = _workspace(state, count, max_memory)
    if prepared is None:
        prepared = sr._prepare(state, True, None, memory, reserve)
    rot, stat, h, _, position = prepared
    ao = sys.ao
    d = rot.o@adjoint(rot.o)
    f = sys.h+sys.potential(d)
    s = xp.zeros((n, m, m), dtype=xp.complex128)
    core = xp.zeros_like(s)
    op = grad._derivatives(sys)
    electric = deriv.electric(sys)
    apt = xp.zeros((n, 3))
    for i, atom in enumerate(atoms):
        if axes is not None and not axes[:, i].any():
            continue
        one, metric = zip(*op(atom))
        v = xp.stack(one)
        v += deriv.potential(sys, state.rkb_density[None], atom,
                             memory, state.workspace_mb*1.e6+reserve)[0]
        mu = (sys.mol.atom_charge(atom)*xp.eye(3)
              - xp.einsum('xaij,ji->xa', electric(atom), state.rkb_density).real)
        if axes is None:
            idx = slice(3*i, 3*i+3)
            s[idx], core[idx], apt[idx] = xp.stack(metric), v, mu
        else:
            coeff = xp.asarray(axes[:, i])
            s += (coeff @ xp.stack(metric).reshape(3, -1)).reshape(s.shape)
            core += (coeff @ v.reshape(3, -1)).reshape(core.shape)
            apt += coeff @ mu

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
    apt -= xp.einsum('bij,nji->nb', position, dd).real
    df = core.copy()
    for i in range(0, n, 3):
        j, k = sys.g.jk(dp[i:i+3])
        df[i:i+3] += j-k
    dw = raw(dd@f@d+d@orth(df)@d+d@f@dd)

    def unpack(value):
        if expansion is None:
            return value.reshape(len(atoms), 3, *value.shape[1:])
        x = xp.asarray(expansion) @ value.reshape(n, -1)
        return x.reshape(len(expansion), *value.shape[1:])

    return Response(atoms, *(unpack(v) for v in (dp, dw, df, s, core)),
                    host(unpack(apt)), err, null, stat, defect, directions)


def kernel(state, atoms=None, *, components=False, max_memory=None):
    """Cartesian Dirac-Coulomb energy Hessian with full orbital response."""
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    atoms = grad.centers(state.mol, atoms, components)
    budget, reserve = _workspace(state, len(atoms), max_memory)
    r = response(state, atoms, max_memory=budget)
    result = _hessian(state, r, budget, reserve)
    return result if components else result.total


def _hessian(state, r, budget, reserve):
    """Use a full nuclear response after releasing the orbital Hessian."""
    from . import _spinor_second as second

    atoms = r.atoms
    sys = state._system
    xp = sys.xp
    one, metric = second.one_body(state, r)
    interaction = second.two_body(state, atoms, budget, state.workspace_mb*1.e6+reserve)
    relaxation = xp.einsum('axij,byji->abxy', r.explicit_fock, r.rkb_density)
    relaxation -= xp.einsum('axij,byji->abxy', r.metric, r.weighted_density)
    relax = host(relaxation.real)
    nuclear = hess_nuc(state.mol, list(atoms))
    if np.any(sys.qfield):
        diag = np.arange(len(atoms))
        nuclear[diag, diag] -= state.mol.atom_charges()[list(atoms), None, None]*sys.field_gradient
    h = one+metric+interaction+relax+nuclear
    error = float(np.max(abs(h-h.transpose(1, 0, 3, 2))))
    if not error < 1.e-7*max(1., float(np.max(abs(h)))):
        raise ArithmeticError(f'asymmetric Dirac-Coulomb Hessian ({error:.3g})')
    return Result(atoms, one, interaction, metric, relax, nuclear, r, error)
