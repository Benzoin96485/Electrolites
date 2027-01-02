"""Same-spin CASCI inverse and fixed-weight SA-CASSCF orbital adjoint.

All input density pairs include the selected CAS vector's response.
Each root contributes to one reduced orbital Hessian for all orders.
"""
from dataclasses import dataclass
from math import comb
from types import SimpleNamespace

import numpy as np
from pyscf import fci
from pyscf.fci import direct_spin1, spin_op
from pyscf.mcscf import addons
from pyscf.mcscf.mc1step import CASSCF
from scipy import linalg

from electrolites import _fic_nevpt_orbitals as orb
from electrolites._nevpt2_states import root_vector
from electrolites.fic_nevpt_relax import _check_close, _jk, _sym
from electrolites.mrpt2_ref import FullSpace


def _resolvent(h, g, ci, nelec, gap_tol):
    """Inverse of H-E in the spin block orthogonal to the selected state."""
    n, k = len(h), ci.size
    c = ci.ravel()
    addr, matrix = direct_spin1.pspace(h, g, n, nelec, np=k)
    order = np.argsort(addr)
    matrix = matrix[np.ix_(order, order)]
    e = c @ matrix @ c
    residual = np.linalg.norm(matrix @ c-e*c)
    if abs(c @ c-1.) > 1.e-9 or residual > 1.e-8:
        raise ValueError('expected a converged CASCI eigenstate of the PT integrals, '
                         f'residual {residual:.3g} Eh')
    s2 = np.array([spin_op.contract_ss(a, n, nelec).ravel()
                   for a in np.eye(k).reshape((k,)+ci.shape)])
    spin = c @ s2 @ c
    if np.linalg.norm(s2 @ c-spin*c) > 1.e-8:
        raise ValueError('expected a spin eigenstate')
    w, u = np.linalg.eigh(s2)
    v = u[:, abs(w-spin) < 1.e-7]
    v = v @ linalg.null_space((c @ v)[None])
    w, u = np.linalg.eigh(v.T @ matrix @ v)
    w -= e
    gap = np.min(abs(w), initial=np.inf)
    if gap <= gap_tol:
        raise ValueError(f'near-degenerate same-spin CASCI roots, gap {gap:.3g} Eh')
    basis = v @ u
    return (basis/w) @ basis.T, gap


def weights(mc):
    """Require an ordinary unconstrained SA or mixed-solver PySCF CASSCF."""
    frozen = getattr(mc, 'frozen', None)
    if (not isinstance(mc, CASSCF)
            or (frozen is not None and (not np.isscalar(frozen) or frozen != 0))
            or getattr(mc, 'internal_rotation', False)):
        raise ValueError('use a converged state-averaged CASSCF without constrained orbitals')
    return ensemble_weights(mc)


def ensemble_weights(mc):
    """Validate a converged state-averaged CASCI or CASSCF reference."""
    if (not isinstance(getattr(mc, 'fcisolver', None), (addons.StateAverageFCISolver,
                                                        addons.StateAverageMixFCISolver))
            or not np.all(mc.converged)
            or not isinstance(mc.ci, (list, tuple)) or len(mc.ci) < 2):
        raise ValueError('use a converged state-averaged CASCI or CASSCF')
    w = np.asarray(mc.weights)
    if (w.shape != (len(mc.ci),) or np.iscomplexobj(w) or not np.all(np.isfinite(w))
            or np.min(w) < 0. or abs(w.sum()-1.) > 1.e-10):
        raise ValueError('expected one nonnegative weight per state summing to one')
    return w.copy()


def extra_mb(mc, *, fixed_orbitals=False):
    """Active resolvents for all roots, their orbital sources and scratch."""
    n, a = mc.mo_coeff.shape[1], mc.ncas
    w = ensemble_weights(mc) if fixed_orbitals else weights(mc)
    counts = [root_vector(mc, i)[1] for i in range(len(w))]
    sizes = [comb(a, na)*comb(a, nb) for na, nb in counts]
    if max(sizes) > 2000:
        raise NotImplementedError('state-average response allows up to 2000 determinants per root')
    return 8.e-6 * (sum(k*k+3*k*n*n for k in sizes)+12*max(sizes)**2)


@dataclass
class _Root:
    weight: float
    space: FullSpace
    ci: np.ndarray
    inverse: np.ndarray
    gap: float
    mx: np.ndarray = None


def _roots(r, mc, selected, inverse, gap, s, gap_tol, state_weights):
    """Express every input CI vector in the solved target's active MO frame."""
    string = r._space.data.string
    nc, na = mc.ncore, mc.ncas
    active = slice(nc, nc+na)
    u = mc.mo_coeff.T @ s @ r.mo_coeff
    group = np.repeat(np.arange(4), [r.nfrozen, nc-r.nfrozen, na, len(u)-nc-na])
    if (not np.allclose(u.T @ u, np.eye(len(u)), atol=1.e-9, rtol=0.)
            or np.max(abs(u[group[:, None] != group[None, :]]), initial=0.) > 1.e-9):
        raise ValueError('the state average must use the same orbital subspaces')
    roots = []
    if not 0 <= selected < len(mc.ci):
        raise ValueError('target root missing from the supplied state average')
    for i, w in enumerate(state_weights):
        ci, ne = root_vector(mc, i)
        if (ci.shape != tuple(comb(na, k) for k in ne)
                or np.iscomplexobj(ci) or not np.isfinite(ci).all()
                or abs(np.linalg.norm(ci)-1.) > 1.e-9):
            raise ValueError('finite real full CI vectors are required for each state')
        ci = fci.addons.transform_ci_for_orbital_rotation(ci, na, ne, u[active, active])
        if i == selected:
            target = string._half[()]
            if (ne != tuple(string.sp.nelec) or
                    min(np.linalg.norm(ci-target), np.linalg.norm(ci+target)) > 1.e-8):
                raise ValueError('the selected CI state changed after the energy solve')
            ri, gi = inverse, gap
        else:
            ri, gi = _resolvent(string.h, string.g, ci, ne, gap_tol)
        for previous in roots:
            if previous.space.nelec == ne and abs(np.vdot(previous.ci, ci)) > 1.e-8:
                raise ValueError('the state average requires orthogonal roots in each spin sector')
        roots.append(_Root(w, FullSpace(na, ne), ci, ri, gi))
    return roots


def _transition(root, bra, core, active):
    """Active transition density and the associated core-active pair terms."""
    d1, d2 = fci.direct_spin1.trans_rdm12(
        bra.reshape(root.ci.shape), root.ci, root.space.norb, root.space.nelec)
    dm = np.zeros_like(core)
    dm[active, active] = _sym(d1)
    pair = 2.*orb._mean_field(np, dm, core)
    pair[(active,)*4] += d2
    return dm, pair


def _split(fock, gradient, frozen, gap_tol):
    """Selection by the averaged Fock, in the selected-state canonical frame."""
    f = frozen
    if np.max(abs(fock[:f, f:])) > 1.e-8:
        raise ValueError('the frozen boundary requires a state-averaged canonical core')
    ef, uf = np.linalg.eigh(fock[:f, :f])
    ec, uc = np.linalg.eigh(fock[f:, f:])
    gap = ef[None, :]-ec[:, None]
    if np.min(abs(gap)) <= gap_tol:
        raise ValueError('near-degenerate orbitals across the state-averaged frozen boundary')
    w = np.zeros_like(gradient)
    g = gradient[:, f:len(fock), :f]
    w[:, f:len(fock), :f] = uc @ ((uc.T @ g @ uf)/gap) @ uf.T
    return _sym(w)


def solve(r, mc, selected, inverse, gap, gap_tol, density, gamma, fitted_eri,
          *, shared=None, fixed_orbitals=False):
    """Apply ensemble Fock selection and optionally the shared orbital adjoint."""
    view = SimpleNamespace(mol=mc.mol, ncore=mc.ncore, ncas=mc.ncas,
                           nelecas=r._space.data.string.sp.nelec, get_hcore=mc.get_hcore,
                           energy_nuc=mc.energy_nuc)
    h, g, s = orb._integrals(r, view, fitted_eri)
    state_weights = ensemble_weights(mc) if fixed_orbitals else weights(mc)
    roots = _roots(r, mc, selected, inverse, gap, s, gap_tol, state_weights)
    n, nc, na = len(h), mc.ncore, mc.ncas
    active = slice(nc, nc+na)
    core = np.zeros_like(h)
    core[:nc, :nc] = 2.*np.eye(nc)
    mean = core.copy()
    pair = orb._mean_field(np, core, core)
    for root in roots:
        dd, dp = _transition(root, root.ci, core, active)
        mean += root.weight*dd
        pair += root.weight*dp
    pair = orb._sym8(pair)
    torque = orb._orbital_gradient(h, g, mean, pair)[0]
    stationary = float(np.max(abs(torque)))
    if not fixed_orbitals and stationary > 1.e-8:
        raise ValueError(f'state-averaged orbitals are not stationary ({stationary:.3g} Eh)')
    info = dict(weights=np.array([r.weight for r in roots]),
                nelecas=tuple(r.space.nelec for r in roots),
                gaps=np.array([r.gap for r in roots]), stationarity=stationary)

    # The target CAS energy is generally not stationary on shared orbitals.
    # Preserve its source even when the energy increments are differentiated
    # individually. All orders share the same ensemble Hessian.
    delta, change = np.zeros_like(density), np.zeros_like(gamma)
    gradient = orb._orbital_gradient(h, g, density, gamma)

    def transitions(root, source):
        for i, bra in enumerate(-2.*root.weight * source @ root.inverse):
            dd, dp = _transition(root, bra, core, active)
            delta[i] += dd
            change[i] += dp

    # A frozen boundary follows the canonical core only in an orbital
    # response. In both modes, a shared-diagonal target follows rotations
    # within the correlated inactive and virtual blocks of the ensemble.
    split = not fixed_orbitals and 0 < r.nfrozen < nc
    if split or shared is not None:
        fock = h+_jk(np, g, mean)
        w = np.zeros_like(gradient)
        if split:
            w += _split(fock[:nc, :nc], gradient, r.nfrozen, gap_tol)
        if shared is not None:
            w += shared.response(fock, gradient, r.nfrozen, nc, nc+na, gap_tol)
            info['axis_gap'] = shared.gap
        delta += w
        change += 2.*orb._mean_field(np, w, mean)
        gw = _jk(np, g, w)[:, active, active]
        for root in roots:
            rhs = np.array([root.space.apply_1e(a, root.ci).ravel() for a in gw])
            transitions(root, rhs)
        gradient += orb._orbital_gradient(h, g, delta, orb._sym8(change))
    if fixed_orbitals:
        return delta, None, orb._sym8(change), None, info
    group = np.repeat(np.arange(3), [nc, na, n-nc-na])
    _check_close(gradient[:, group[:, None] == group[None, :]], 0., 'orbital gauge', 2.e-7)
    p, q = np.where(np.tril(group[:, None] != group[None, :], k=-1))
    hess = np.zeros((len(p), len(p)))
    for root in roots:
        root.mx = np.empty((root.ci.size, len(p)))
    for j, (x, y) in enumerate(zip(p, q)):
        dh, dg = orb._rotate(h, g, x, y)
        hess[:, j] = orb._orbital_gradient(dh, dg, mean, pair)[0, p, q]
        da = (dh+_jk(np, dg, core))[active, active]
        for root in roots:
            root.mx[:, j] = root.space.apply_2e(da, dg[(active,)*4], root.ci).ravel()
    for root in roots:
        hess -= 2.*root.weight*root.mx.T @ root.inverse @ root.mx
    adj, gap = orb._adjoint(hess, gradient[:, p, q], gap_tol, 'SA-CASSCF')
    k = np.zeros_like(density)
    k[:, p, q], k[:, q, p] = adj, -adj
    for root in roots:
        transitions(root, adj @ root.mx.T)
    delta += k @ mean-mean @ k
    change += 4.*np.einsum('ait,tqrs->aiqrs', k, pair)
    change = orb._sym8(change)
    weighted = orb._weighted(h, g, density+delta, gamma+change)
    return delta, gap, change, weighted, info
