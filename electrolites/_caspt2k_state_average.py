"""Orbital adjoint for one CASPT2-K state on a fixed-weight SA-CASSCF.

The selected-state derivative is already relaxed in the CAS eigenvector.
Each root contributes to the reduced orbital Hessian and the pullback
of the common orbital stationarity conditions.
"""
from dataclasses import dataclass
from math import comb
from types import SimpleNamespace

import numpy as np
from pyscf import fci
from pyscf.mcscf import addons
from pyscf.mcscf.mc1step import CASSCF

from electrolites import _fic_nevpt_orbitals as orb
from electrolites._nevpt2_states import root_vector
from electrolites.caspt2k_casci import _resolvent
from electrolites.fic_nevpt_relax import _check_close, _jk, _sym
from electrolites.mrpt2_ref import FullSpace


def weights(mc):
    """Require an ordinary unconstrained SA or mixed-solver PySCF CASSCF."""
    frozen = getattr(mc, 'frozen', None)
    if (not isinstance(mc, CASSCF) or not np.all(mc.converged)
            or not isinstance(mc.fcisolver, (addons.StateAverageFCISolver,
                                             addons.StateAverageMixFCISolver))
            or not isinstance(mc.ci, (list, tuple)) or len(mc.ci) < 2
            or (frozen is not None and (not np.isscalar(frozen) or frozen != 0))
            or getattr(mc, 'internal_rotation', False)):
        raise ValueError('use a converged state-averaged CASSCF without constrained orbitals')
    w = np.asarray(mc.weights)
    if (w.shape != (len(mc.ci),) or np.iscomplexobj(w) or not np.all(np.isfinite(w))
            or np.min(w) < 0. or abs(w.sum()-1.) > 1.e-10):
        raise ValueError('expected one nonnegative weight per state summing to one')
    return w.copy()


def extra_mb(mc):
    """Active resolvents for all roots, their orbital sources and scratch."""
    n, a = mc.mo_coeff.shape[1], mc.ncas
    counts = [root_vector(mc, i)[1] for i in range(len(weights(mc)))]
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


def _roots(pt, motion, s, gap_tol):
    """Express every input CI vector in the solved target's active MO frame."""
    mc = pt.mc
    nc, na = mc.ncore, mc.ncas
    active = slice(nc, nc+na)
    u = mc.mo_coeff.T @ s @ pt.mo_coeff
    group = np.repeat(np.arange(4), [pt.nfrozen, nc-pt.nfrozen, na, len(u)-nc-na])
    if (not np.allclose(u.T @ u, np.eye(len(u)), atol=1.e-9, rtol=0.)
            or np.max(abs(u[group[:, None] != group[None, :]]), initial=0.) > 1.e-9):
        raise ValueError('the state average must use the same orbital subspaces')
    roots = []
    for i, w in enumerate(weights(mc)):
        ci, ne = root_vector(mc, i)
        if (ci.shape != tuple(comb(na, k) for k in ne)
                or np.iscomplexobj(ci) or not np.isfinite(ci).all()
                or abs(np.linalg.norm(ci)-1.) > 1.e-9):
            raise ValueError('finite real full CI vectors are required for each state')
        ci = fci.addons.transform_ci_for_orbital_rotation(ci, na, ne, u[active, active])
        if i == pt.root:
            if min(np.linalg.norm(ci-pt.ci), np.linalg.norm(ci+pt.ci)) > 1.e-8:
                raise ValueError('the selected CI state changed after the energy solve')
            inverse, gap = motion.inverse, motion.gap
        else:
            inverse, gap = _resolvent(motion.ha, motion.ga, ci, ne, gap_tol)
        for previous in roots:
            if previous.space.nelec == ne and abs(np.vdot(previous.ci, ci)) > 1.e-8:
                raise ValueError('the state average requires orthogonal roots in each spin sector')
        roots.append(_Root(w, FullSpace(na, ne), ci, inverse, gap))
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
    g = gradient[f:len(fock), :f]
    w[f:len(fock), :f] = uc @ ((uc.T @ g @ uf)/gap) @ uf.T
    return _sym(w)


def solve(pt, motion, state, gap_tol, density, gamma, fitted_eri):
    """Pull a target density pair through all state-averaged orbital equations."""
    mc = pt.mc
    view = SimpleNamespace(mol=mc.mol, ncore=mc.ncore, ncas=mc.ncas, nelecas=pt.nelecas,
                           get_hcore=mc.get_hcore, energy_nuc=mc.energy_nuc)
    h, g, s = orb._integrals(state, view, fitted_eri)
    roots = _roots(pt, motion, s, gap_tol)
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
    if stationary > 1.e-8:
        raise ValueError(f'state-averaged orbitals are not stationary ({stationary:.3g} Eh)')
    motion.sa_info = dict(weights=np.array([r.weight for r in roots]),
                          nelecas=tuple(r.space.nelec for r in roots),
                          gaps=np.array([r.gap for r in roots]), stationarity=stationary)

    # The target CAS energy is generally not stationary on shared orbitals.
    # Keep it in the adjoint source along with the correlation increment.
    delta, change = np.zeros_like(h), np.zeros_like(g)
    gradient = orb._orbital_gradient(h, g, density[1], gamma[1])[0]
    if 0 < pt.nfrozen < nc:
        fock = h+_jk(np, g, mean)
        w = _split(fock[:nc, :nc], gradient, pt.nfrozen, gap_tol)
        delta += w
        change += 2.*orb._mean_field(np, w, mean)
        gw = _jk(np, g, w)[active, active]
        for root in roots:
            rhs = root.space.apply_1e(gw, root.ci).ravel()
            dd, dp = _transition(root, -2.*root.weight*root.inverse @ rhs, core, active)
            delta += dd
            change += dp
        gradient += orb._orbital_gradient(h, g, delta, orb._sym8(change))[0]
    group = np.repeat(np.arange(3), [nc, na, n-nc-na])
    _check_close(gradient[group[:, None] == group[None, :]], 0., 'orbital gauge', 2.e-7)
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
    adj, gap = orb._adjoint(hess, gradient[p, q][None], gap_tol, 'SA-CASSCF')
    k = np.zeros_like(h)
    k[p, q], k[q, p] = adj[0], -adj[0]
    for root in roots:
        bra = -2.*root.weight*root.inverse @ root.mx @ adj[0]
        dd, dp = _transition(root, bra, core, active)
        delta += dd
        change += dp
    delta += k @ mean-mean @ k
    change += 4.*np.einsum('it,tqrs->iqrs', k, pair)
    change = orb._sym8(change)
    weighted = orb._weighted(h, g, density[1]+delta, gamma[1]+change)
    return delta[None], gap, change[None], weighted
