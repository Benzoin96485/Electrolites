"""RIC-MRCCSD: renormalized internally contracted multireference CC.

    from electrolites.ric_mrcc import ric_mrccsd
    r = ric_mrccsd(mc, s=0.5, nfrozen=1)
    print(r.e_tot, r.converged)

Spin-free energies for one CASCI root with a fixed reference, after
Feldmann and Reiher, doi:10.1021/acs.jctc.4c00679, and Szenes et al.,
doi:10.1021/acs.jpca.5c07588. Energies are in hartree, the flow
parameter s in hartree^-2. See docs/M5_RIC_MRCC.md.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations

import numpy as np
from pyscf.fci import rdm
from pyscf.lib import logger

from ._mr_eom_diagrams import ACTIVE, ALL, CORE, OCC, VIRTUAL
from ._mr_eom_spatial import _path
from ._mr_eom_steps import _diis
from ._population import host
from ._ric_mrcc_diagrams import PART, expressions
from .fic_mrci import _check, _setup

__all__ = ['ric_mrccsd', 'RICResult']


@dataclass
class RICResult:
    """Energies in hartree. residual is the norm of the amplitude change.

    t1[a,i] and t2[a,b,i,j] (opposite spin) refer to the correlated
    semicanonical orbitals, with nc inactive orbitals first. Their
    all-active blocks are zero.
    """
    converged: bool
    e_ref: float
    e_linear: float
    e_quadratic: float
    cycles: int
    residual: float
    s: float
    nfrozen: int
    mo_coeff: np.ndarray = field(repr=False)
    mo_energy: np.ndarray = field(repr=False)
    t1: np.ndarray = field(repr=False)
    t2: np.ndarray = field(repr=False)

    @property
    def e_corr(self):
        return self.e_linear + self.e_quadratic

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr


def _sign(p):
    return (-1) ** sum(p[i] > p[j] for j in range(len(p)) for i in range(j))


def _cycles(p):
    seen, count = set(), 0
    for i in range(len(p)):
        count += i not in seen
        while i not in seen:
            seen.add(i)
            i = p[i]
    return count


def _direct_part(dm):
    """X of a spin-orbital singlet tensor sum_p sgn(p) delta(spins) X[.., p(..)].

    dm is its spin sum. For three particles the decomposition is not
    unique, and the pseudoinverse drops a part without any effect.
    """
    k = dm.ndim // 2
    perms = list(permutations(range(k)))
    table = np.empty((len(perms),) * 2)
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            r = tuple(p[m] for m in np.argsort(q))
            table[i, j] = _sign(r) * 2 ** _cycles(r)
    weight = np.linalg.pinv(table, rcond=1e-10)[perms.index(tuple(range(k)))]
    return sum(w * dm.transpose(tuple(range(k)) + tuple(k + i for i in p))
               for w, p in zip(weight, perms))


def cumulants(dm1, dm2, dm3):
    """Density per spin and the direct parts of the two- and three-body cumulants.

    Arguments: spin-free densities <E_pr>, <E_pq,rs>, <E_pqr,stu> with all
    creation indices first. They are equal for all members of a multiplet,
    so this is the average over M_S.
    """
    d = .5 * dm1
    l2 = _direct_part(dm2) - np.einsum('ps,qt->pqst', d, d)
    l3 = _direct_part(dm3) - np.einsum('ps,qt,ru->pqrstu', d, d, d)
    l3 -= np.einsum('ps,qrtu->pqrstu', d, l2)
    l3 -= np.einsum('qt,prsu->pqrstu', d, l2)
    l3 -= np.einsum('ru,pqst->pqrstu', d, l2)
    return d, l2, l3


def _densities(ci, ncas, nelecas):
    """Spin-free RDMs up to three particles, creation indices first."""
    dms = rdm.make_dm123('FCI3pdm_kern_sf', ci, ci, ncas, nelecas)
    dm1, dm2, dm3 = rdm.reorder_dm123(*dms)
    return dm1.T, dm2.transpose(0, 2, 1, 3), dm3.transpose(0, 2, 4, 1, 3, 5)


@lru_cache(maxsize=32)
def _plan(part, n, nc, no, scalar):
    """Slices, einsum strings and contraction orders, without molecular data."""
    window = {CORE: slice(0, nc), ACTIVE: slice(nc, no), VIRTUAL: slice(no, n),
              OCC: slice(0, no), PART: slice(nc, n), ALL: slice(0, n)}
    plan = []
    for weight, args, (out, spaces) in expressions(part):
        if scalar == bool(out):
            continue
        operands, shapes = [], []
        for typ, labels, support in args:
            key = tuple(window[m] for m in support)
            shape = tuple(x.stop - x.start for x in key)
            if typ == 'L':  # stored over the active orbitals only
                key = (slice(None),) * len(key)
            operands.append(((typ, len(labels) // 2), key))
            shapes.append(shape)
        if not all(all(x) for x in shapes):
            continue
        indices = tuple(labels for _, labels, _ in args)
        # two general and four active indices are needed with the cumulants
        route = _path(indices, tuple(shapes), max(n**4, n**2 * (no - nc)**4))
        plan.append((weight, operands, ','.join(indices) + '->' + out, route,
                     tuple(window[m] for m in spaces)))
    return plan


class _Equations:
    """The transformed Hamiltonian for given integrals and active densities.

    f and w are the generalized Fock matrix and w[p,q,r,s] = (pr|qs). The
    density d covers all orbitals, the cumulants only the active ones.
    """

    def __init__(self, f, w, d, l2, l3, nc, no, xp=np):
        self.xp, self.n, self.nc, self.no = xp, len(f), nc, no
        self.fixed = {('H', 1): f, ('H', 2): w, ('d', 1): d, ('L', 2): l2, ('L', 3): l3}
        active = xp.zeros(self.n)
        active[nc:no] = 1
        hole, part = xp.zeros(self.n), xp.zeros(self.n)
        hole[:no] = part[nc:] = 1
        self.count1 = active[:, None] + active
        self.count2 = (active[:, None, None, None] + active[:, None, None]
                       + active[:, None] + active)
        self.mask1 = xp.multiply.outer(part, hole) * (self.count1 < 2)
        self.mask2 = xp.multiply.outer(xp.multiply.outer(part, part),
                                       xp.multiply.outer(hole, hole)) * (self.count2 < 4)

    def _operands(self, t1, t2):
        ops = dict(self.fixed)
        ops['Y', 1] = ops['R', 1] = t1
        ops['Y', 2] = t2
        ops['E', 1], ops['E', 2] = t1 * (self.count1 == 0), t2 * (self.count2 == 0)
        ops['A', 1], ops['A', 2] = t1 - ops['E', 1], t2 - ops['E', 2]
        ops['B', 2] = t2 * (self.count2 == 3)
        ops['R', 2] = t2 - ops['B', 2]
        return ops

    def _terms(self, part, ops, scalar):
        for weight, args, spec, route, dest in _plan(part, self.n, self.nc, self.no, scalar):
            arrays = [ops[k][ix] for k, ix in args]
            yield dest, weight * self.xp.einsum(spec, *arrays, optimize=route)

    def residual(self, t1, t2, parts=('linear', 'quadratic')):
        """One- and two-body coefficients of H-bar on the excitation blocks."""
        ops = self._operands(t1, t2)
        r1, r2 = self.fixed['H', 1].copy(), self.xp.zeros_like(t2)
        for part in parts:
            for dest, value in self._terms(part, ops, False):
                (r1 if len(dest) == 2 else r2)[dest] += value
        # both orientations of a two-body vertex, see SpatialAlgebra.action
        r2 = r2 + r2.transpose(1, 0, 3, 2) + self.fixed['H', 2]
        return r1 * self.mask1, r2 * self.mask2

    def energy(self, t1, t2):
        """Scalar parts of the linear and of the quadratic commutator."""
        ops = self._operands(t1, t2)
        return tuple(float(sum(v for _, v in self._terms(part, ops, True)))
                     for part in ('linear', 'quadratic'))


def _damped(delta, s, xp):
    """(1 - exp(-s delta^2)) / delta, which is s delta at small delta."""
    small = abs(delta) < 1e-8
    safe = xp.where(small, 1., delta)
    return xp.where(small, s * delta, -xp.expm1(-s * safe**2) / safe)


def _solve(eqs, e, s, conv_tol, max_cycle, log):
    """Iterate t = (H-bar + t delta) (1 - exp(-s delta^2)) / delta."""
    xp, n = eqs.xp, eqs.n
    d1 = e - e[:, None]
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    g1, g2 = (_damped(d, s, xp) for d in (d1, d2))
    t1, t2 = xp.zeros((n, n)), xp.zeros((n,) * 4)
    i1, i2 = xp.nonzero(eqs.mask1), xp.nonzero(eqs.mask2)
    history, res, cycle = [], np.inf, 0
    for cycle in range(1, max_cycle + 1):
        r1, r2 = eqs.residual(t1, t2)
        new1, new2 = (r1 + t1 * d1) * g1, (r2 + t2 * d2) * g2
        step = xp.concatenate(((new1 - t1)[i1], (new2 - t2)[i2]))
        res = float(xp.linalg.norm(step))
        log.info('RIC-MRCCSD cycle %d  |dt| = %.2e', cycle, res)
        if res < conv_tol or not np.isfinite(res):
            break
        x = xp.asarray(_diis(history, host(xp.concatenate((t1[i1], t2[i2]))), host(step), 8))
        t1, t2 = xp.zeros_like(t1), xp.zeros_like(t2)
        t1[i1], t2[i2] = x[:len(i1[0])], x[len(i1[0]):]
    return t1, t2, res < conv_tol, res, cycle


def ric_mrccsd(mc, *, s=.5, root=0, nfrozen=0, conv_tol=1e-8, max_cycle=60,
               backend='cpu', max_cas=8):
    """RIC-MRCCSD energy for one CASCI root.

    mc: a converged PySCF CASSCF or CASCI with exact integrals. s is the
    flow parameter in hartree^-2, s=0 returns the CAS energy. conv_tol
    bounds the norm of the change of the spatial amplitudes. backend 'gpu'
    contracts with CuPy. Reference coefficients are not relaxed.
    """
    if not (np.isscalar(s) and np.isreal(s) and np.isfinite(s) and s >= 0):
        raise ValueError('the flow parameter s must be finite and not negative')
    if not conv_tol > 0 or max_cycle < 1:
        raise ValueError('conv_tol and max_cycle must be positive')
    nroots = len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1
    if isinstance(root, bool) or root not in range(nroots):
        raise ValueError('the requested CASCI root is not available')
    xp = _check(mc, 1., backend, max_cas)
    log = logger.new_logger(mc)
    data, mo, _, dm0, _, e_ref, _ = _setup(mc, root, nfrozen, np)
    nc, no, n = data.dims['c'], data.off['v'], len(dm0)
    a = slice(nc, no)
    w = data.eri.transpose(0, 2, 1, 3)
    f = (data.tensors['h1'] + np.einsum('piqj,ij->pq', w, dm0)
         - .5 * np.einsum('pijq,ij->pq', w, dm0))
    # semicanonical active orbitals: inactive and virtual ones already are
    u = np.eye(n)
    u[a, a] = np.linalg.eigh(f[a, a])[1]
    ci = data.string._half[()]
    d, l2, l3 = cumulants(*_densities(ci, mc.ncas, mc.nelecas))
    v = u[a, a]
    d = v.T @ d @ v
    l2 = np.einsum('pqrs,pi,qj,rk,sl->ijkl', l2, v, v, v, v, optimize=True)
    l3 = np.einsum('pqrstu,pi,qj,rk,sl,tm,uo->ijklmo', l3, v, v, v, v, v, v, optimize=True)
    f = u.T @ f @ u
    w = np.einsum('pqrs,pi,qj,rk,sl->ijkl', w, u, u, u, u, optimize=True)
    mo = mo.copy()
    mo[:, nfrozen:] = mo[:, nfrozen:] @ u
    density = np.diag(np.where(np.arange(n) < nc, 1., 0.))
    density[a, a] = d
    arrays = [xp.asarray(x) for x in (f, w, density, l2, l3)]
    eqs = _Equations(*arrays, nc, no, xp)
    t1, t2, conv, res, cycles = _solve(eqs, xp.diag(arrays[0]), float(s), conv_tol, max_cycle, log)
    linear, quadratic = eqs.energy(t1, t2)
    if not conv:
        log.warn('RIC-MRCCSD did not converge: |dt| = %.2e. A smaller s is more stable', res)
    out = RICResult(conv, e_ref, linear, quadratic, cycles, res, float(s), nfrozen, mo,
                    np.diag(f).copy(), host(t1), host(t2))
    log.note('RIC-MRCCSD(s=%g) E = %.10f  E_c = %.10f', s, out.e_tot, out.e_corr)
    return out
