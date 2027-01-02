"""Quadratic spin-free FIC-MRCC on a finite determinant space.

Implements the non-normal-ordered cluster definition in the ORCA 7
manual, section 3.13.7. See docs/M5_FIC_MRCC.md for the rank convention,
model restrictions, outstanding literature checks and validation.
"""
from dataclasses import dataclass, field
from math import comb

import numpy as np
from pyscf.lib import logger
from scipy import sparse

from electrolites import fic_mrci as ci
from electrolites import fic_nevpt_relax as det
from electrolites._population import host
from electrolites.mrpt2_ref import embed_ci
from electrolites.mrpt2_sym import class_pattern

__all__ = ['fic_mrcc', 'FICMRCCResult']


def _memory(mc, nfrozen, max_memory):
    """Conservative estimate before constructing full-space generator maps."""
    if not np.isfinite(max_memory) or max_memory <= 0:
        raise ValueError('max_memory must be positive and finite')
    n = int(mc.mo_coeff.shape[1])-int(nfrozen)
    if n >= 64:
        raise NotImplementedError('FIC-MRCC requires fewer than 64 correlated MOs')
    a = int(mc.ncas)
    na, nb = (int(k)+int(mc.ncore)-nfrozen for k in mc.nelecas)
    nd = comb(n, na)*comb(n, nb)
    # Generator links, their images, active metric blocks and raw tensors.
    ncas_det = comb(a, mc.nelecas[0])*comb(a, mc.nelecas[1])
    words = 32*n*n*nd + 32*n**4 + 16*a**8 + 24*ncas_det*a**4
    if words*8.e-6 > max_memory:
        raise MemoryError(f'FIC-MRCC exceeds max_memory for {nd} correlated determinants')


def _locations(space, name, n):
    """Coefficient of E_pq E_rs goes to (q,p,r,s) for a transposed left map."""
    ops, free = class_pattern(name)
    ids = np.unravel_index(np.arange(np.prod(space.shapes[name])), space.shapes[name])
    values = {k: axis+space.data.off[k[1]] for k, axis in zip(free, ids)}
    p, q, r, s = [values[k] for op in ops for k in op[1:]]
    return space.data.xp.asarray(((q*n+p)*n+r)*n+s)


class _Problem:
    """Apply the spin-free cluster and Hamiltonian in determinant space."""

    def __init__(self, space, e0):
        data = space.data
        xp = self.xp = data.xp
        n = self.n = sum(data.dims.values())
        self.e0, self.space = e0, space
        self.locations = {p: _locations(space, p, n) for p in space.patterns}
        ref, ne = embed_ci(data.string._half[()], data.dims['c'], data.dims['a'],
                           data.string.sp.nelec, n)
        self.ref = xp.asarray(ref.ravel())
        links = det._excitations(n, ne).values()
        self.op = det._device(sparse.vstack(list(links), format='csr'), xp)
        g = data.eri
        self.one = (data.tensors['h1']-.5*xp.einsum('qpps->qs', g)).T.reshape(-1, 1)
        self.two = .5*g.transpose(1, 0, 2, 3).reshape(n*n, n*n)
        self.right = (self.op @ self.ref).reshape(n*n, -1)
        self.h0 = self.h(self.ref)

    def h(self, v):
        """(H - E_CAS)|v>, removing the contraction in E_pq E_rs."""
        u = (self.op @ v).reshape(self.n**2, -1)
        return self.op.T @ (self.two @ u + self.one*v).ravel() - self.e0*v

    def cluster(self, x):
        """Raw unshifted generator products defining T on *any* determinant."""
        t = self.xp.zeros(self.n**4)
        for name, a in self.space.expand(x).items():
            t[self.locations[name]] = a.ravel()
        return t.reshape(self.n**2, self.n**2)

    def act(self, t, v):
        u = (self.op @ v).reshape(self.n**2, -1)
        return self.op.T @ (t @ u).ravel()

    def project(self, v):
        """<E_pq E_rs 0|v> = <E_rs 0|E_qp v>, then rotate the metric."""
        left = (self.op @ v).reshape(self.n**2, -1)
        full = (left @ self.right.T).ravel()
        raw = {p: full[loc].reshape(self.space.shapes[p]) for p, loc in self.locations.items()}
        return self.space.project(raw)

    def evaluate(self, x):
        """Reference energy and contracted residual through BCH order two."""
        t = self.cluster(x)
        tx = self.act(t, self.ref)
        t2 = self.act(t, tx)
        h1 = self.h(tx)
        th = self.act(t, self.h0)
        linear = h1-th
        quadratic = .5*self.h(t2)-self.act(t, h1-.5*th)
        r = self.project(self.h0+linear+quadratic)
        return self.ref @ linear, self.ref @ quadratic, r

    def density(self, x):
        """Normalized density of (1+T)|0> in the correlated space."""
        psi = self.ref+self.act(self.cluster(x), self.ref)
        q = (self.op @ psi).reshape(self.n*self.n, -1)
        return host((q @ psi)/(psi @ psi)).reshape(self.n, self.n)


@dataclass
class FICMRCCResult:
    """Spin-free single-reference-root quadratic BCH energies in hartree."""
    converged: bool
    e_ref: float
    e_linear: float
    e_quadratic: float
    residual: float
    iterations: int
    class_dimensions: dict
    mo_coeff: np.ndarray = field(repr=False)
    nfrozen: int
    _x: object = field(repr=False)
    _density: np.ndarray = field(repr=False)

    @property
    def e_corr(self):
        return self.e_linear+self.e_quadratic

    @property
    def e_tot(self):
        return self.e_ref+self.e_corr

    @property
    def reference_amplitude(self):
        """CAS amplitude in the separately normalized linearized wavefunction."""
        return 1./np.sqrt(1.+float(self._x @ self._x))

    @property
    def dimension(self):
        return self._x.size

    def linearized_rdm1(self, ao_repr=False):
        """Spin-summed density of normalized (1+T)|0>, including frozen pairs."""
        if not self.converged:
            raise ValueError('converge FIC-MRCC before computing the density')
        dm = self._density.copy()
        return self.mo_coeff @ dm @ self.mo_coeff.T if ao_repr else dm


def _iterate(problem, conv_tol, max_cycle, log):
    """Preconditioned residual iteration with DIIS in the orthonormal basis."""
    xp, diag = problem.xp, problem.space.diag
    x = xp.zeros_like(diag)
    scale = xp.where(abs(diag) < .05, xp.where(diag < 0., -.05, .05), diag)
    history = []
    for cycle in range(max_cycle+1):
        first, second, r = problem.evaluate(x)
        residual = float(xp.linalg.norm(r))
        if not np.isfinite(residual):
            raise ArithmeticError('non-finite FIC-MRCC residual')
        log.info('FIC-MRCC cycle %d  E_c = %.12f  |r| = %.3e',
                 cycle, float(first+second), residual)
        if residual <= conv_tol or cycle == max_cycle:
            return x, float(first), float(second), residual, cycle
        step = r/scale
        history.append((x-step, step))
        if len(history) > 8:
            history.pop(0)
        new, errors = (xp.stack(items) for items in zip(*history))
        b = host(errors @ errors.T)
        size = len(history)
        system = np.ones((size+1, size+1))
        system[:-1, :-1] = b/np.max(np.diag(b))
        system[-1, -1] = 0.
        rhs = np.zeros(size+1)
        rhs[-1] = 1.
        weights = np.linalg.lstsq(system, rhs, rcond=1.e-13)[0][:-1]
        x = xp.asarray(weights) @ new


def fic_mrcc(mc, *, root=0, nfrozen=0, thresh=1.e-6, conv_tol=1.e-8,
             max_cycle=100, backend='cpu', max_cas=6, max_memory=2000., density_fit=None):
    """Quadratic spin-free FIC-MRCC for a real restricted CASCI or CASSCF.

    A single state defines both the contraction and the cluster operator.
    max_memory is a determinant-workspace estimate in MB. For a common RI
    Hamiltonian supply density_fit=mc.with_df. Check converged on return.
    """
    nroots = len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1
    for name, val, upper in (('root', root, nroots-1), ('nfrozen', nfrozen, mc.ncore),
                             ('max_cycle', max_cycle, np.inf)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or not 0 <= val <= upper:
            raise ValueError(f'invalid {name}')
    if mc.ci is None or not np.all(mc.converged):
        raise ValueError('converge CASCI or CASSCF first')
    if not np.isfinite(conv_tol) or conv_tol <= 0. or not np.isfinite(thresh):
        raise ValueError('need finite positive conv_tol and thresh')
    if np.ndim(mc.mo_coeff) != 2 or np.iscomplexobj(mc.mo_coeff):
        raise ValueError('restricted real orbitals are required')
    xp = ci._check(mc, thresh, backend, max_cas, density_fit=density_fit)
    _memory(mc, nfrozen, max_memory)
    data, mo, (ec, ev), _, e0, e_ref, _ = ci._setup(mc, root, nfrozen, xp, density_fit=density_fit)
    space = ci._Space(data, thresh, ec, ev)
    problem = _Problem(space, e0)
    log = logger.new_logger(mc)
    x, first, second, norm, cycle = _iterate(problem, conv_tol, max_cycle, log)
    conv = norm <= conv_tol
    if not conv:
        log.warn('FIC-MRCC did not converge, residual %.2e', norm)
    density = np.diag(np.where(np.arange(mo.shape[1]) < nfrozen, 2., 0.))
    if conv:
        density[nfrozen:, nfrozen:] = problem.density(x)
    return FICMRCCResult(conv, e_ref, first, second, norm, cycle, space.class_dimensions.copy(),
                         mo, nfrozen, x, density)
