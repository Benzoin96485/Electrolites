"""Analytical canonical MP2 gradients in the orthogonal NDO valence basis.

A stationary doubles functional supplies both the density and the
integral derivative. The full orbital adjoint and frozen-window response
are shared with valence CIS. See docs/M6_NDO_MP2_GRAD.md.
"""
from dataclasses import dataclass

import numpy as np

from ._ndo_grad import _adjoint, _controls, _explicit, _pullback, _transpose
from ._ndo_zvector import OrbitalGradientInfo, OrbitalResponseError
from ._population import host
from .ndo_post import MP2Result, _spaces

__all__ = ['MP2Gradient', 'OrbitalGradientInfo', 'OrbitalResponseError', 'mp2_gradient']


@dataclass(frozen=True)
class MP2Gradient(MP2Result):
    """Valence energies in Eh, Cartesian gradients in Eh/bohr, host arrays.

    Density blocks are the correlation contributions to the one-electron
    derivative. RHF has one spin-summed block, UHF one per spin. The
    density correction includes the window and occupied-virtual response.
    """
    ground_gradient: np.ndarray
    unrelaxed_gradient: np.ndarray
    response_gradient: np.ndarray
    unrelaxed_density: np.ndarray
    response_density: np.ndarray
    response_residual: float
    min_orbital_gap: float
    curvature: float
    spin_breaking_curvature: float | None
    doubles_memory_mb: float
    diagnostics: OrbitalGradientInfo | None = None

    @property
    def correlation_gradient(self):
        return self.unrelaxed_gradient+self.response_gradient

    @property
    def gradient(self):
        return self.ground_gradient+self.correlation_gradient

    @property
    def density_correction(self):
        return self.unrelaxed_density+self.response_density


class _Products:
    """Same-center products Q[(A,p,q),(i,a)] and potentials (pq|ia).

    Interatomic NDO repulsion involves only monopoles. One-center
    exchange/multipole corrections affect the orbital derivative, but
    have no explicit geometry derivative.
    """

    def __init__(self, mf, spaces):
        self.xp = xp = mf._xp
        self.n = n = mf.mol.natm
        self.monopole = mf._eri.ndim == 2
        self.w = w = (max(a.nbf for a in mf._atoms) if self.monopole
                      else mf._eri.shape[2])
        self.size = m = n*w*w
        extent = mf.nao if self.monopole else m
        pairs = [d.size for _, _, d in spaces]
        # Active doubles, same-center factors and their pullbacks, the
        # site-pair weight, SCF arrays and reshaped integral buffers.
        self.memory_mb = 8.e-6*(10*max(pairs)**2 + 7*m*sum(pairs) + 3*extent**2
                                + 2*mf._eri.size + 40*mf.nao**2)
        if self.memory_mb > mf.max_memory:
            raise MemoryError('valence MP2 doubles and derivative workspace exceed max_memory')
        self.weight = xp.zeros((extent, extent))
        if self.monopole:
            self.active = xp.asarray([i*w+k for i, atom in enumerate(mf._atoms)
                                      for k in range(atom.nbf)])
            self.diag = (self.active//w)*w*w+(self.active % w)*(w+1)
            self.local = []
            for ids, eri in mf._local:
                s = ids.shape[1]
                selected = (xp.arange(s)[:, None]*w+xp.arange(s)).ravel()
                rows = (self.active[ids[:, 0]]//w)[:, None]*w*w+selected
                self.local.append((rows, eri.reshape(s*s, s*s)))
            self.direct = mf._eri
        else:
            self.active = mf._active
            self.direct = mf._eri.transpose(0, 2, 3, 1, 4, 5).reshape(m, m)

    def _pad(self, c):
        out = self.xp.zeros((self.n*self.w, c.shape[1]))
        out[self.active] = c
        return out.reshape(self.n, self.w, c.shape[1])

    def factors(self, o, v):
        size = o.shape[1]*v.shape[1]
        q = self.xp.einsum('xpi,xqa->xpqia', self._pad(o), self._pad(v))
        q = q.reshape(self.size, size)
        if self.monopole:
            potential = self.xp.zeros_like(q)
            potential[self.diag] = self.direct @ q[self.diag]
            for rows, eri in self.local:
                potential[rows] += eri @ q[rows]
        else:
            potential = self.direct @ q
        return q, potential, self.xp.zeros_like(q)

    def accumulate(self, p, left, right):
        q, v, change = left
        r, u, other = right
        change += u @ p.T
        other += v @ p
        if self.monopole:
            q, r = q[self.diag], r[self.diag]
        self.weight += (q @ p) @ r.T

    def coefficient_derivative(self, o, v, change):
        """Contract the two legs of each product back into AO-by-MO arrays."""
        no, nv = o.shape[1], v.shape[1]
        change = change.reshape(self.n, self.w, self.w, no, nv)
        a = self.xp.einsum('xpqia,xqa->xpi', change, self._pad(v))
        b = self.xp.einsum('xpqia,xpi->xqa', change, self._pad(o))
        return (a.reshape(-1, no)[self.active], b.reshape(-1, nv)[self.active])

    def pair_term(self):
        """Return an AO pair contraction, counting (AA|BB) and (BB|AA) once each."""
        weight = host(self.weight+self.weight.T)
        monopole = self.monopole
        if not monopole:
            weight = weight.reshape((self.n, self.w, self.w)*2)

        def add_pair(block, i, j, ia, jb):
            n, _, m, _ = block.shape
            if monopole:
                p, q = np.arange(n)[:, None], np.arange(m)
                block[p, p, q, q] += weight[ia, jb]
            else:
                block += weight[i, :n, :n, j, :m, :m]
        return add_pair


def _density(t, o, v):
    """Virtual occupation and occupied depletion from the first two indices."""
    occ = t.reshape(o.shape[1], -1)
    vir = t.swapaxes(0, 1).reshape(v.shape[1], -1)
    return v @ (vir @ vir.T) @ v.T-o @ (occ @ occ.T) @ o.T


def _doubles(mf, spaces):
    """Energy and derivatives of the stationary Hylleraas functional."""
    xp = mf._xp
    products = _Products(mf, spaces)
    factors = [products.factors(o, v) if gap.size else None for o, v, gap in spaces]
    density = xp.zeros((len(spaces), mf.nao, mf.nao))
    dc = xp.zeros_like(density)
    os = ss = 0.
    for s, (o, v, gap) in enumerate(spaces):
        if not gap.size:
            continue
        for r, (other_o, other_v, other_gap) in enumerate(spaces[:s+1]):
            if not other_gap.size:
                continue
            q, _, _ = factors[r]
            _, potential, _ = factors[s]
            g = (q.T @ potential).reshape(*other_gap.shape, *gap.shape)
            denominator = other_gap[:, :, None, None]+gap[None, None, :, :]
            partial = xp.zeros_like(g)
            if r != s or not mf.unrestricted:
                # There is one alpha-beta block. RHF uses identical orbitals.
                t = -g/denominator
                os += float((t*g).sum())
                density[r] += _density(t, other_o, other_v)
                density[s] += _density(t.transpose(2, 3, 0, 1), o, v)
                partial += 2*t
            if r == s and min(gap.shape) > 1:
                # Each like-spin unordered pair occurs four times. There
                # are two identical blocks when the orbitals are restricted.
                a = g-g.swapaxes(1, 3)
                t = -a/denominator
                weight = .25*mf._fac
                ss += weight*float((t*a).sum())
                density[s] += (2*weight)*_density(t, o, v)
                partial += (4*weight)*t
            products.accumulate(partial.reshape(other_gap.size, gap.size),
                                factors[r], factors[s])
    # Cross-spin terms change both factors, including the first spin
    # when the second is processed.
    for s, (o, v, gap) in enumerate(spaces):
        if not gap.size:
            continue
        left, right = products.coefficient_derivative(o, v, factors[s][2])
        n = mf._occupied[s]
        dc[s, :, n-o.shape[1]:n] = left
        dc[s, :, n:n+v.shape[1]] = right
    return os, ss, density, dc, products.pair_term(), products.memory_mb


def _orbital_rhs(mf, p, u, dc, c, f):
    """Real orbital rotations of the Fock derivative U:F and doubles integrals."""
    a = _pullback(mf._veff(u), p)+_pullback(f, u)
    a = _transpose(c) @ (a @ c+dc)
    return _transpose(a)-a


def mp2_gradient(mf, *, frozen=0, nvir=None, tol=1e-7, solver='dense',
                 residual_tol=None, max_cg=None, **solver_options):
    """Analytical canonical MP2 energy gradient of NDO, NDDO and ZNDDO models.

    Use mf.mp2 counts, including (alpha, beta) pairs for UHF. Require a resolved
    canonical window, positive occupied-virtual gaps and real curvatures,
    including RHF spin-breaking rotations. tol is in Eh, before curvature
    scaling. The orbital response uses all rotations including frozen MOs.

    solver='davidson' uses matrix-free stability checks and preconditioned
    conjugate gradients for the orbital adjoint. The MP2 amplitudes stay
    in core. Optional solver controls follow mf.cis_gradient.
    """
    max_cg = _controls(mf, tol, solver, residual_tol, max_cg, solver_options)
    spaces = _spaces(mf, frozen, nvir, spin_windows=True)
    if not mf.scf_summary['residual'] <= 1.e-7:
        raise ValueError('tighten SCF convergence before computing MP2 gradients')
    if any(d.size and not float(d.min()) > tol for _, _, d in spaces):
        raise ValueError('MP2 gradient requires a positive, resolved occupied-virtual gap')
    xp = mf._xp
    expected = xp.asarray(mf._occupied)[:, None] > xp.arange(mf.nao)
    if not bool(xp.all(mf.mo_occ == mf._fac*expected)):
        raise ValueError('MP2 gradient requires canonical integer occupations')
    p = mf._spins(mf.make_rdm1())
    c = mf.mo_coeff if mf.unrestricted else mf.mo_coeff[None]
    f = mf.get_hcore()+mf._veff(p)
    error = _transpose(c) @ f @ c-mf.mo_energy[..., None, :]*xp.eye(mf.nao)
    if (not float(xp.max(xp.abs(error))) <= 1.e-7
            or not float(xp.max(xp.abs(_transpose(c) @ c-xp.eye(mf.nao)))) <= 1.e-8):
        raise ValueError('MP2 gradient requires orthonormal canonical SCF orbitals')
    os, ss, u, dc, add_pair, memory = _doubles(mf, spaces)
    rhs = _orbital_rhs(mf, p, u, dc, c, f)
    w, residual, gap, curvature, breaking, info = _adjoint(
        mf, rhs, c, frozen, nvir, tol, solver, solver_options, max_cg)
    u, w = host(u), host(w)
    unrelaxed, response = _explicit(mf, host(p), u, w, add_pair)
    if not (np.isfinite(os+ss) and np.isfinite(unrelaxed+response).all()):
        raise RuntimeError('nonfinite valence MP2 energy or gradient')
    return MP2Gradient(mf.e_tot+ss+os, ss+os, os, ss, mf.gradient(),
                       unrelaxed, response, u, w, residual, gap, curvature,
                       breaking, memory, info)
