"""Analytic gradients, relaxed AO density and dipole of ground-state CC2.

This differentiates the converged electronic energy including the HF orbital
equations. The fixed-orbital perturbation operator of cc2_response has a
different doubles term. See docs/M6_CC2_GRAD.md for the Lagrangian.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from . import cc2_response as response
from . import cc_triples as ct
from ._cc_gradient import _exact, _fitted, _relax, _separable, _sym
from ._cc_gradient import _response as _response
from ._population import host

__all__ = ['Result', 'kernel']

_e = ct._ein


@dataclass
class Result:
    """Host outputs in atomic units. dm1 is spin-resolved with two AO blocks."""
    e_tot: float
    e_corr: float
    e_density: float
    dm1: np.ndarray
    dipole: np.ndarray
    bare_dipole: np.ndarray
    fixed_dipole: np.ndarray
    de: np.ndarray | None
    amplitude_residual: float
    adjoint_residual: float
    orbital_residual: float
    backend: str
    solver: str

    @property
    def residual(self):
        return max(self.amplitude_residual, self.adjoint_residual, self.orbital_residual)

    @property
    def dipole_debye(self):
        return self.dipole*nist.AU2DEBYE


class _Density:
    """Derivatives of E + L1 R1 + L2 R2 / 4 at fixed amplitudes.

    Bare G and F are treated as independent arguments. For an arbitrary
    symmetric matrix factor B, factors(B) is the full derivative with
    respect to B when G = B B^T, linear in B. This also acts on a batch
    of AO pair selectors, with no derivative of a pivoted factorization.
    """

    def __init__(self, cc, lengths):
        self.xp, self.n = cc.xp, cc.no
        self.nmo = sum(cc.t1.shape)
        self.t1, self.t2 = cc.t1, cc.t2
        self.l1, self.l2 = cc.l1, cc.l2
        self.idx = response._index(lengths, cc.xp)
        t, u, a, lam, n = cc.t1, cc.t2, cc.l1, cc.l2, cc.no
        # H = (1-T1) (F+G[T1]) (1+T1). The singles equation contracts
        # H_vo and H_ov, while the orbital energies in R2 use bare F.
        v = self.left = cc.xp.eye(self.nmo)
        w = self.right = v.copy()
        v[n:, :n] = -t.T
        w[n:, :n] = t.T
        h = cc.xp.zeros_like(v)
        h[n:, :n] = a.T
        h[:n, n:] = _e('ia,ijab->jb', a, u)
        self.dressed = v.T @ h @ w.T
        gamma = self.dressed.copy()
        gamma[:n, n:] += t
        gamma[n:, n:] += .5*_e('ijab,ijac->bc', lam, u)
        gamma[:n, :n] -= .5*_e('ijab,ikab->kj', lam, u)
        self.gamma = self.split(_sym(gamma))

    def split(self, x):
        return [x[self.xp.ix_(i, i)] for i in self.idx]

    def factors(self, parts):
        """Map the two collinear spin factors to their symmetric adjoints."""
        b = response._blocks(self.xp, parts, self.idx)
        n, h = self.n, self.dressed
        t, u, a = self.t1, self.t2, self.l1
        ov = b[:n, n:]
        j = _e('iaP,ia->P', ov, t)
        y = response._sum_ov(u, ov)

        # H's mean field G[T1], including both vertices of the exchange.
        g = h[:, :, None]*j
        g[:n, n:] += t[:, :, None]*_e('pq,pqP->P', h, b)
        g[:, n:] -= _e('piP,ia->paP', _e('pq,iqP->piP', h, b[:n]), t)
        g[:n] -= _e('aqP,ia->iqP', _e('pq,paP->aqP', h, b[:, n:]), t)

        # E_corr: T2 and both direct and exchange T1 products.
        g[:n, n:] += y+t[:, :, None]*j
        g[:n, n:] -= _e('ijP,ja->iaP', _e('ib,jbP->ijP', t, ov), t)

        # D = (1-T1) B (1+T1), and Y = T2 B_ov.
        d = _e('ip,pqP->iqP', self.left, b)
        d = _e('iqP,qj->ijP', d, self.right)
        z = _e('ia,acP->icP', a, d[n:, n:])-_e('ia,kiP->kaP', a, d[:n, :n])
        g[:n, n:] += response._sum_ov(u, z)
        dual = self.xp.zeros_like(d)
        dual[n:, n:] = _e('ia,icP->acP', a, y)
        dual[:n, :n] = -_e('ia,kaP->kiP', a, y)
        vo = d[n:, :n].swapaxes(0, 1)
        dual[n:, :n] = response._sum_ov(self.l2, vo).swapaxes(0, 1)
        g += _e('ip,ijP->pjP', self.left, _e('ijP,qj->iqP', dual, self.right))
        return self.split(_sym(g))


def _reference(mf, frozen, device):
    """Validate the full MO space, including orbitals frozen in CC2."""
    from .mp2_polar import _check_orbitals
    from .multipole import _check
    gpu, restricted = ct._check_reference(mf)
    _check(mf)
    if getattr(mf, 'only_dfj', False):
        raise NotImplementedError('CC2 gradients require full DF-JK or exact HF')
    if (getattr(mf, 'disp', None) or getattr(mf, 'with_pressure', None) is not None
            or getattr(mf, 'field_components', None) is not None):
        raise NotImplementedError('unmodified vacuum HF required')
    if not np.isfinite(float(mf.e_tot)):
        raise ValueError('nonfinite SCF energy')
    if not isinstance(frozen, Integral) or isinstance(frozen, bool) or frozen < 0:
        raise ValueError('frozen must be a nonnegative integer')
    occ = np.atleast_2d(host(mf.mo_occ))
    if occ.shape[1] != mf.mol.nao:
        raise NotImplementedError('CC2 gradients need a complete MO space')
    if (np.diff(occ, axis=-1) > 0).any():
        raise ValueError('occupied orbitals must precede virtual orbitals')
    nelec = (np.array([occ.sum()//2]*2) if restricted else occ.sum(axis=1))
    if tuple(nelec) != tuple(mf.mol.nelec):
        raise ValueError('inconsistent electron count')
    nocc = [int(np.count_nonzero(o)) for o in occ]
    if frozen > min(nocc) or frozen >= max(nocc):
        raise ValueError('invalid doubly occupied frozen core')
    if device == 'gpu' and not gpu:
        if mf.mol.nelectron == 1 and any(t.__name__ == 'HF1e' for t in type(mf).__mro__):
            # PySCF uses a special core-only solver. GPU4PySCF 1.8.1
            # has no matching uhf.HF1e class. Transfer the converged
            # two-spin arrays through the ordinary UHF interface.
            from pyscf import lib
            from pyscf.scf import uhf
            fit = getattr(mf, 'with_df', None)
            mf = lib.view(mf.undo_df() if fit is not None else mf, uhf.UHF)
            if fit is not None:
                mf = mf.density_fit(with_df=fit)
        mf = mf.to_gpu()
    elif device == 'cpu' and gpu:
        mf = mf.to_cpu()
    if mf.mol.nelectron == 1:
        mf = response._single_electron(mf)
    xp = ct.array_module(mf.mo_coeff)
    c, eps = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)
    if restricted:
        c, eps, nocc = [c]*2, [eps]*2, nocc*2
    overlap = xp.asarray(mf.get_ovlp())
    for a, e, n in zip(c, eps, nocc):
        if not bool(xp.isfinite(e).all()) or not bool(xp.isfinite(a).all()):
            raise ValueError('nonfinite orbitals')
        if not float(abs(a.T @ overlap @ a-xp.eye(len(e))).max()) < 1.e-7:
            raise ValueError('orthonormal orbitals required')
        if n and n < len(e) and not float(e[n:].min()-e[:n].max()) > 1.e-8:
            raise ValueError('positive occupied-virtual gaps required')
        if frozen and n > frozen and float(e[frozen:n].min()-e[:frozen].max()) < 1.e-3:
            raise ValueError('degenerate or unordered frozen-active occupied boundary')
    if not _check_orbitals(mf, xp) < 1.e-5:
        raise ValueError('canonical converged orbitals required including the frozen core')
    return mf, c, eps, nocc


def kernel(mf, *, frozen=0, auxbasis=None, device=None, gradient=True, tol=1.e-10,
           z_tol=1.e-10, max_cycle=100, max_space=72, max_memory=None, solver='auto'):
    """Ground-state CC2 relaxed density, dipole and optional nuclear gradient.

    frozen counts the lowest occupied orbitals per spin. auxbasis=None
    selects conventional Coulomb integrals and 'auto' the MP2 fit. device
    can follow the SCF (None), or select 'cpu' or 'gpu'. For gradients
    the SCF response and CC2 use the same device. All units are atomic.
    """
    if not isinstance(z_tol, Real) or isinstance(z_tol, bool) or not 0 < z_tol < 1.:
        raise ValueError('z_tol must be positive and below one')
    mf, c, eps, nocc = _reference(mf, frozen, device)
    with mf.mol.with_common_orig((0, 0, 0)):
        q = response.CC2(mf, frozen=frozen, auxbasis=auxbasis, device=device, tol=tol,
                         max_cycle=max_cycle, max_space=max_space, max_memory=max_memory,
                         solver=solver)
    xp, mol = q.cc.xp, mf.mol
    lengths = [(n-frozen, len(e)-n) for n, e in zip(nocc, eps)]
    density = _Density(q.cc, lengths)
    info = dict(e_tot=q.e_tot, fixed_dipole=q.dipole, amplitude_residual=q.cc.amplitude_error,
                adjoint_residual=q.adjoint_residual, backend=q.backend, solver=q.solver)
    ec = q.e_tot-float(mf.e_tot)
    # Release the Jacobian and perturbation vectors before AO derivatives.
    q.cc.direct = None  # break the cycle between Folded and _Equations
    del q
    if max_memory is None:
        max_memory = mf.max_memory
    if auxbasis is None:
        x, de = _exact(mol, density, c, frozen, gradient, max_memory)
    else:
        x, de = _fitted(mf, density, c, frozen, auxbasis, gradient, max_memory)
    d, w, energy, residual = _relax(mf, density, c, eps, nocc, frozen, x, z_tol, max_cycle)
    if not abs(energy-ec) < max(2.e-8, 20*tol):
        raise RuntimeError(f'CC2 density and energy differ by {energy-ec:.3g} Eh')
    dm = xp.stack([a @ y @ a.T for a, y in zip(c, d)])
    if gradient:
        de += _separable(mf, c, eps, nocc, d, dm, w, xp)
    ref = xp.stack([a[:, :n] @ a[:, :n].T for a, n in zip(c, nocc)])
    total = host(ref+dm)
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor_symmetric('int1e_r', comp=3)

    def dipole(dm):
        return mol.atom_charges() @ mol.atom_coords()-_e('xij,ij->x', r, dm)

    # The pre-Z density of the orbital-relaxed Lagrangian contains the
    # bare doubles commutator. The fixed-orbital CC2 model dresses it.
    bare = ref.sum(axis=0)
    for a, g in zip(c, density.gamma):
        bare += a[:, frozen:] @ g @ a[:, frozen:].T
    return Result(e_corr=ec, e_density=energy, dm1=total, dipole=dipole(total.sum(axis=0)),
                  bare_dipole=dipole(host(bare)), de=de, orbital_residual=residual, **info)
