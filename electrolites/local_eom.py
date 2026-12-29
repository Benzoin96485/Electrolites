"""Restricted local IP/EA-EOM-CCSD and back-transformed PNO references.

See docs/M3_LOCAL_EOM.md for the excitation spaces, residuals and limits.
The reduced problem is solved in the local basis. The full Jacobian
actions use PySCF or Electrolites GPU kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment
from pyscf import lib
from pyscf.cc import eom_rccsd, uccsd

from ._local_eom_pno import BackTransformed, back_transform
from ._local_eom_space import (LocalSpace, _array, _integer, _sector, boys,
                               full_space, pno_space)
from .ueom_dyson import DysonOrbitals, _one_spin, _pair

if TYPE_CHECKING:
    from ._local_ueom_space import AttachmentSpace, SpinSpace


__all__ = ['LocalSpace', 'BackTransformed', 'back_transform', 'boys',
           'full_space', 'pno_space', 'Problem', 'kernel', 'track',
           'Roots', 'Match', 'Refinement', 'Dyson']


def _norm(a):
    return np.linalg.norm(a, axis=1)


def _unit(a):
    return a / _norm(a)[:, None]


@dataclass(frozen=True)
class Dyson:
    """Real transition amplitudes for the alpha member of the doublet.

    The labels specify the bra. Frozen MOs have zero amplitude.
    """
    charged_mo: np.ndarray
    ground_mo: np.ndarray
    charged_ao: np.ndarray
    ground_ao: np.ndarray

    @property
    def residue(self):
        return np.einsum('ki,ki->k', self.charged_mo, self.ground_mo)

    @property
    def pole_strength(self):
        return _norm(self.charged_mo) * _norm(self.ground_mo)


@dataclass(frozen=True)
class Roots:
    """E(N +/- 1) minus E(N), in Eh. EA has the attachment-energy sign.

    Vectors and residuals are rows in the full active MO coordinates.
    Left and right satisfy left @ right.T = I.
    """
    space: LocalSpace | SpinSpace | AttachmentSpace
    energies: np.ndarray
    e_reference: float
    right: np.ndarray
    left: np.ndarray
    right_residual: np.ndarray
    left_residual: np.ndarray
    active_mo: np.ndarray
    dyson: Dyson | DysonOrbitals | None

    @property
    def total_energies(self):
        return self.e_reference + self.energies

    @property
    def projected_residual(self):
        """Maximum of left and right relative residuals in the solved space."""
        return np.maximum(_norm(self.space.compress(self.right_residual)) / _norm(self.right),
                          _norm(self.space.compress(self.left_residual)) / _norm(self.left))

    @property
    def full_residual(self):
        """Same diagnostic before projection, including omitted components."""
        return np.maximum(_norm(self.right_residual) / _norm(self.right),
                          _norm(self.left_residual) / _norm(self.left))


@dataclass(frozen=True)
class Match:
    """One-to-one assignment and per-root scores in the old order."""
    order: np.ndarray
    scores: np.ndarray
    accepted: np.ndarray


def track(previous, current, *, threshold=.7, gap=1e-7):
    """Match roots across truncations in a fixed MO basis.

    Score each pair by the geometric mean of absolute left and right
    cosines. Flag unresolved, ambiguous or weak matches. A flagged
    assignment is retained for inspection only.
    """
    if not (0 < threshold <= 1 and np.isfinite(gap) and gap >= 0):
        raise ValueError('invalid tracking threshold or gap')
    if (previous.space.sector != current.space.sector
            or getattr(previous.space, 'spin', None) != getattr(current.space, 'spin', None)
            or previous.space.nocc != current.space.nocc
            or previous.active_mo.shape != current.active_mo.shape
            or not np.allclose(previous.active_mo, current.active_mo, atol=1e-10, rtol=0)):
        raise ValueError('track requires a fixed sector and active MO basis')
    if len(previous.energies) > len(current.energies):
        raise ValueError('need at least as many candidates as tracked roots')
    if hasattr(previous, '_local_score') or hasattr(current, '_local_score'):
        if type(previous) is not type(current):
            raise ValueError('track requires two full or two reduced sets of roots')
        score = previous._local_score(current)
    else:
        score = np.sqrt(abs((_unit(previous.left) @ _unit(current.left).T)
                            * (_unit(previous.right) @ _unit(current.right).T)))
    rows, cols = linear_sum_assignment(-score)
    best = score[rows, cols]
    accepted = best >= threshold
    # A unique best in both directions is required for individual labeling.
    accepted &= ((score >= best[:, None] - 1e-10).sum(axis=1) == 1)
    accepted &= ((score[:, cols] >= best[None, :] - 1e-10).sum(axis=0) == 1)
    for energies, idx in ((previous.energies, rows), (current.energies, cols)):
        accepted &= (abs(energies[:, None]-energies[idx]) <= gap).sum(axis=0) == 1
    return Match(cols, best, accepted)


@dataclass(frozen=True)
class Refinement:
    """Convergence refers to full residuals of the computed roots."""
    steps: tuple
    matches: tuple
    converged: bool


def _spin_amplitudes(sector, vector, no, nv, left):
    """Map a restricted doublet into the alpha UCCSD spin blocks.

    Restricted left coordinates are duals. Undo the spin Gram matrix
    (2 I - exchange) on doubles before applying the right spin map.
    """
    ip = sector == 'IP'
    k = no if ip else nv
    d = vector[k:].reshape((no, no, nv) if ip else (no, nv, nv))
    z = -d if ip else d
    zt = z.swapaxes(0, 1) if ip else z.swapaxes(1, 2)
    if left:
        z, zt = (2*z + zt)/3, (2*zt + z)/3
    # _one_spin uses only the alpha channel and its beta spectator.
    return (vector[:k], None), (z-zt, None, z, None)


def _lambda(cc, gpu):
    if (not getattr(cc, 'converged_lambda', False)
            or getattr(cc, '_lambda_kind', 'ccsd') != 'ccsd'
            or cc.l1 is None or cc.l2 is None):
        if gpu and not hasattr(cc, '_build_df') and not isinstance(cc.t1, tuple):
            from . import ccsd_lambda_gpu
            ccsd_lambda_gpu.solve_lambda(cc)
        else:
            cc.solve_lambda()
    if not cc.converged_lambda:
        raise RuntimeError('ground-state Lambda did not converge')


def _dyson(cc, sector, right, left):
    no, nv = cc.t1.shape
    t1, t2 = uccsd.amplitudes_from_rccsd(_array(cc.t1, 'T1'), _array(cc.t2, 'T2'))
    l1, l2 = uccsd.amplitudes_from_rccsd(_array(cc.l1, 'L1'), _array(cc.l2, 'L2'))
    mo = _array(cc.mo_coeff, 'MO coefficients')
    mask = _mask(cc)
    c = np.zeros((len(right), mo.shape[1]))
    g = np.zeros_like(c)
    for k, (x, y) in enumerate(zip(left, right)):
        lx = _spin_amplitudes(sector, x, no, nv, True)
        ry = _spin_amplitudes(sector, y, no, nv, False)
        c[k, mask], g[k, mask] = _one_spin(sector, 0, t1, t2, l1, l2, lx, ry,
                                            np.einsum, np.concatenate)
    return Dyson(c, g, c @ mo.T, g @ mo.T)


def _mask(cc):
    mask = cc.get_frozen_mask()
    return np.asarray(mask.get() if hasattr(mask, '__cuda_array_interface__') else mask,
                      dtype=bool)


def _davidson(action, space, diagonal, nroots, tol, max_cycle, max_space, max_memory,
              nsingles=0):
    """Project a canonical diagonal, or take a local one directly (space=None)."""
    idx = np.argsort(diagonal)
    guesses = []

    def seed(i):
        vec = np.zeros_like(diagonal)
        vec[i] = 1.
        x = space.compress(vec) if space is not None else vec
        for g in guesses:
            x -= g * (g @ x)
        norm = np.linalg.norm(x)
        if norm > 1e-6:
            guesses.append(x / norm)
            return True
        return False

    n1 = 0
    for i in idx:
        if seed(i) and i < nsingles:
            n1 += 1
        if len(guesses) == nroots:
            break
    if len(guesses) != nroots:
        raise RuntimeError('not enough independent EOM guesses')

    # Doubles can have the lowest diagonal entries and lie in a different
    # symmetry sector from the lowest 1h/1p root. A tiny residual on both
    # sides then gives no warning of a missing pole. Retain the diagonal
    # guesses for satellites and supplement with low 1h/1p projections.
    target = min(nroots, 4)
    if n1 < target and nsingles:
        for i in np.argsort(diagonal[:nsingles]):
            if seed(i):
                n1 += 1
                if n1 == target:
                    break

    def precond(r, energy, x):
        d = diagonal - energy
        d[abs(d) < 1e-6] = 1e-6
        return space.compress(space.expand(r) / d) if space is not None else r / d

    # Iterate the added directions too. If the lowest diagonal guess
    # is already an eigenvector of one block, merely adding initial
    # vectors can still stop before the other block has been explored.
    conv, energy, vectors = lib.davidson_nosym1(
        action, guesses, precond, nroots=len(guesses), max_cycle=max_cycle,
        max_space=max_space, tol=min(1e-12, tol*.01), tol_residual=tol*.25,
        lindep=1e-24, max_memory=max_memory, verbose=0)
    keep = np.argsort(energy)[:nroots]
    if len(keep) != nroots or not np.all(np.asarray(conv)[keep]):
        raise RuntimeError('local EOM Davidson did not converge')
    return np.asarray(energy)[keep], np.asarray(vectors)[keep]


class Problem:
    """Reuse IP or EA intermediates for a fixed restricted reference."""

    def __init__(self, reference, sector):
        self._reference(reference, sector)
        if self.gpu:
            from . import eom_gpu as provider
        else:
            provider = eom_rccsd
        self.eom = (provider.EOMIP if self.sector == 'IP' else provider.EOMEA)(self.cc)
        self.eom.partition = None
        h = self.eom.make_imds()
        self._right, self._diag = self.eom.gen_matvec(h)
        self._left, _ = self.eom.gen_matvec(h, left=True)

    def _reference(self, reference, sector):
        self.sector = _sector(sector)
        self.back_transformed = isinstance(reference, BackTransformed)
        self.cc = cc = reference.cc if self.back_transformed else reference
        if not self.back_transformed and not getattr(cc, 'converged', False):
            raise RuntimeError('converge the CCSD reference before EOM')
        if (getattr(cc.t1, 'ndim', 0) != 2 or min(cc.t1.shape) == 0
                or getattr(cc.t2, 'ndim', 0) != 4 or cc.t1.dtype.kind != 'f'
                or cc.t2.dtype.kind != 'f'):
            raise ValueError('real restricted CCSD amplitudes required')
        self.no, self.nv = o, v = cc.t1.shape
        occ = _array(cc.mo_occ, 'occupations')
        if (occ.ndim != 1 or not np.isin(occ, [0., 2.]).all()
                or not np.array_equal(occ[_mask(cc)], np.repeat([2., 0.], [o, v]))
                or cc.t2.shape != (o, o, v, v)):
            raise ValueError('inconsistent active space or non-RHF reference')
        self.active_mo = _array(cc.mo_coeff, 'MO coefficients')[:, _mask(cc)]
        self.e_reference = float(reference.e_reference if self.back_transformed else cc.e_tot)
        self.gpu = hasattr(cc, '_gscf') or type(cc).__module__.startswith('gpu4pyscf.')

    def _preconditioner(self, space):
        return space, self._diag

    def _image(self, space, rows, left):
        return np.asarray((self._left if left else self._right)(rows))

    def _check_space(self, space):
        if (self.sector, self.no, self.nv) != (space.sector, space.nocc, space.nvir):
            raise ValueError('EOM space differs in sector or active dimensions')

    def action(self, space, vectors, *, left=False):
        """Reduced Jacobian or its transpose on a vector or rows of vectors."""
        self._check_space(space)
        x = space.expand(vectors)
        f = self._left if left else self._right
        y = space.compress(f(np.atleast_2d(x)))
        return y[0] if x.ndim == 1 else y

    def matrix(self, space, *, batch=8):
        """Explicit reduced Jacobian for small systems and validation."""
        self._check_space(space)
        batch = _integer(batch, 'batch')
        n = space.size
        if 8*n*n > self.cc.max_memory * 1e6 / 8:
            raise MemoryError('use Davidson for this reduced dimension')
        h = np.empty((n, n))
        for i in range(0, n, batch):
            j = min(n, i+batch)
            x = np.zeros((j-i, n))
            x[:, i:j] = np.eye(j-i)
            h[:, i:j] = self.action(space, x).T
        return h

    def _properties(self, energies, right, left):
        return _dyson(self.cc, self.sector, right, left)

    def _vectors(self, space, nroots, method, tol, max_cycle, max_space):
        self._check_space(space)
        nroots = _integer(nroots, 'nroots')
        max_cycle = _integer(max_cycle, 'max_cycle')
        max_space = _integer(max_space, 'max_space', 2)
        if nroots > space.size or not np.isfinite(tol) or tol <= 0:
            raise ValueError('invalid root count or residual tolerance')
        if method == 'auto':
            method = 'dense' if space.size <= 64 else 'davidson'
        if method == 'dense':
            w, left_vectors, right_vectors = scipy.linalg.eig(self.matrix(space), left=True)
            idx = np.argsort(w.real)[:nroots]
            if (np.any(abs(w[idx].imag) > 1e-12)
                    or np.any(abs(right_vectors[:, idx].imag) > 1e-9)
                    or np.any(abs(left_vectors[:, idx].imag) > 1e-9)):
                raise RuntimeError('complex local EOM root')
            er = el = w[idx].real
            right, left = right_vectors[:, idx].T.real, left_vectors[:, idx].T.real
        elif method == 'davidson':
            projector, diag = self._preconditioner(space)
            if projector is None:
                # Direct RI uses the retained single spin channel.
                nsingles = space._offset[0]
            else:
                # Canonical UHF packing includes both spin channels.
                nsingles = int(np.sum(space.nocc if self.sector == 'IP' else space.nvir))
            options = (projector, diag, nroots, tol, max_cycle, max_space,
                       self.cc.max_memory, nsingles)
            er, right = _davidson(lambda x: self.action(space, x), *options)
            el, left = _davidson(lambda x: self.action(space, x, left=True), *options)
        else:
            raise ValueError("method must be 'auto', 'dense' or 'davidson'")
        return er, right, _pair(er, right, el, left)

    def solve(self, space, nroots=1, *, method='auto', tol=1e-8,
              max_cycle=100, max_space=30, dyson=False):
        """Solve both sides, normalize, and recompute both residuals.

        Dense selects the lowest real energies, rejecting complex roots
        among the requested states. Davidson seeks low real roots from
        diagonal and one-hole/one-particle guesses. Verify near crossings with extra
        roots or a small dense solve. For reconstructed amplitudes the
        fixed-T Lambda approximation requires explicit dyson='fixed_t'.
        """
        if dyson is not False:
            if self.back_transformed and dyson != 'fixed_t':
                raise ValueError("a reconstructed reference needs dyson='fixed_t' for Lambda")
            if not self.back_transformed and dyson is not True:
                raise ValueError('use dyson=True or False with a converged reference')
        er, right, left = self._vectors(space, nroots, method, tol, max_cycle, max_space)
        right, left = space.expand(right), space.expand(left)
        dr = self._image(space, right, False) - er[:, None]*right
        dl = self._image(space, left, True) - er[:, None]*left
        props = None
        if dyson:
            _lambda(self.cc, self.gpu)
            props = self._properties(er, right, left)
        result = Roots(space, er, self.e_reference, right, left, dr, dl, self.active_mo, props)
        error = result.projected_residual
        if not np.all(error <= tol):
            raise RuntimeError(f'projected EOM residual {error.max():.3g} exceeds {tol:g}')
        return result

    def refine(self, space, nroots=1, *, target=1e-3, add=1, max_steps=10, **kwargs):
        """Expand missing virtual directions using both sides of all roots.

        The target is the largest full relative residual in Eh. Examine
        matches before comparing individual roots across steps. No claim
        is made about errors in the reference amplitudes.
        """
        max_steps, add = _integer(max_steps, 'max_steps'), _integer(add, 'add')
        if not np.isfinite(target) or target <= 0:
            raise ValueError('target must be finite and positive')
        history, matches = [], []
        for i in range(max_steps):
            roots = self.solve(space, nroots, **kwargs)
            if i:
                matches.append(track(history[-1], roots))
            history.append(roots)
            converged = bool(np.all(roots.full_residual <= target))
            if converged or i+1 == max_steps:
                break
            residuals = np.vstack((roots.right_residual / _norm(roots.right)[:, None],
                                   roots.left_residual / _norm(roots.left)[:, None]))
            new = space.enlarge(residuals, add)
            if new.size == space.size:
                break
            space = new
        return Refinement(tuple(history), tuple(matches), converged)


def kernel(reference, space, nroots=1, **kwargs):
    """Convenience entry point for a single IP or EA calculation."""
    return Problem(reference, space.sector).solve(space, nroots, **kwargs)
