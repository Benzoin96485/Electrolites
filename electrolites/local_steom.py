"""Local and back-transformed PNO STEOM and IH-FSMR for closed shells.

The IP/EA Davidson spaces are restricted *before* diagonalization. Each
charged mode uses its own domain and can refine against the omitted
components of the residual. Re-expanded roots then enter the canonical
second similarity transformation. See docs/M3_LOCAL_STEOM.md.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np
from pyscf import lib
from pyscf.cc import eom_rccsd
from scipy.linalg import eig, svdvals

from . import local_eom as le
from . import steom

__all__ = ['prepare', 'Model', 'History', 'Step']


@dataclass(frozen=True)
class Step:
    """One set of followed IP or EA roots, before the singles weight test."""
    size: int
    full_size: int
    energies: np.ndarray
    projected_residual: np.ndarray
    full_residual: np.ndarray
    active_overlap: np.ndarray      # singular values of q.T @ r1.T
    subspace_overlap: np.ndarray | None  # cosines with previous right span


@dataclass(frozen=True)
class History:
    """Charged domain history, final space and lifted normalized right rows."""
    steps: tuple[Step, ...]
    space: le.LocalSpace
    right: np.ndarray


@dataclass(frozen=True)
class Model:
    """Transformed singles problem with diagnostics for both charged sectors."""
    singles: steom.STEOM
    ip: History
    ea: History
    e_reference: float

    def solve(self, nroots=5, **options):
        """Return a steom.Result. Pass triplet=True or method='ih-fsmr' as needed."""
        return self.singles.solve(nroots, **options)

    def total_energies(self, result):
        """Use the energy of the actual T amplitudes as the reference."""
        return self.e_reference + result.energies

    def densities(self, result, **options):
        return steom.densities(self.singles, result, **options)

    def properties(self, result, **options):
        return steom.properties(self.singles, result, **options)

    def simple_strengths(self, result):
        """CIS-like estimate from normalized singles only."""
        return steom.oscillator_strengths(self.singles._cc, result)


class _Basis:
    """Isometry into IP or EA, optionally intersected with an invariant CVS mask."""

    def __init__(self, space, cc, core):
        self.space = space
        self.size, self.full_size = space.size, space.full_size
        self.source_size = space.full_size
        self.indices = self.cvs = None
        if core is not None:
            from . import cvs
            holes = cvs._holes(le._mask(cc), space.nocc, core)
            # A full space has a canonical representation, even after rotation.
            if space.size == space.full_size:
                self.space = space = le.full_space(cc, 'IP')
            w = (space.occupied[holes]**2).sum(axis=0)
            if np.any((w > 1e-14) & (w < 1 - 1e-14)):
                raise ValueError('CVS needs separate core and valence LMOs or full IP space')
            core_lmo = w > .5
            pairs = core_lmo[:, None] | core_lmo[None, :]
            mask = np.r_[holes, np.repeat(pairs.ravel(), space.ranks.ravel())]
            self.indices = np.flatnonzero(mask)
            self.size = len(self.indices)
            self.cvs = np.zeros(space.full_size)
            self.cvs[cvs.space(cc, core, 'IP').indices] = 1.
            self.full_size = int(self.cvs.sum())

    def expand(self, rows):
        if self.indices is None:
            return self.space.expand(rows)
        z = np.zeros((*np.shape(rows)[:-1], self.space.size))
        z[..., self.indices] = rows
        return self.space.expand(z)

    def compress(self, rows):
        z = self.space.compress(rows)
        return z if self.indices is None else z[..., self.indices]


def _principal(action, diag, basis, q, tol, max_cycle, method, max_memory, indices):
    """Follow the active hole/particle orbital span in the reduced basis."""
    n1, want = q.shape
    guess = np.zeros((want, basis.source_size))
    guess[:, :n1] = q.T
    g = basis.compress(guess)

    def overlap_order(rows):
        return np.argsort(-np.linalg.norm(np.asarray(rows) @ g.T, axis=1), kind='stable')

    def apply(rows):
        return basis.compress(action(basis.expand(np.asarray(rows))))

    if method == 'dense':
        n = basis.size
        if indices is not None:
            indices = np.asarray(indices)
            if (indices.shape != (want,) or indices.dtype.kind not in 'iu'
                    or len(np.unique(indices)) != want or np.min(indices) < 0
                    or np.max(indices) >= n):
                raise ValueError(f'expected {want} distinct zero-based indices below {n}')
        if 8*n*n > max_memory*1e6/8:
            raise MemoryError('use charged_solver="davidson" for this domain')
        mat = np.empty((n, n))
        for i in range(0, n, 8):
            batch = min(8, n-i)
            mat[:, i:i+batch] = apply(np.eye(batch, n, k=i)).T
        energies, vector = eig(mat)
        order = (overlap_order(vector.T)[:want] if indices is None
                 else np.argsort(energies.real, kind='stable')[indices])
        energies, rows = energies[order], vector[:, order].T
    else:
        def pick(w, v, n, envs):
            x = lib.linalg_helper._gen_x0(envs['v'], envs['xs'])
            return lib.linalg_helper._eigs_cmplx2real(w, v, overlap_order(x)[:n], True)

        def precond(r, energy, x):
            d = energy - diag
            d[np.abs(d) < 1e-8] = 1e-8
            return basis.compress(basis.expand(r)/d)

        # Keep the trial subspace below saturation in small domains. PySCF
        # adds six slots per extra root to max_space internally.
        limit = max(2*want, min(30, 2*basis.size//3 - 6*(want-1)))
        _, energies, rows = lib.davidson_nosym1(
            apply, list(g), precond, pick=pick, tol=max(1e-13, 1e-4*tol),
            tol_residual=tol*.25, lindep=1e-24, max_cycle=max_cycle,
            max_space=limit, max_memory=max_memory, nroots=want, verbose=0)
        energies, rows = np.asarray(energies), np.asarray(rows)
    if (len(energies) != want or np.max(np.abs(energies.imag)) > 1e-10
            or np.max(np.abs(rows.imag)) > 1e-8):
        raise RuntimeError('missing or complex charged roots')
    order = np.argsort(energies.real)
    e, rows = energies[order].real, rows[order].real
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    full = basis.expand(rows)
    residual = np.asarray(action(full)) - e[:, None]*full
    if basis.cvs is not None:
        residual *= basis.cvs
    projected = np.linalg.norm(basis.compress(residual), axis=1)
    if not np.all(projected <= max(tol, 1e-10)):
        raise RuntimeError(f'charged-space residuals {projected} exceed tolerance')
    return e, full, residual, projected


def _follow(cc, h, q, sector, tol, max_cycle, core, *, spaces, traces,
            solver, target, add, max_steps, indices):
    provider = eom_rccsd
    if steom._gpu(cc):
        from . import eom_gpu as provider
    eom = (provider.EOMIP if sector == 'IP' else provider.EOMEA)(cc)
    action, diag = eom.gen_matvec(h)
    space = spaces[sector]
    steps, previous = [], None
    for i in range(max_steps+1):
        basis = _Basis(space, cc, core)
        e, x, residual, projected = _principal(
            action, diag, basis, q, tol, max_cycle, solver, cc.max_memory, indices.get(sector))
        full = np.linalg.norm(residual, axis=1)
        r1 = x[:, :len(q)]
        ortho = np.linalg.qr(x.T)[0]
        overlap = None if previous is None else svdvals(previous.T @ ortho)
        steps.append(Step(basis.size, basis.full_size, e.copy(), projected, full,
                          svdvals(q.T @ r1.T), overlap))
        if target is None or np.all(full <= target):
            break
        if i == max_steps:
            raise RuntimeError(f'{sector} residual {full.max():.3g} exceeds target {target:g}')
        larger = space.enlarge(residual, add=add)
        if larger.size <= space.size:
            raise RuntimeError(f'{sector} domain stalled above the residual target')
        space, previous = larger, ortho
    traces[sector] = History(tuple(steps), space, x)
    no, nv = cc.t1.shape
    shape = (len(x), no, no, nv) if sector == 'IP' else (len(x), no, nv, nv)
    return e, r1, x[:, len(q):].reshape(shape), projected


def _spaces(reference, cc, spaces, bt, cutoff, core):
    reconstructed = isinstance(reference, le.BackTransformed)
    if bt:
        if not reconstructed or spaces is not None or cutoff is not None:
            raise ValueError('bt=True requires reconstructed T and full charged spaces')
        spaces = (reference.full_space('IP'), reference.full_space('EA'))
    elif spaces is not None:
        if cutoff is not None:
            raise ValueError('choose explicit spaces or a cutoff')
    elif reconstructed:
        if cutoff is not None:
            raise ValueError('set the PNO cutoff in the ground-state DLPNO calculation')
        spaces = (reference.local_space('IP'), reference.local_space('EA'))
    else:
        cutoff = 1e-7 if cutoff is None else cutoff
        # Preserve core identity for CVS. Users can supply separately localized
        # core and valence groups through explicit spaces.
        rot = np.eye(cc.t1.shape[0]) if core is not None else None
        ip = le.pno_space(cc, 'IP', cutoff=cutoff, rotation=rot)
        spaces = (ip, le.pno_space(cc, 'EA', cutoff=cutoff, rotation=ip.occupied))
    if not isinstance(spaces, (tuple, list)) or len(spaces) != 2:
        raise ValueError('spaces must contain IP and EA domains')
    for s, sec in zip(spaces, ('IP', 'EA')):
        if (not isinstance(s, le.LocalSpace) or s.sector != sec
                or (s.nocc, s.nvir) != cc.t1.shape):
            raise ValueError(f'incompatible {sec} domain')
    return dict(zip(('IP', 'EA'), spaces))


def _validate(nroots, max_cycle, add, max_steps, charged_solver, bt, charged_indices,
              exclusion, average, othresh, vthresh, min_singles, conv_tol, target):
    for n, name in ((nroots, 'nroots'), (max_cycle, 'max_cycle'), (add, 'add')):
        steom._positive(n, name)
    le._integer(max_steps, 'max_steps', 0)
    if charged_solver not in ('dense', 'davidson') or not isinstance(bt, bool):
        raise ValueError('invalid charged solver or bt option')
    if charged_indices is not None:
        if (charged_solver != 'dense' or target is not None or not isinstance(charged_indices, dict)
                or not set(charged_indices) <= {'IP', 'EA'}):
            raise ValueError("charged_indices needs fixed dense spaces and 'IP' or 'EA' keys")
    if exclusion not in ('project', 'omit') or average not in ('singlet', 'both'):
        raise ValueError('invalid root exclusion or CIS averaging option')
    for x, name in ((othresh, 'othresh'), (vthresh, 'vthresh'), (min_singles, 'min_singles')):
        if not np.isfinite(x) or not 0 <= x < 1:
            raise ValueError(f'{name} must be in [0, 1)')
    if not np.isfinite(conv_tol) or conv_tol <= 0:
        raise ValueError('conv_tol must be finite and positive')
    if target is not None and (not np.isfinite(target) or target <= 0):
        raise ValueError('target must be finite and positive')


def prepare(reference, nroots=5, *, spaces=None, bt=False, cutoff=None, target=None,
            add=1, max_steps=10, charged_solver='davidson', charged_indices=None, active=None,
            average='singlet', othresh=1e-3, vthresh=1e-3, min_singles=.8,
            exclusion='project', core=None, conv_tol=1e-8, max_cycle=100, eris=None):
    """Prepare local STEOM from RCCSD or a local_eom.BackTransformed.

    With a converged CCSD object, generate T2-based PNOs (cutoff 1e-7
    unless specified). With a reconstructed reference, reuse the DLPNO
    pair domains or set bt=True for full IP and EA spaces. Pass an explicit
    (IP, EA) pair of LocalSpace objects to define custom domains.

    target requests adaptive residual control on all followed charged
    roots, measured in the full (or CVS) space in hartree. The final
    neutral problem always uses all singles or the selected core singles.
    Active-space options follow steom.prepare. In a fixed dense space
    charged_indices={'EA': [0, 1, 9, 13]} chooses specific energy-ordered
    roots in place of overlap following. The indices are zero-based.
    """
    reconstructed = isinstance(reference, le.BackTransformed)
    cc = reference.cc if reconstructed else reference
    steom._check_cc(cc, fixed_t=reconstructed)
    _validate(nroots, max_cycle, add, max_steps, charged_solver, bt, charged_indices,
              exclusion, average, othresh, vthresh, min_singles, conv_tol, target)
    traces = {}
    domains = _spaces(reference, cc, spaces, bt, cutoff, core)
    solver = partial(_follow, spaces=domains, traces=traces, solver=charged_solver,
                     target=target, add=add, max_steps=max_steps, indices=charged_indices or {})
    run = partial(steom._prepare, cc, nroots, active, average, othresh, vthresh,
                  min_singles, exclusion, core, conv_tol, max_cycle, eris, solver)
    if steom._gpu(cc):
        from .eom_gpu import _on_pool
        run = _on_pool(run)
    model = run()
    energy = reference.e_reference if reconstructed else cc.e_tot
    return Model(model, traces['IP'], traces['EA'], float(energy))
