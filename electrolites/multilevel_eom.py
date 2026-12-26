"""Fragment-dependent local IP/EA-EOM-CCSD spaces on fitted references.

See docs/M5_MULTILEVEL_EOM.md. The default reuses the ground solver's
actual strong pairs and PNOs. Additional occupation thresholds and an
optional HF pair model are separate controls on this EOM calculation.
"""
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from scipy.linalg import block_diag

from . import _local_eom_pno as rp
from . import _local_eom_space as rs
from . import _local_ueom_pno as up
from . import _local_ueom_space as us
from ._local_eom_reference import Diagnostics, projected_reference


def _populations(mol, labels, ovlp, coeff):
    """Signed gross populations, one normalized orbital per column."""
    pop = coeff * (ovlp @ coeff)
    gross = np.zeros((int(labels.max())+1, coeff.shape[1]))
    for k, (_, _, p, q) in zip(labels, mol.aoslice_by_atom()):
        gross[k] += pop[p:q].sum(axis=0)
    norm = gross.sum(axis=0)
    return (gross / np.where(norm > 1e-24, norm, np.nan)).T


@dataclass(frozen=True)
class Koopmans:
    """Sorted charged-state estimates, retained MO indices and populations."""
    energies: np.ndarray
    indices: np.ndarray
    populations: np.ndarray


def koopmans(mf, sector, fragments, *, spin=None):
    """Before choosing levels, inspect orbital energies and fragment character.

    Use a converged canonical RHF or UHF determinant. Energies in Eh have
    the E(N±1)−E(N) sign. Indices include frozen cores and start at zero.
    Exact or near degeneracies require inspecting the whole orbital group.
    """
    from .dlpno.fragments import _partition
    if not mf.converged:
        raise ValueError('converge the SCF calculation first')
    sec = rs._sector(sector)
    labels = _partition(mf.mol.natm, fragments, 'atom')
    occ = rs._array(mf.mo_occ, 'occupations')
    c = rs._array(mf.mo_coeff, 'MOs')
    eps = rs._array(mf.mo_energy, 'MO energies')
    if occ.ndim == 2:
        s = us._spin(spin)
        occ, c, eps = occ[s], c[s], eps[s]
        weight = 1.
    else:
        if spin is not None:
            raise ValueError('spin selection needs an unrestricted reference')
        weight = 2.
    if not np.isin(occ, [0., weight]).all():
        raise ValueError('expected RHF or UHF occupations')
    idx = np.flatnonzero(occ == (weight if sec == 'IP' else 0.))
    energy = -eps if sec == 'IP' else eps
    idx = idx[np.argsort(energy[idx], kind='stable')]
    ovlp = rs._array(mf.get_ovlp(), 'overlap')
    return Koopmans(energy[idx], idx, _populations(mf.mol, labels, ovlp, c[:, idx]))


def _pair(key, n):
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError('use a tuple of two fragment indices')
    return tuple(sorted(_fragment(i, n) for i in key))


def _fragment(i, n):
    i = rs._integer(i, 'fragment index', 0)
    if i >= n:
        raise ValueError(f'fragment index must be less than {n}')
    return i


def _cut(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0:
        raise ValueError('occupation cutoffs must be finite and nonnegative')
    return float(x)


def _thresholds(sector, n, cutoff, cutoffs, hf):
    """Return NaN for the blocks that should use inherited domains."""
    cuts = np.full((n, n), np.nan if cutoff is None else _cut(cutoff))
    if cutoffs is not None:
        if not isinstance(cutoffs, Mapping):
            raise ValueError('cutoffs must be a mapping')
        seen = set()
        for key, value in cutoffs.items():
            i, j = (_pair(key, n) if sector == 'IP' else (_fragment(key, n),)*2)
            if (i, j) in seen:
                raise ValueError('duplicate unordered fragment pair')
            if hf[i, j]:
                raise ValueError('cannot override an excluded HF block')
            cuts[i, j] = cuts[j, i] = _cut(value)
            seen.add((i, j))
    cuts[hf] = np.nan
    return cuts


@dataclass(frozen=True)
class FragmentResiduals:
    """Full-space norms in hartree, normalized by each left or right vector.

    Leading axes are (root, side) where side 0 is right and 1 is left.
    The last two doubles axes hold an upper triangle of fragment labels.
    """
    singles: np.ndarray
    doubles: np.ndarray

    @property
    def full(self):
        """Largest side norm per root, as in solve_local(check_full=True)."""
        return np.sqrt(self.singles**2 + np.sum(self.doubles**2, axis=(2, 3))).max(axis=1)

    @property
    def peak(self):
        """Largest doubles norm over roots and sides for each fragment block."""
        return self.doubles.max(axis=(0, 1))


@dataclass(frozen=True)
class Model:
    """One fixed reference with its zero-based fragment and LMO assignments.

    levels and the two threshold matrices describe the input calculation.
    hf is a separate symmetric mask at fragment granularity. Diagnostics
    are available only after an explicit constrained reference solve.
    """
    reference: rp.BackTransformed | up.BackTransformed
    atom_fragment: np.ndarray
    lmo_fragments: np.ndarray
    populations: np.ndarray
    levels: np.ndarray
    pair_cutoffs: np.ndarray
    pno_cutoffs: np.ndarray
    hf: np.ndarray
    diagnostics: Diagnostics | None

    @property
    def unrestricted(self):
        return isinstance(self.reference, up.BackTransformed)

    def problem(self, sector, *, backend='cpu', tile=32):
        """Build an RI problem. backend controls the projected actions."""
        from . import local_eom_ri, local_ueom_ri
        module = local_ueom_ri if self.unrestricted else local_eom_ri
        return module.Problem(self.reference, sector, backend=backend, tile=tile)

    def _indices(self, space):
        """Ordered spatial hole labels of the reduced doubles blocks."""
        ip = space.sector == 'IP'
        if self.unrestricted:
            s = us._spin(space.spin)
            n, m = space.nocc[s], space.nocc[1-s]
            if ip:
                yield from ((i, j) for i, j, same in us._indices(n, m))
            else:
                yield from ((i, i) for count in (n, m) for i in range(count))
        else:
            n = space.nocc
            for i in range(n):
                yield from ((i, j) for j in (range(n) if ip else (i,)))

    def local_space(self, sector, *, spin=None, cutoff=None, cutoffs=None,
                    density='mp2', min_rank=1):
        """Inherit the ground domains or rebuild specified doubles blocks.

        IP override keys are unordered fragment pairs, EA keys are fragment
        indices. A scalar cutoff supplies the default for unspecified blocks.
        Zero keeps the complete virtual manifold of each affected block.
        Excluded HF labels always remain empty. Use density='mp2' for full
        RI-MP2 particle densities, or 'reference' for the frozen T2.
        """
        sec = rs._sector(sector)
        ref = self.reference
        if self.unrestricted:
            space = ref.local_space(spin, sector=sec)
            nv = min(space.nvir)
        else:
            if spin is not None:
                raise ValueError('spin selection needs an unrestricted reference')
            space = ref.local_space(sec)
            nv = space.nvir
        if density not in ('mp2', 'reference'):
            raise ValueError("density must be 'mp2' or 'reference'")
        min_rank = rs._integer(min_rank, 'min_rank', 0)
        if min_rank > nv:
            raise ValueError('min_rank exceeds the virtual dimension')
        cuts = _thresholds(sec, len(self.levels), cutoff, cutoffs, self.hf)
        f = self.lmo_fragments
        targets = np.array([cuts[f[i], f[j]] for i, j in self._indices(space)])
        if np.isnan(targets).all():
            return space

        def threshold(i, j):
            x = cuts[f[i], f[j]]
            return 0. if np.isnan(x) else x

        if not np.any(targets > 0.):
            # Complete virtual frames require neither density nor RI setup.
            new = (ref.full_space(spin, sector=sec) if self.unrestricted
                   else ref.full_space(sec))
        else:
            cc = ref.cc
            t2 = cc.t2
            if density == 'mp2':
                eris = up._ov_eris(cc) if self.unrestricted else rp._reference_eris(cc)
                t2 = copy(cc).init_amps(eris)[2]
            if self.unrestricted:
                new = us._density_space(t2, spin, sec, ref.occupied, space.nvir,
                                        threshold, min_rank)
            else:
                new = rs._density_space(t2, sec, ref.occupied, threshold, min_rank)
        blocks = tuple(p if np.isnan(t) else q
                       for t, p, q in zip(targets, space.blocks, new.blocks))
        return replace(space, blocks=blocks)

    def dimensions(self, space):
        """Count retained doubles by unordered hole fragments (EA on diagonal)."""
        u = self.reference.occupied
        if self.unrestricted != hasattr(space, 'spin') or any(
                x.shape != y.shape or not np.allclose(x, y, atol=1e-10, rtol=0.)
                for x, y in (zip(u, space.occupied) if self.unrestricted
                             else [(u, space.occupied)])):
            raise ValueError('fragment counts require the same localized occupied basis')
        count = np.zeros_like(self.hf, dtype=int)
        f = self.lmo_fragments
        for (i, j), k in zip(self._indices(space), np.diff(space._offset)):
            a, b = sorted((f[i], f[j]))
            count[a, b] += k
        return count

    def _check_roots(self, problem, roots):
        if (getattr(problem, 'cc', None) is not self.reference.cc
                or type(roots) is not getattr(problem, '_roots', None)
                or roots.space.sector != problem.sector
                or roots.active_mo.shape != problem.active_mo.shape
                or not np.allclose(roots.active_mo, problem.active_mo, atol=1e-10, rtol=0.)
                or abs(roots.e_reference-problem.e_reference) > 1e-10):
            raise ValueError('expected reduced roots from the same fragment RI problem')
        if (self.dimensions(roots.space)[self.hf] != 0).any():
            raise ValueError('the input space violates a fragment HF exclusion')
        problem.prepare(roots.space)

    def residuals(self, problem, roots):
        """Resolve both full residuals by hole labels without full-size rows."""
        from . import _local_eom_ri_residual as rhf
        from . import _local_ueom_ri_residual as uhf
        self._check_roots(problem, roots)
        space = roots.space
        h = problem._dressed(space)
        f = self.lmo_fragments
        one = np.zeros((len(roots.energies), 2))
        two = np.zeros((*one.shape, *self.hf.shape))

        def blocks(stream):
            if self.unrestricted:
                for k, ((i, j), z) in enumerate(zip(self._indices(space), stream)):
                    yield i, j, uhf._packed(space, k, z)
            else:
                for j, (z, _) in enumerate(stream):
                    if space.sector == 'IP':
                        for i in range(space.nocc):
                            yield i, j, z[:, i]
                    else:
                        yield j, j, z.reshape(len(z), -1)

        parts = uhf._parts if self.unrestricted else rhf._parts
        for side, vectors in enumerate((roots.right, roots.left)):
            norm = np.linalg.norm(vectors, axis=1)
            first, stream = parts(h, problem._op, space, vectors, roots.energies, bool(side))
            one[:, side] = np.linalg.norm(first, axis=1)/norm
            for i, j, z in blocks(stream):
                a, b = sorted((f[i], f[j]))
                two[:, side, a, b] += np.sum(z*z, axis=1)
            two[:, side] /= norm[:, None, None]**2
        return FragmentResiduals(one, np.sqrt(two))

    def enlarge(self, problem, roots, *, add=1, labels=None):
        """Use residual directions in selected fragments and preserve HF blocks.

        Supply IP fragment pairs or EA fragment indices. The default
        updates every allowed domain. Solve again and track the roots.
        """
        self._check_roots(problem, roots)
        space = roots.space
        add = rs._integer(add, 'add')
        selected = ~self.hf
        if labels is not None:
            selected[:] = False
            for key in labels:
                n = len(self.levels)
                i, j = (_pair(key, n) if space.sector == 'IP' else (_fragment(key, n),)*2)
                if selected[i, j] or self.hf[i, j]:
                    raise ValueError('duplicate or excluded fragment label')
                selected[i, j] = selected[j, i] = True
        _, updated = problem._assess(problem._dressed(space), problem._op, roots, add)
        f = self.lmo_fragments
        blocks = tuple(y if selected[f[i], f[j]] else x for (i, j), x, y
                       in zip(self._indices(space), space.blocks, updated.blocks))
        return replace(space, blocks=blocks)

    def character(self, roots):
        """Signed fragment Mulliken populations of normalized right 1h/1p parts.

        A root with zero singles norm has undefined character (NaN). These
        populations diagnose orbital character only.
        """
        cc, space = self.reference.cc, roots.space
        if self.unrestricted != hasattr(space, 'spin'):
            raise ValueError('roots have incompatible spin structure')
        masks = cc.get_frozen_mask()
        if self.unrestricted:
            s = us._spin(space.spin)
            c = [m[:, k] for m, k in zip(cc.mo_coeff, masks)]
            active = block_diag(*c)
            mo, n = c[s], cc.nocc[s]
        else:
            active = mo = cc.mo_coeff[:, masks]
            n = cc.nocc
        if (active.shape != roots.active_mo.shape
                or not np.allclose(active, roots.active_mo, atol=1e-10, rtol=0.)):
            raise ValueError('roots have a different active MO basis')
        sl = slice(0, space._offset[0])
        if self.unrestricted and hasattr(roots, 'right_residual'):
            sl = space._selected()[0]
        c = mo[:, :n] if space.sector == 'IP' else mo[:, n:]
        a = c @ roots.right[:, sl].T
        return _populations(cc.mol, self.atom_fragment, cc._scf.get_ovlp(), a)


def from_dlpno(solver, *, missing='mp2', hf_pairs=(), tol=1e-9, max_cycle=100):
    """Use a completed, fragmented RHF or QRO/ROHF DLPNO-CCSD calculation.

    If hf_pairs is nonempty, zero T for those unordered fragment pairs
    and re-solve the other strong T equations in the retained frames.
    This explicit model also excludes the corresponding EOM doubles.
    A normal multilevel reference is never iterated again by default.
    """
    from .dlpno.ref_uhf import RefUDLPNO
    s = getattr(solver, 'solver', solver)
    plan = getattr(s, 'fragment_plan', None)
    if plan is None:
        raise ValueError('a ground calculation with fragments is required')
    rp._validate_fragments(s)
    if 'hf' in plan.levels:
        raise ValueError('set HF exclusions through hf_pairs on a CCSD reference')
    hf = np.zeros_like(plan.levels, dtype=bool)
    for key in hf_pairs:
        i, j = _pair(key, plan.nfrag)
        if hf[i, j]:
            raise ValueError('duplicate unordered HF fragment pair')
        hf[i, j] = hf[j, i] = True
    module = up if isinstance(s, RefUDLPNO) else rp
    ref = module.back_transform(s, missing=missing)
    f = plan.lmo_fragments.copy()
    diagnostics = None
    if hf.any():
        blocked = hf[f[:, None], f[None, :]]
        if not blocked.any():
            raise ValueError('the requested HF exclusions contain no occupied pair')
        ref, diagnostics = projected_reference(ref, blocked, tol=tol, max_cycle=max_cycle)

    def matrix(name):
        return np.array([[plan.options[k][name] for k in row] for row in plan.levels])

    return Model(ref, plan.atom_fragment.copy(), f, plan.populations.copy(),
                 plan.levels.copy(), matrix('T_CUT_PAIRS'), matrix('T_CUT_PNO'),
                 hf, diagnostics)
