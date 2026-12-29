"""Spin-free active channels and the projected Dyall equations.

For each class take one model with distinct external indices. Resolve
permutation symmetry *before* diagonalizing the metric and H_act. Then
a change of local orbital basis acts only on external indices, and the
same active channels can be used for every pair, including i=i or a=a.
"""

from dataclasses import dataclass

import numpy as np

from . import caspt2_gpu as cas
from ._nevpt2_denominators import check_diagonal
from ._nevpt2_diis import solve_diis
from .fic_nevpt2_gpu import _dyall_terms


@dataclass
class Channels:
    shifts: np.ndarray
    project: np.ndarray
    parity: np.ndarray
    holes: int
    particles: int
    # Rows of W^T for back-transforming solved amplitudes. Retained only
    # when this class contributes to a requested one-particle density.
    inverse: np.ndarray | None = None

    def by_energy(self, split=False):
        """Group the two exchange parities of a Koopmans root.

        Exactly degenerate roots share a density by default. The optional
        per-root mode first aligns opposite exchange parities, since their
        eigenvectors can differ by any rotation within a degenerate group.
        """
        order = np.argsort(self.shifts)
        for k in np.split(order, np.where(np.diff(self.shifts[order]) > 1e-9)[0] + 1):
            if not len(k):
                continue
            group = Channels(
                self.shifts[k],
                self.project[k],
                self.parity[k],
                self.holes,
                self.particles,
                None if self.inverse is None else self.inverse[k],
            )
            if split and len(k) > 1 and np.all(group.parity == group.parity[0]):
                # The cutoff on the raw metric can retain only the larger
                # exchange eigenvalue of a very weak removal mode.
                for i in k:
                    yield Channels(
                        self.shifts[i : i + 1],
                        self.project[i : i + 1],
                        self.parity[i : i + 1],
                        self.holes,
                        self.particles,
                        None if self.inverse is None else self.inverse[i : i + 1],
                    )
            elif split and len(k) > 2:
                yield from group._roots()
            else:
                yield group

    def _roots(self):
        """Pair G removal eigenvectors by the two equal-index model blocks.

        The overlap has diagonal and exchange weights 2 and -1, so the
        negative-parity projection is sqrt(3) times the positive one on
        the first block. Solve the orthogonal Procrustes problem on that
        block. A single overlap column is insufficient in a degenerate
        space. Preserve distinct eigenvalues when they can be resolved.
        """
        pos = self.parity > 0
        p, q = self.project[pos], self.project[~pos]
        n = p.shape[1] // 2
        if len(p) != len(q):
            raise ValueError(
                "per-root G requires matching exchange parities, reduce thresh"
            )
        u, _, vh = np.linalg.svd(p[:, :n] @ q[:, :n].T)
        rotation = u @ vh
        q = rotation @ q
        if self.inverse is not None:
            pw = self.inverse[pos]
            qw = rotation @ self.inverse[~pos]
        if not np.allclose(q[:, :n], np.sqrt(3.0) * p[:, :n], rtol=1e-8, atol=1e-10):
            raise ValueError("inconsistent G exchange projections")
        op = (rotation * self.shifts[~pos]) @ rotation.T
        if np.max(abs(op - np.diag(self.shifts[pos]))) > 1e-9:
            raise ValueError("inconsistent G exchange energies")
        for i, energy in enumerate(self.shifts[pos]):
            yield Channels(
                np.array([energy, op[i, i]]),
                np.stack([p[i], q[i]]),
                np.array([1, -1]),
                self.holes,
                self.particles,
                None if self.inverse is None else np.stack([pw[i], qw[i]]),
            )


def channels(cls, strings, h, g, e_act, thresh, backend, *, inverse=False):
    """Active energies relative to the reference and the map W^T S.

    S and B are evaluated on a tiny model with at most two holes and
    two particles using the same active strings as FIC-NEVPT2.
    """
    nc, nv = cas._MODEL[cls]
    n = len(h)
    xp = cas.cp if backend == "gpu" else np
    data = cas._model_data(cls, n, strings, h_act=h, g_act=g, eh=e_act, xp=xp)
    s, b = cas._model_blocks(cls, data, _dyall_terms, e_act)
    pair = cas._subcases(cls, n, nc, nv)[0]
    ix = [(p, idx[:, 0]) for p, idx, _, _ in pair.groups]

    def matrix(blocks):
        if cls in "AC":
            # Each of the two n^3-index classes has a single raw pattern.
            # Its indices already occur in the model's native order.
            p, i = ix[0]
            x = blocks[p, p]
            if not np.array_equal(i, np.arange(len(x))):
                raise ValueError("unexpected active triple ordering")
        else:
            x = np.block([[blocks[p, q][np.ix_(i, j)] for q, j in ix] for p, i in ix])
        return 0.5 * (x + x.T)

    s, b = matrix(s), matrix(b)
    # B/F exchange two active labels. In E/G/H exchange permutes the
    # two raw operator groups instead. H has equal hole and particle parity.
    projectors = [(1, None)]
    if max(nc, nv) == 2:
        eye = np.eye(len(s))
        perm = (
            np.arange(n * n).reshape(n, n).T.ravel()
            if cls in "BF"
            else np.roll(np.arange(len(s)), len(s) // 2)
        )
        i = np.arange(len(s))
        projectors = []
        for sign in (1, -1):
            k = i[i <= perm] if sign == 1 else i[i < perm]
            x = eye[:, k] + sign * eye[:, perm[k]]
            projectors.append((sign, x / np.linalg.norm(x, axis=0)))
    energies, maps, parity, transforms = [], [], [], []
    for sign, p in projectors:
        w, u = np.linalg.eigh(s if p is None else p.T @ s @ p)
        keep = w > thresh
        u = u[:, keep] if p is None else p @ u[:, keep]
        root = np.sqrt(w[keep])
        t = u / root
        e, v = np.linalg.eigh(t.T @ b @ t)
        if cls == "H":
            # H acts as the identity on the active state. Remove cancellation
            # noise in <H_act> - E_act before looking for a real pole.
            if not np.allclose(e, 0, atol=1e-10, rtol=0):
                raise ArithmeticError("nonzero active contribution in class H")
            e.fill(0)
        energies.append(e)
        # In an unsplit metric eigenspace S U = U w. This also avoids a
        # product of two large dense matrices for each of A and C.
        w = (t @ v).T if inverse or p is not None else None
        maps.append(v.T @ (root[:, None] * u.T) if p is None else w @ s)
        if inverse:
            transforms.append(w)
        parity.extend([sign] * len(e))
    # For ordered external indices the normalization includes 1/sqrt(p! q!).
    # On a diagonal the raw positive-parity function has sqrt(2) times
    # its distinct-index norm, cancelling that factor on the repeated axis.
    scale = np.sqrt(max(nc, 1) * max(nv, 1))
    return Channels(
        np.concatenate(energies),
        np.vstack(maps) / scale,
        np.asarray(parity),
        nc,
        nv,
        np.vstack(transforms) if inverse else None,
    )


def _weight(key):
    """Multiplicity of the ordered tuples represented by this key."""
    return 2 if len(key) == 2 and key[0] != key[1] else 1


def _project(x, u, degree):
    if degree == 0:
        return x
    if degree == 1:
        return x @ u
    return u.T @ x @ u


@dataclass
class Block:
    key: tuple
    domain: object
    rhs: np.ndarray
    diag: np.ndarray
    contraction: np.ndarray | None = None

    @property
    def left(self):
        return self.rhs if self.contraction is None else self.contraction

    def density(self):
        """Two-particle density in orthonormal exchange channels."""
        t = self.rhs / self.diag
        return 2.0 * np.einsum("rab,rcb->ac", t, t)

    def energy(self):
        return -float((self.rhs.ravel() / self.diag.ravel()) @ self.left.ravel())

    def sc_energy(self, *others):
        """One contracted state per ordered external tuple.

        In G a state spans every electron-removal root, even though the
        iterative equations will use distinct PNOs for different roots.
        Keep the common PAO basis until after this estimate.
        """
        w = self.rhs**2
        norm = w.sum(axis=0)
        den = (w * self.diag).sum(axis=0)
        for block in others:
            w = block.rhs**2
            norm += w.sum(axis=0)
            den += (w * block.diag).sum(axis=0)
        num = norm**2
        return -float(
            np.divide(num, den, out=np.zeros_like(num), where=den > 0.0).sum()
        )


class Equation:
    """One class in a direct sum of local spaces, packed unless ordered E."""

    def __init__(self, cls, model, fc, *, root=None):
        self.cls = cls
        self.model = model
        self.fc = fc
        self.root = root
        self.allow_negative = False
        self.imag_shift = 0.0
        self.blocks = {}
        self.correction = 0.0
        self.screened = 0.0
        self.ranks = {}
        self.links = 0
        self.screened_links = 0
        self.dropped_norm = 0.0
        self.ordered = False
        self.amplitude_norm = 0.0
        self.diis_reports = {}
        self.initial = None

    def order_e(self):
        """Use directed (i a | j t) sources and the full exchange contraction.

        E has two equivalent copies of the active one-hole metric. The
        diagonal and exchange pieces must have relative weights 2 and -1.
        An aggressive active-metric threshold may remove just one parity,
        in which case this change of variables would be invalid.
        """
        a, b = np.split(self.model.project, 2, axis=1)
        if self.cls != "E" or not np.allclose(
            a.T @ b, -0.5 * b.T @ b, rtol=1e-9, atol=1e-11
        ):
            raise ValueError(
                "ordered E requires matching exchange parities, reduce thresh"
            )
        self.ordered = True
        self.direct = np.sqrt(2.0) * b

    def ordered_trial(self, key, domain, direct, reverse=None, bound=False):
        v = (abs(self.direct) if bound else self.direct) @ direct
        block = self._block(key, domain, v)
        if reverse is not None:
            block.contraction = v - 0.5 * (self.direct @ reverse)
        return block

    def _block(self, key, domain, rhs):
        e = self.model.shifts - sum(self.fc[k, k] for k in key)
        q = self.model.particles
        d = e
        if q == 1:
            d = e[:, None] + domain.eps
        if q == 2:
            if self.cls == "H":
                # Keep the same summation order as in the tiled spin sum.
                x, y = (domain.eps - self.fc[k, k] for k in key)
                d = np.broadcast_to(x[:, None] + y, rhs.shape).copy()
            else:
                d = e[:, None, None] + domain.eps[:, None] + domain.eps
        # Exchange-odd channels with identical indices vanish. Padding
        # must not introduce a false pole. Never lower a positive padding
        # energy: roundoff can access these directions in the coupled
        # iteration, where the inactive Fock off-diagonals remain.
        odd = np.flatnonzero(self.model.parity < 0)
        if not self.ordered and len(key) == 2 and key[0] == key[1]:
            for channel in odd:
                if q:
                    np.maximum(d[channel], 1.0, out=d[channel])
                else:
                    d[channel] = max(d[channel], 1.0)
            rhs[odd] = 0.0
        elif q == 2:
            rows = odd[:, None]
            a = np.arange(domain.size)
            d[rows, a, a] = np.maximum(d[rows, a, a], 1.0)
            rhs[rows, a, a] = 0.0
        check_diagonal(
            self.cls,
            key,
            d,
            root=self.root,
            allow_negative=self.allow_negative,
            imag_shift=self.imag_shift,
        )
        return Block(key, domain, rhs, d)

    def trial(self, key, domain, raw, bound=False):
        """Map the coefficients of H|0> into normalized active channels."""
        q = self.model.particles
        shape = (domain.size,) * q if q else ()
        transform = abs(self.model.project) if bound else self.model.project
        b = transform @ raw.reshape(transform.shape[1], -1)
        b = b.reshape((len(b),) + shape) * np.sqrt(_weight(key))
        if len(key) == 2 and key[0] == key[1]:
            b[self.model.parity < 0] = 0.0
        return self._block(key, domain, b)

    def keep(self, trial, domain=None):
        """Assemble the projected source. Record the semicanonical tail."""
        key = trial.key
        block = trial
        if domain is not None and domain is not trial.domain:
            u = trial.domain.u.T @ domain.u
            b = _project(trial.rhs, u, self.model.particles)
            block = self._block(key, domain, b)
            if trial.contraction is not None:
                block.contraction = trial.contraction @ u
            # Project both the exchange integrals and the PAO amplitudes.
            # Rebuilding a diagonal solution after projection changes the
            # tail because projection and taking the inverse do not commute.
            t = _project(-trial.rhs / trial.diag, u, self.model.particles)
            self.correction += trial.energy() - float(np.vdot(block.left, t))
            if self.initial is not None and block.rhs.size:
                self.initial[key] = t
        if trial.domain is not None:
            self.ranks[key] = (trial.domain.size, block.domain.size)
        if block.rhs.size:
            self.blocks[key] = block

    def _pair_diis(self, rhs, sections, options):
        """Restore the direct-pair residual metric inside the extrapolation.

        The positive and negative channels are symmetric and antisymmetric
        in the two external particles. The negative channel carries the
        square root of the triplet multiplicity. For H each off-diagonal
        hole pair also carries the square root of two.
        """
        if self.cls not in ("G", "H"):
            return None, None
        parity = self.model.parity
        metric = None
        if options.pair_metric and options.max_diis > 1:
            metric = np.empty_like(rhs)
            factor = np.where(parity > 0, 1.0, 1 / 3)
            for key, block in self.blocks.items():
                view = metric[sections[key]].reshape(block.rhs.shape)
                view[:] = factor[:, None, None] / _weight(key)
        if self.cls != "H":
            return metric, None

        def h_max(r):
            root = np.where(parity > 0, 1.0, 1 / np.sqrt(3))
            largest = 0.0
            for key, block in self.blocks.items():
                a = r[sections[key]].reshape(len(root), -1)
                direct = (root[:, None] * a).sum(axis=0)
                largest = max(largest, np.max(abs(direct)) / np.sqrt(_weight(key)))
            return float(largest)

        return metric, h_max

    def _links(self, cutoff):
        """Neighbors sharing a hole in the retained graph, with exchange parity.

        The norm of each overlap projection is at most one. Absolute
        row and column sums of the dropped coefficients therefore bound
        the spectral norm of the omitted operator, including pair weights.
        """
        partners = {}

        def insert(ix):
            for axis, k in enumerate(ix):
                fixed = ix[:axis] + ix[axis + 1 :]
                partners.setdefault((axis, fixed), []).append(k)

        for key in self.blocks:
            insert(key)
            if not self.ordered and len(key) == 2 and key[0] != key[1]:
                insert(key[::-1])
        rows = dict.fromkeys(self.blocks, 0.0)
        cols = rows.copy()
        dropped = 0
        links = []
        for key in self.blocks:
            for axis, i in enumerate(key):
                fixed = key[:axis] + key[axis + 1 :]
                for k in partners[axis, fixed]:
                    f = self.fc[i, k]
                    if i == k or f == 0:
                        continue
                    ix = key[:axis] + (k,) + key[axis + 1 :]
                    other = ix if self.ordered else tuple(sorted(ix))
                    factor = (
                        -f
                        if self.ordered
                        else -f * np.sqrt(_weight(key) / _weight(other))
                    )
                    if abs(f) < cutoff:
                        dropped += 1
                        rows[key] += abs(factor)
                        cols[other] += abs(factor)
                        continue
                    links.append((key, other, factor, ix != other))
        self.links = len(links)
        self.screened_links = dropped
        self.dropped_norm = float(np.sqrt(max(rows.values()) * max(cols.values())))
        return links

    def _windows(self, diis):
        """Group active eigenchannels without cutting through a degeneracy."""
        if diis is None or diis.active_batch is None or self.cls not in "ABDE":
            return (None,)
        batch = int(diis.active_batch)
        e = self.model.shifts
        order = np.argsort(e, kind="stable")
        edges = np.flatnonzero(np.diff(e[order]) > 1e-9) + 1
        if batch > len(edges):
            return (None,)
        return tuple(np.split(order, edges[batch - 1 :: batch]))

    def solve(
        self,
        tol,
        max_cycle,
        t_cut_fock=0.0,
        *,
        projector=None,
        diis=None,
        group=0,
        groups=1,
        amplitudes=None,
    ):
        """Preconditioned CG or DIIS from the semicanonical solution.

        The projected equation is A t = -v. Overlaps S_ij,kl = U_ij^T U_kl
        are made on demand by default. An optional batched projector may
        cache a bounded subset of overlaps on the retained link graph.
        """
        self.diis_reports = {}
        self.amplitude_norm = 0.0
        if not self.blocks:
            return 0.0, 0, 0.0, 0.0
        links = self._links(t_cut_fock)
        windows = self._windows(diis)
        n = len(windows)
        energy = residual = norm2 = 0.0
        steps = 0
        for i, window in enumerate(windows):
            e, count, r, w = self._solve_window(
                tol if n == 1 else tol / np.sqrt(n),
                max_cycle,
                links,
                projector,
                diis,
                group * n + i,
                groups * n,
                window,
                amplitudes,
            )
            if n == 1:
                return e, count, r, w
            energy += e
            steps = max(steps, count)
            residual = float(np.hypot(residual, r))
            norm2 += w
        return energy, steps, residual, norm2

    def _solve_window(
        self, tol, max_cycle, links, projector, diis, group, groups, window, amplitudes
    ):
        # Every retained link acts independently on each active eigenspace.
        # Contiguous windows are views. Gather only the current window for
        # interleaved parities. The screened graph and tails are shared.
        blocks = self.blocks
        parity = self.model.parity
        channels = ()
        if window is not None:
            channels = tuple(map(int, window))
            if np.all(np.diff(window) == 1):
                window = slice(window[0], window[-1] + 1)
            parity = parity[window]
            blocks = {
                k: Block(
                    k,
                    b.domain,
                    b.rhs[window],
                    b.diag[window],
                    b.contraction[window] if b.contraction is not None else None,
                )
                for k, b in self.blocks.items()
            }
        sections, offset = {}, 0
        for key, block in blocks.items():
            sections[key] = slice(offset, offset + block.rhs.size)
            offset += block.rhs.size
        rhs = np.concatenate([block.rhs.ravel() for block in blocks.values()])
        diag = np.concatenate([block.diag.ravel() for block in blocks.values()])
        q = self.model.particles
        signs = parity.reshape((-1,) + (1,) * q)

        def on_demand(x):
            y = diag * x
            for key, other, f, exchange in links:
                a, b = blocks[key], blocks[other]
                z = x[sections[other]].reshape(b.rhs.shape)
                if q and a.domain is not b.domain:
                    z = _project(z, b.domain.u.T @ a.domain.u, q)
                if exchange:
                    z = signs * z
                y[sections[key]] += f * z.ravel()
            return y

        apply = (
            on_demand
            if projector is None
            else projector.prepare(self, sections, links, diag)
        )

        def finish(x, r, cycle, norm):
            norm2 = float(x @ x)
            self.amplitude_norm = np.hypot(self.amplitude_norm, np.sqrt(norm2))
            if amplitudes is not None:
                for key, block in blocks.items():
                    amplitudes(
                        self, block, window, x[sections[key]].reshape(block.rhs.shape)
                    )
            if not self.ordered:
                return float(x @ (rhs - r)), cycle, norm, norm2
            # A missing reverse amplitude contributes zero to the
            # norm but its integral remains in the energy functional.
            energy = 0.0
            for key, block in blocks.items():
                t = x[sections[key]]
                energy += float(t @ block.left.ravel())
                if key[::-1] in sections:
                    other = blocks[key[::-1]]
                    y = x[sections[key[::-1]]]
                    if other.domain is not block.domain:
                        overlap = other.domain.u.T @ block.domain.u
                        y = (y.reshape(other.rhs.shape) @ overlap).ravel()
                    norm2 -= 0.5 * float(t @ y)
            return energy, cycle, norm, norm2

        if diis is not None:
            initial = None
            if diis.projected_start and self.initial:
                initial = -rhs / diag
                for key, t in self.initial.items():
                    initial[sections[key]] = (
                        t if window is None else t[window]
                    ).ravel()
            left = None
            if self.ordered:
                left = np.concatenate([b.left.ravel() for b in blocks.values()])
            metric, h_max = self._pair_diis(rhs, sections, diis)
            label = f"class {self.cls}" + (f"[{group}]" if groups > 1 else "")
            x, r, report = solve_diis(
                apply,
                rhs,
                diag,
                diis,
                tol,
                max_cycle,
                label,
                initial=initial,
                left=left,
                groups=groups,
                metric=metric,
                h_max=h_max,
                channels=channels,
            )
            self.diis_reports[group] = report
            last = report.trace[-1]
            return finish(x, r, last.iteration, last.residual)

        x = -rhs / diag
        r = -rhs - apply(x)
        p = r / diag
        rz = r @ p
        for cycle in range(max_cycle + 1):
            if np.linalg.norm(r) <= tol:
                # Re-evaluate the true residual and the stationary functional.
                r = -rhs - apply(x)
                norm = float(np.linalg.norm(r))
                if norm <= tol:
                    return finish(x, r, cycle, norm)
                p = r / diag
                rz = r @ p
            if cycle == max_cycle:
                break
            ap = apply(p)
            curvature = p @ ap
            if not curvature > 0:
                raise ValueError(f"nonpositive Dyall curvature in class {self.cls}")
            alpha = rz / curvature
            x += alpha * p
            r -= alpha * ap
            z = r / diag
            next_rz = r @ z
            p = z + (next_rz / rz) * p
            rz = next_rz
        raise RuntimeError(
            f"class {self.cls} failed to converge after {max_cycle} iterations "
            f"(residual {np.linalg.norm(r):.2e})"
        )
