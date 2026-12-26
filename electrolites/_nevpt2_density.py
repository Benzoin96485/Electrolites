"""Back-transform projected local FIC amplitudes for an unrelaxed density."""

from dataclasses import dataclass, field
from math import comb, prod
from numbers import Real

import numpy as np

from . import nevpt2_density as host
from ._nevpt2_local_density import LocalSectors


@dataclass(frozen=True)
class DensityOptions:
    """Evaluate a spin-resolved one-particle density from retained amplitudes.

    order='full' includes <1|E|1>. The default uses the normalized
    expectation value. normalization='expanded' truncates the denominator
    consistently through second order. order='first' forms only the
    reference and reference/first-order cross terms.
    workspace_mb bounds the estimated extra host storage in decimal MB.
    keep_amplitudes retains the dense raw operator tensors for diagnostics.
    storage='local' contracts spin densities in retained domains without
    a dense amplitude array over all virtual and inactive labels.
    """

    order: str = "full"
    normalization: str = "exact"
    workspace_mb: float = 1024
    keep_amplitudes: bool = False
    storage: str = "dense"

    def __post_init__(self):
        if self.order not in ("first", "full"):
            raise ValueError("density order must be 'first' or 'full'")
        if self.normalization not in ("exact", "expanded"):
            raise ValueError("density normalization must be 'exact' or 'expanded'")
        if self.order == "first" and self.normalization != "exact":
            raise ValueError("expanded normalization requires the full density")
        if not isinstance(self.keep_amplitudes, bool):
            raise ValueError("keep_amplitudes must be boolean")
        if self.storage not in ("local", "dense"):
            raise ValueError("density storage must be 'local' or 'dense'")
        if self.storage == "local" and self.keep_amplitudes:
            raise ValueError("keep_amplitudes requires dense storage")
        if (
            not isinstance(self.workspace_mb, Real)
            or isinstance(self.workspace_mb, bool)
            or not np.isfinite(self.workspace_mb)
            or self.workspace_mb <= 0
        ):
            raise ValueError("density workspace_mb must be positive and finite")


@dataclass(frozen=True)
class DensityPlan:
    """Amplitude tensors, principal host array estimate and budget in bytes.

    The amplitude count covers dense raw operators or local spin tensors,
    according to DensityOptions.storage.
    """

    amplitude_bytes: int
    estimated_bytes: int
    workspace_bytes: int


@dataclass
class LocalDensity(host.Density):
    """Density in the input MO frame, including doubly occupied frozen cores.

    amplitudes, if requested, use localized correlated holes and the input
    active and virtual orbitals. order='first' retains only A, C and D.
    norm_class gives independent spin-string norms for the reconstructed
    classes. norm and reference_weight always refer to all solved classes.
    """

    options: DensityOptions
    plan: DensityPlan
    norm_class: dict[str, float]
    amplitudes: dict[str, np.ndarray] | None = field(repr=False)


def _plan(shapes, nc, n, nv, ne, nmo, budget):
    """Estimate the arrays of the H16 spin-string contraction.

    For each spin sector M raw strings on D determinants give rank at
    most min(M,D). The ladder, SVD and one-body contractions at different
    spin labels reuse work space. Raw spin-free and compressed spin parts
    can coexist. The allocator and vendor LAPACK work arrays are extra.
    """
    sizes = {}
    strings = 0
    raw = sum(prod(s) for s in shapes.values())
    for name, shape in shapes.items():
        if not prod(shape):
            continue
        left, right, _ = host.CLASSES[name]
        for p in (0, 1):
            for q in (0, 1):
                _, holes, parts, act = host._canonical(
                    [
                        (left[0], True, p),
                        (left[1], False, p),
                        (right[0], True, q),
                        (right[1], False, q),
                    ]
                )
                counts = list(ne)
                for _, create, spin in reversed(act):
                    counts[spin] += 1 if create else -1
                    if not 0 <= counts[spin] <= n:
                        break
                else:
                    key = (tuple(k for _, _, k in holes), tuple(k for _, _, k in parts))
                    m = n ** len(act)
                    d = prod(comb(n, k) for k in counts)
                    strings += m * d
                    sizes[key] = sizes.get(key, (0, counts))[0] + m, counts
    compressed = 0
    temporary = 0
    for (holes, parts), (m, counts) in sizes.items():
        d = prod(comb(n, k) for k in counts)
        rank = min(m, d)
        external = nc ** len(holes) * nv ** len(parts)
        compressed += rank * (d + external)
        ladder = max(
            prod(comb(n, j + (s == i) * op) for i, j in enumerate(counts))
            for s in (0, 1)
            for op in (-1, 1)
            if 0 <= counts[s] + op <= n
        )
        temporary = max(
            temporary,
            6 * m * d,
            # At first order only the reference needs a ladder operator.
            4 * n * rank * ladder + 2 * n * rank**2 if "H" in shapes else 4 * n * d,
            4 * external * rank,
        )
    # The inverse active maps of A and C can each have n^6 doubles.
    inverse = 2 * n**6 + 6 * n**4 + 8 * n**2 + 4
    matrix = 12 * nmo**2
    # Four spin copies of each operator tensor, transposed buffers, a
    # projected pair and the original tensor may coexist.
    estimate = 8 * (10 * raw + strings + compressed + temporary + inverse + matrix)
    if estimate > budget:
        raise MemoryError(
            f"local density requires about {estimate / 1e6:.2f} MB, "
            f"budget {budget / 1e6:.2f} MB. Reduce the active or virtual space, "
            "use first order, or raise both workspace_mb and mc.max_memory."
        )
    return DensityPlan(8 * raw, estimate, budget)


_SECTORS = {
    (1, 0): "A",
    (2, 0): "B",
    (0, 1): "C",
    (1, 1): "D",
    (2, 1): "E",
    (0, 2): "F",
    (1, 2): "G",
    (2, 2): "H",
}


class DensityBuilder:
    """One batch root, consuming converged active windows before release."""

    def __init__(self, mc, options):
        if not isinstance(options, DensityOptions):
            raise TypeError("density must be a DensityOptions instance")
        self.mc = mc
        self.options = options
        self.local = None

    def prepare(self, ci, ne, c, s, nv):
        self.ci = ci
        self.ne = ne
        self.n = n = int(self.mc.ncas)
        self.nc = nc = c.shape[1]
        self.nv = nv
        self.core = self.mc.mo_coeff[:, : self.mc.ncore].T @ s @ c
        dims = dict(i=nc, j=nc, t=n, u=n, v=n, a=nv, b=nv)
        shapes = {
            name: tuple(dims[k] for k in axes)
            for name, (_, _, axes) in host.CLASSES.items()
            if self.options.order == "full" or name[0] in "ACD"
        }
        budget = int(min(self.options.workspace_mb, self.mc.max_memory) * 1e6)
        self.classes = {name[0] for name in shapes}
        if self.options.storage == "local":
            self.local = LocalSectors(
                ci,
                n,
                ne,
                nc,
                nv,
                self.mc.mo_coeff.shape[1],
                budget,
                first=self.options.order == "first",
            )
            return
        self.plan = _plan(shapes, nc, n, nv, ne, self.mc.mo_coeff.shape[1], budget)
        self.raw = {name: np.zeros(shape) for name, shape in shapes.items()}

    def reserve(self, equations):
        if self.local is not None:
            self.local.reserve(equations)

    def collect(self, equation, block, window, x):
        """Restore E_pq E_rs coefficients in the localized-correlated frame."""
        model = equation.model
        w = model.inverse if window is None else model.inverse[window]
        u = block.domain.u if model.particles else None
        if self.local is None and model.particles:
            x = x @ u.T if model.particles == 1 else u @ x @ u.T
        # The packed source contains sqrt(multiplicity)/sqrt(p! q!).
        # Its transpose maps one normalized coefficient to each raw
        # operator. Ordered E uses only the direct source for each key.
        z = w.T @ x.reshape(len(x), -1)
        key = block.key
        if not equation.ordered:
            factor = 2 if len(key) == 2 and key[0] != key[1] else 1
            z *= np.sqrt(factor / (max(model.holes, 1) * max(model.particles, 1)))
        if self.local is not None:
            self.local.collect(equation.cls, key, u, z)
            return
        a, n, v = self.raw, self.n, self.nv
        cls = equation.cls
        if cls == "A":
            a["A"][..., key[0]] += z.reshape(n, n, n)
        elif cls == "B":
            i, j = key
            a["B"][:, :, i, j] += z.reshape(n, n)
        elif cls == "C":
            a["C"] += z.T.reshape(v, n, n, n)
        elif cls == "D":
            direct, other = z.reshape(2, n, n, v)
            a["D1"][:, key[0]] += direct.transpose(2, 0, 1)
            a["D2"][:, key[0]] += other.transpose(0, 2, 1)
        elif cls == "E":
            i, j = key
            left, right = z.reshape(2, n, v)
            a["E"][:, i, :, j] += left
            a["E"][:, j, :, i] += right
        elif cls == "F":
            a["F"] += z.reshape(n, n, v, v).transpose(2, 0, 3, 1)
        elif cls == "G":
            left, right = z.reshape(2, n, v, v)
            a["G"][:, key[0]] += left.transpose(1, 2, 0) + right.transpose(2, 1, 0)
        else:
            i, j = key
            left, right = z.reshape(2, v, v)
            a["H"][:, i, :, j] += left
            a["H"][:, j, :, i] += right

    def _first(self, ref, one):
        """<0|E|0> and cross terms only, applying ladders to the CAS bra.

        An inactive hole and a virtual particle can each be removed by a
        one-body operator. A and C require one active creation or removal
        in the bra. D requires only the overlap with the reference. Other
        classes and spin-flip D components cannot connect to the reference.
        """
        nc, n, nv = self.nc, self.n, self.nv
        active, virtual = slice(nc, nc + n), slice(nc + n, None)
        out = host.rdm1s(ref, nc, n, nv)
        for spin in (0, 1):
            a = one.get(((spin,), ()))
            c = one.get(((), (spin,)))
            d = one.get(((spin,), (spin,)))

            def overlap(x, create):
                vec, _ = host._ladder(self.ci[None], n, self.ne, spin, create)
                return x.basis.reshape(len(x.basis), -1) @ vec.reshape(n, -1).T

            if a is not None:
                # Move the active annihilator past the inactive hole.
                z = -a.t @ overlap(a, True)
                out[spin, :nc, active] = z
                out[spin, active, :nc] = z.T
            if c is not None:
                z = c.t @ overlap(c, False)
                out[spin, virtual, active] = z
                out[spin, active, virtual] = z.T
            if d is not None:
                z = d.t @ (d.basis.reshape(len(d.basis), -1) @ self.ci.ravel())
                out[spin, :nc, virtual] = z
                out[spin, virtual, :nc] = z.T
        return out

    def finish(self, result):
        mc, nc, n, nv = self.mc, self.nc, self.n, self.nv
        ref = host._reference(self.ci, self.ne)
        norms = {k: 0.0 for k in sorted(self.classes)}
        if self.local is not None:
            dm, values = self.local.contract()
            self.plan = DensityPlan(
                self.local.amplitude_bytes, self.local.estimate, self.local.budget
            )
            for key, value in values.items():
                norms[_SECTORS[key]] = value
        else:
            one = host.first_order(self.ci, n, self.ne, self.raw)
            for key, part in one.items():
                k = _SECTORS[tuple(map(len, key))]
                norms[k] += host.norm({key: part})
            dm = (
                self._first(ref, one)
                if self.options.order == "first"
                else host.rdm1s({**ref, **one}, nc, n, nv)
            )
        for k, value in norms.items():
            if not np.isclose(value, result.norm_class[k], rtol=2e-8, atol=1e-10):
                raise ArithmeticError(
                    f"local {k} norm disagrees with the reconstructed state "
                    f"({result.norm_class[k]} vs {value})"
                )
        if self.options.order == "full":
            if self.options.normalization == "expanded":
                dm -= result.norm * host.rdm1s(ref, nc, n, nv)
            else:
                dm /= 1.0 + result.norm
        # The complement of C in the original inactive space is frozen.
        # This works even when a selected root reuses a different root's
        # chemical core. No arbitrary frozen-orbital orientation is needed.
        total = mc.mo_coeff.shape[1]
        all_core = int(mc.ncore)
        coeff = np.zeros((total, nc + n + nv))
        coeff[:all_core, :nc] = self.core
        coeff[all_core:, nc:] = np.eye(n + nv)
        out = coeff @ dm @ coeff.T
        out[:, :all_core, :all_core] += np.eye(all_core) - self.core @ self.core.T
        count = np.asarray(self.ne) + all_core
        if (
            not np.isfinite(out).all()
            or not np.allclose(out, out.swapaxes(1, 2), rtol=0, atol=1e-9)
            or not np.allclose(out.trace(axis1=1, axis2=2), count, rtol=0, atol=2e-8)
        ):
            raise ArithmeticError("invalid local one-particle density or spin traces")
        return LocalDensity(
            mc.mol,
            mc.mo_coeff.copy(),
            out,
            result.norm,
            result.e_tot,
            self.options,
            self.plan,
            norms,
            self.raw if self.options.keep_amplitudes else None,
        )
