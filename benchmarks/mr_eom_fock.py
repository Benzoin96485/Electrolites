"""Check the H5 SXD residual independently on all 1,024 Fock states.

Run "python benchmarks/mr_eom_fock.py". Only the T|Td input coefficients
and trial SXD amplitudes are shared with the solver. No rank truncation,
exterior powers, RDM contraction tables or KM transforms are used in the
Fock-space evaluation of the residual.
"""

from collections import defaultdict
from functools import lru_cache
import json

import numpy as np
from scipy import sparse

from electrolites import mr_eom as theory
from electrolites._mr_eom_steps import Transform
from electrolites._mr_eom_algebra import Algebra

if __package__:
    from .mr_eom import DATA, reference
else:
    from mr_eom import DATA, reference


def _ladder(p):
    col = np.arange(1 << 10)
    col = col[(col & (1 << p)) != 0]
    sign = [(-1) ** int(i & ((1 << p) - 1)).bit_count() for i in col]
    return sparse.csr_matrix((sign, (col ^ (1 << p), col)), shape=(1024, 1024))


def _parity(seq):
    inversions = sum(p > q for i, p in enumerate(seq) for q in seq[i + 1 :])
    return (-1) ** inversions


class _Fock:
    """Explicit H5 spin-orbital matrices on every particle sector."""

    def __init__(self, constant, one, two):
        self.a = a = [_ladder(i) for i in range(10)]
        self.ref = [0b00011_00111, 0b00111_00011]
        spin = {
            (p, i): a[p].T @ a[i] + a[p + 5].T @ a[i + 5] for p, i in np.ndindex(5, 5)
        }
        h = sparse.eye(1024, format="csr") * constant
        for p, i in np.ndindex(5, 5):
            h += one[p, i] * spin[p, i]
        for p, q, i, j in np.ndindex(5, 5, 5, 5):
            product = spin[p, i] @ spin[q, j]
            if i == q:
                product -= spin[p, j]
            h += 0.5 * two[p, q, i, j] * product
        self.h = h

    def _expect(self, mat):
        return np.mean(mat.diagonal()[self.ref])

    @lru_cache(maxsize=512)
    def _normal(self, left, right):
        # Products are already in vacuum normal order. In this particular
        # reference any simultaneous contraction of two active pairs vanishes.
        # Remove the one-pair moments against the remaining normal product.
        mat = sparse.eye(1024, format="csr")
        for p in left:
            mat = mat @ self.a[p].T
        for p in right:
            mat = mat @ self.a[p]
        for p in (2, 7):
            if p in left and p in right:
                i, j = left.index(p), right.index(p)
                phase = (-1) ** (len(left) - i - 1 + j)
                sub = self._normal(left[:i] + left[i + 1 :], right[:j] + right[j + 1 :])
                mat = mat - 0.5 * phase * sub
        return mat

    def _powers(self, amp):
        """Enumerate spin words for {Y} and {Y^2}, with no internal joins."""
        ops = []
        for a in (3, 4):
            for i, j in np.ndindex(3, 3):
                if i == j == 2:
                    continue
                for u in (0, 5):
                    for v in (0, 5):
                        ops.append(((a + u, 2 + v), (j + v, i + u), amp[a, 2, i, j]))
        y = sparse.csr_matrix(self.h.shape)
        pairs = defaultdict(float)
        for creators, annihilators, t in ops:
            y += t * self._normal(creators, annihilators)
            for m, s, z in ops:
                # Moving two creators past two annihilators has even parity.
                left, right = creators + m, annihilators + s
                if len(set(left)) == len(set(right)) == 4:
                    key = tuple(sorted(left)), tuple(sorted(right))
                    pairs[key] += t * z * _parity(left) * _parity(right)
        normal_square = sparse.csr_matrix(self.h.shape)
        for key, v in pairs.items():
            normal_square += v * self._normal(*key)
        return y, normal_square

    def residual(self, amp):
        """Expand W^{-1} H W to degree two, then take fermionic derivatives."""
        h = self.h
        y, square = self._powers(amp)
        first = h @ y - y @ h
        k = h + first + 0.5 * (h @ square - square @ h) - y @ first
        residual = np.zeros_like(amp)
        for p in (3, 4):
            first = self.a[p] @ k - k @ self.a[p]
            for i in range(3):
                second = first @ self.a[i].T + self.a[i].T @ first
                third = self.a[7] @ second - second @ self.a[7]
                for j in range(3):
                    if i == j == 2:
                        continue
                    value = self._expect(
                        third @ self.a[j + 5].T + self.a[j + 5].T @ third
                    )
                    residual[p, 2, i, j] = residual[2, p, j, i] = value
        return self._expect(k), residual


def _from_print(table, template):
    """Attach the signs of nearby computed amplitudes to printed magnitudes."""
    y = np.zeros_like(template)
    if len(table) != 16:
        raise ValueError("Need all sixteen H5 SXD magnitudes")
    for i, w, j, a, v in table:
        y[a, w, i, j] = y[w, a, j, i] = np.copysign(v, template[a, w, i, j])
    return y


def _signs_and_rounding(transform, h, template, printed):
    """Bound every possible sign choice and half-unit print rounding error.

    At fixed T|Td the SXD residual is exactly quadratic. Recover its
    coefficients by polarization using unit amplitudes, then evaluate all
    2^16 sign vectors. The bound applies to the displayed precision of Y
    only, with the input Hamiltonian and double precision arithmetic fixed.
    """
    idx = np.where((template != 0.0) & (np.arange(5)[:, None, None, None] >= 3))
    dim = len(idx[0])
    assert dim == 16
    coeff = transform.g.iab[idx]

    def residual(x):
        amp = np.zeros_like(template)
        amp[idx] = x
        amp += amp.transpose(1, 0, 3, 2).copy()
        return transform._transform(h, np.zeros((5, 5)), amp, "SXD")[2][coeff]

    x = np.eye(dim)
    c = residual(0.0)
    pos = np.array([residual(v) for v in x])
    neg = np.array([residual(-v) for v in x])
    linear = 0.5 * (pos - neg)
    i, j = np.triu_indices(dim)
    quad = np.array(
        [
            (
                0.5 * (pos[a] + neg[a]) - c
                if a == b
                else residual(x[a] + x[b]) - pos[a] - pos[b] + c
            )
            for a, b in zip(i, j)
        ]
    )
    mag = np.abs(printed[idx])
    eps = 5e-7
    uncertainty = eps * abs(linear).sum(axis=0) + (eps * (mag[i] + mag[j] + eps)) @ abs(
        quad
    )
    best = np.inf
    best_x = None
    for start in range(0, 1 << dim, 1024):
        mask = np.arange(start, start + 1024)[:, None] >> np.arange(dim)
        signed = mag * (1 - 2 * (mask & 1))
        r = c + signed @ linear + (signed[:, i] * signed[:, j]) @ quad
        lower = np.max(abs(r) - uncertainty, axis=1)
        k = np.argmin(lower)
        if lower[k] < best:
            best, best_x = lower[k], signed[k]
    np.testing.assert_allclose(best_x, printed[idx], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        c + best_x @ linear + (best_x[i] * best_x[j]) @ quad,
        residual(best_x),
        atol=2e-12,
        rtol=0.0,
    )
    return best, uncertainty.max()


def check(data, system="H5"):
    rec = data["systems"][system]
    run = rec["runs"]["SXD-CC"]
    mc = reference(system, rec)
    e, h, w = theory._integrals(mc, 0)
    d, pair = theory._ensemble(mc, h, w, 2, 3)
    g = Algebra(5, d, pair)
    km = g.normal([np.array([e]), g.one(h), g.two(w)])
    t = Transform(g, km, 2, 3)
    k, x = t.solve(km, "T", True, 1e-11, 100)
    p = t.adjoint(k, x)
    bare = g.bare(p)
    f = _Fock(bare[0][0], bare[1][g.ia], bare[2][g.iab])
    _, initial = t.solve(p, "SXD", False, 1e-11, 100)
    _, final = t.solve(p, "SXD", True, 1e-11, 100)
    y = initial.two
    norm2 = 0.5 * np.sum((2 * y - y.swapaxes(2, 3)) * y)
    np.testing.assert_allclose(norm2, run["s_norm2"], rtol=0, atol=1e-9)
    # The perturbative table independently checks the printed index convention.
    kp, xp = t.solve(km, "T", False, 1e-11, 100)
    _, pt = t.solve(t.adjoint(kp, xp), "SXD", False, 1e-11, 100)
    printed = _from_print(rec["runs"]["SXD-CCPT"]["s_magnitudes"], pt.two)
    np.testing.assert_allclose(printed, pt.two, atol=5.1e-7, rtol=0.0)
    recovered = _from_print(run["s_magnitudes"], final.two)
    cases = {"guess": y, "solution": final.two, "printed": recovered}
    summary = {}
    for name, trial in cases.items():
        e0, r = f.residual(trial)
        km = t._transform(g.sectors(bare), final.one, trial, "SXD")
        np.testing.assert_allclose(e0, km[0][0], rtol=0.0, atol=2e-11)
        np.testing.assert_allclose(
            r[trial != 0.0], km[2][g.iab][trial != 0.0], atol=2e-11, rtol=0.0
        )
        b = g.bare(t.symmetrize(km))
        spaces = theory._spaces(5, 2, 3, 5, {0.5: 1}, "SXD", mc.max_memory)
        states, _, _ = theory._diagonalize(
            spaces, b[0][0], b[1][g.ia], b[2][g.iab].transpose(0, 2, 1, 3)
        )
        summary[name] = (float(np.max(abs(r))), float(e0), states[0].energy)
    print(f"{system:<6}maximum residual           CAS              EOM (Eh)")
    for key, (maximum, cas, ci) in summary.items():
        print(f"{key:<10} {maximum:14.10f} {cas:16.11f} {ci:16.11f}")
    print("ORCA initial residual", run["s_residual0"], "Eh")
    print("ORCA final CAS / CI", run["cas"][0], run["ci"][0], "Eh")
    lower, delta = _signs_and_rounding(t, g.sectors(bare), final.two, recovered)
    print(f"All 65,536 sign choices, residual lower bound {lower:.10f} Eh")
    print(f"Largest bound on the rounding contribution {delta:.10f} Eh")
    assert lower > 1.0e-5
    # Empirical diagnostic on one-active-orbital H5. The coefficients
    # below do not enter any amplitude solver or energy evaluation.
    v = p[2][g.iab][:3, :3, 3:, 2].transpose(2, 0, 1)
    z = recovered[3:, 2, :3, :3]
    x, d = z[:, 2, :2], z[:, :2, 2]
    b = 0.5 * np.sum((2 * z - z.swapaxes(1, 2)) * v)
    c = -0.25 * np.sum(x * v[:, 2, :2])
    dx = r[3:, 2, 2, :2] - (b + 2 * c) * x
    dd = r[3:, 2, :2, 2] - (b * d + c * x)
    print(f"X and D diagnostic remainder {max(abs(dx).max(), abs(dd).max()):.10f} Eh")
    return summary


if __name__ == "__main__":
    for case in ("H5", "H5-B", "H5-C"):
        check(json.loads(DATA.read_text()), case)
