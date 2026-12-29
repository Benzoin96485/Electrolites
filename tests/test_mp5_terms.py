"""Check the linked scalar table, path selection and tensor derivatives."""

from itertools import permutations

import numpy as np
import pytest

from electrolites._mp5_moments import Space
from electrolites._mp5_terms import _TABLE


def _alternate(x):
    n = x.ndim // 2
    y = np.zeros_like(x)
    for p in permutations(range(n)):
        odd = sum(i > j for k, j in enumerate(p) for i in p[:k]) % 2
        y += (-1 if odd else 1) * x.transpose((*p, *range(n, 2 * n)))
    return y


def _project(x):
    n = x.ndim // 2
    swap = (*range(n, 2 * n), *range(n))
    return _alternate(_alternate(x).transpose(swap)).transpose(swap)


def test_explicit_quadruples():
    """Expand q = (1/2) t^2 into a dense rank-eight tensor only here.

    The alternating sums over all 4! hole and 4! particle permutations
    contain 2! redundant orderings in each of the four antisymmetric pairs.
    Unlike the production code we include the unlinked terms explicitly.
    """
    rng = np.random.default_rng(22)
    n = 5
    t, d = (_project(rng.normal(size=(n,) * 4)) * 0.1 for _ in range(2))
    u = _project(rng.normal(size=(n,) * 6)) * 0.02
    q = _project(np.einsum("ijab,klcd->ijklabcd", t, t)) / 32
    g = rng.normal(size=(2 * n,) * 4)
    g += g.swapaxes(0, 1)
    g += g.swapaxes(2, 3)
    g += g.transpose(2, 3, 0, 1)

    def term(labels, *amps):
        sl = tuple(slice(0, n) if i >= "i" else slice(n, 2 * n) for i in labels[0])
        return np.einsum(",".join(labels) + "->", g[sl], *amps, optimize="greedy")

    def linked(r, s, *amps):
        return sum(c * term(labels, *amps) for c, *labels in _TABLE[r, s])

    e2 = 0.5 * term(("iajb", "ijab"), t)
    e3 = linked(2, 2, t, t)
    qd = term(("kelf", "ijklabef", "ijab"), q, d) / 8 - e2 * np.vdot(t, d) / 4
    qu = (
        term(("delf", "ijklabef", "ijkabd"), q, u) - term(("klmf", "ijkmabcf", "ijlabc"), q, u)
    ) / 12
    qq = (
        (
            term(("iame", "ijklabcd", "mjklebcd"), q, q)
            - term(("imae", "ijklabcd", "mjklebcd"), q, q)
        )
        / 36
        + (
            term(("kmln", "ijklabcd", "ijmnabcd"), q, q)
            + term(("cedf", "ijklabcd", "ijklabef"), q, q)
        )
        / 96
        - e3 * np.vdot(t, t) / 4
    )
    assert linked(4, 2, t, t, d) == pytest.approx(qd, abs=1e-11, rel=0.0)
    assert linked(4, 3, t, t, u) == pytest.approx(qu, abs=1e-11, rel=0.0)
    assert linked(4, 4, t, t, t, t) == pytest.approx(qq, abs=1e-11, rel=0.0)


@pytest.mark.parametrize("restricted", [True, False])
def test_integral_response(restricted):
    """Perturb every ERI together with off-diagonal oo and vv Fock entries.

    Recanonicalization changes the ERI basis at each finite-difference
    point. This probes the full OO and VV matrices, including contributions
    from the triples amplitudes of every allowed spin composition.
    """
    rng = np.random.default_rng(22)
    no = (4, 4) if restricted else (4, 3)
    nv = (4, 4) if restricted else (4, 5)
    space = Space(no, nv, restricted)
    eps = [np.r_[np.linspace(-1.5, -0.4, o), np.linspace(0.2, 2.0, v)] for o, v in zip(no, nv)]
    fock, df = {}, {}
    for s, n in enumerate(no):
        for label, section in zip("OV" if s else "ov", (eps[s][:n], eps[s][n:])):
            fock[label] = np.diag(section)
            x = rng.normal(size=(len(section),) * 2)
            df[label] = (x + x.T) * 0.5
    if restricted:
        df["O"], df["V"] = df["o"], df["v"]

    def random_eri():
        g = rng.normal(size=(16,) * 4) * 0.003
        g += g.swapaxes(0, 1)
        g += g.swapaxes(2, 3)
        g += g.transpose(2, 3, 0, 1)
        sl = dict(
            o=slice(0, no[0]), v=slice(no[0], 8), O=slice(8, 8 + no[1]), V=slice(8 + no[1], 16)
        )
        return {k: g[tuple(map(sl.get, k))] for k in space.eri_shapes}

    eri, dg = random_eri(), random_eri()
    result = space.compute(np, eps, eri, True)
    exact = sum(np.vdot(result.blocks[k], v) for k, v in dg.items())
    for j, k in enumerate("oO"):
        exact += np.vdot(result.oo[j], df[k])
    for j, k in enumerate("vV"):
        exact += np.vdot(result.vv[j], df[k])

    def energy(h):
        e, u = {}, {}
        for k in fock:
            e[k], u[k] = np.linalg.eigh(fock[k] + h * df[k])
        g = {
            k: np.einsum("pqrs,pi,qj,rk,sl->ijkl", v + h * dg[k], *map(u.get, k), optimize=True)
            for k, v in eri.items()
        }
        en = (np.r_[e["o"], e["v"]], np.r_[e["O"], e["V"]])
        return sum(space.compute(np, en, g, False).parts.values())

    h = 1.0e-5
    assert (energy(h) - energy(-h)) / (2 * h) == pytest.approx(exact, abs=3e-10, rel=0.0)


def test_contraction_bounds():
    """Every Q diagram admits a rank-four path and all candidates scale at most as N^8."""
    from collections import Counter

    from electrolites._mp5_tensor import _trees

    for restricted in (True, False):
        space = Space((4, 4), (6, 6), restricted)
        for rows in space.terms.values():
            for t in rows:
                assert all(k == 2 for k in Counter("".join(t.indices)).values())
                if len(t.indices) < 4:
                    continue
                trees = _trees(t.indices)
                assert any(all(len(out) <= 4 for _, _, out in tree) for tree in trees)
                for tree in trees:
                    assert all(len(out) <= 6 for _, _, out in tree)
                    leaf = {x for a, b, _ in tree for x in (a, b)}
                    sub = [t.indices[i] for i in range(len(t.indices)) if i not in leaf]
                    mid = sub + [out for _, _, out in tree]
                    assert len(mid) == 3 and len(set("".join(mid))) <= 8
