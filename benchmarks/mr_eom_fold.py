"""Continuation from projected to unrestricted T in H8, CAS(2,4).

This is an offline diagnostic for a single archived reference. The 35-dimensional
real T residual is quadratic. Interpolate its coefficients, continue the
projected solution, and check the rank and transversality at the turning point.
"""

import argparse

import numpy as np
from scipy.optimize import root

from benchmarks.mr_eom_convergence import controls
from benchmarks.mr_eom_wick import examples, index
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_steps import Transform, _masks, _pair_projector


def system():
    name = "H8-c2a4"
    ex = examples()[name]
    mc = index.reference(ex.case, controls()[name], norb=ex.norb)
    e, h, w = mr_eom._integrals(mc, 0)
    nc, no = mc.ncore, mc.ncore + mc.ncas
    density = mr_eom._ensemble(mc, h, w, nc, no)
    if (nc, no, len(h)) != (3, 7, 8):
        raise ValueError("Expected one virtual in H8 CAS(2,4)")
    return nc, no, density, e, h, w


def packed_functions(tr):
    # Only one virtual. Pack its singles and a symmetric matrix of doubles
    # with orthonormal coordinates for off-diagonal pairs.
    g, n = tr.g, tr.no
    i, j = np.tril_indices(n)
    scale = np.where(i == j, 1.0, np.sqrt(2.0))

    def pack(one, two):
        return np.r_[one[-1, :-1], two[-1, -1, i, j] * scale]

    def unpack(x):
        one = np.zeros_like(g.d)
        one[-1, :-1] = x[:n]
        two = np.zeros((g.n,) * 4)
        two[-1, -1, i, j] = two[-1, -1, j, i] = x[n:] / scale
        return one, two

    sectors = g.sectors(g.bare(tr.h))

    def residual(x):
        out = tr._transform(sectors, *unpack(x), "T")
        return pack(g.projected(out), out[2][g.iab])

    return pack, unpack, residual


def make_transform(inputs, explicit):
    nc, no, density, e, h, w = inputs
    n = len(h)
    if explicit:
        # Only isolated evaluations on a fixed eight-orbital system. No
        # iterative full-sector calculation is enabled in the production API.
        g = Algebra(n, *density)
    else:
        g = mr_eom.TracedAlgebra(n, *density, no)
    km = g.normal([np.array([e]), g.one(h), g.two(w)])
    return Transform(g, km, nc, no)


def interpolate(tr):
    pack, unpack, residual = packed_functions(tr)
    _, step = tr.solve(tr.h, "T", True, 1e-11, 80, singular_pt=0.01)
    start = pack(step.one, step.two)
    g = tr.g
    m = _masks(g.n, tr.nc, tr.no, "T")
    keep, null = _pair_projector(g, tr.nc, tr.no, "T", 0.01)
    assert null.shape[1] == 15
    eye = np.eye(len(start))
    keep_matrix = np.column_stack(
        [pack(one, keep(two)) for one, two in map(unpack, eye)]
    )
    # Spin coordinates in this problem discard 9 symmetric pair modes.
    np.testing.assert_allclose(np.trace(eye - keep_matrix), 9)
    denominator = -np.linalg.inv(
        np.column_stack([pack(*tr.den.step(*unpack(x), *m)) for x in eye])
    )

    f = residual(start * 0)
    j = np.empty_like(eye)
    q = np.empty((len(start),) * 3)
    for i, unit in enumerate(eye):
        plus, minus = residual(unit), residual(-unit)
        j[:, i] = (plus - minus) / 2
        q[:, i, i] = (plus + minus) / 2 - f
        for k in range(i):
            q[:, i, k] = q[:, k, i] = (
                residual(unit + eye[k]) - plus - j[:, k] - q[:, k, k]
            ) / 2

    def polynomial(x):
        return f + j @ x + q @ x @ x

    for x in (start, np.random.default_rng(1).normal(size=len(start))):
        np.testing.assert_allclose(polynomial(x), residual(x), atol=3e-12, rtol=0)
    # Left precondition just the singles by d^{-1}, as in Jacobi.
    # The smallest occupied natural occupation here is 5.57e-6.
    scale = eye.copy()
    scale[: tr.no, : tr.no] = tr.inverse_d[: tr.no, : tr.no]
    return start, keep_matrix, denominator, polynomial, j, q, scale


def branch(data, *, use_ekt=True):
    start, p, gap, polynomial, linear, q, scale = data
    n = len(start)
    eye = np.eye(n)
    null = eye - p
    fixed = null @ (gap if use_ekt else eye) @ null

    def value(x, t):
        return (p + t * null) @ scale @ polynomial(x) + (1 - t) * fixed @ (x - start)

    def jac(x, t):
        return (p + t * null) @ scale @ (linear + 2 * q @ x) + (1 - t) * fixed

    def slope(x):
        return null @ scale @ polynomial(x) - fixed @ (x - start)

    def system(z):
        x, t, v = z[:n], z[n], z[n + 1 :]
        return np.r_[value(x, t), jac(x, t) @ v, v @ v - 1]

    def derivative(z):
        x, t, v = z[:n], z[n], z[n + 1 :]
        a = jac(x, t)
        b = (null @ scale @ (linear + 2 * q @ x) - fixed) @ v
        c = (p + t * null) @ scale @ (2 * q @ v)
        return np.block(
            [
                [a, slope(x)[:, None], 0 * eye],
                [c, b[:, None], a],
                [np.zeros((1, n + 1)), 2 * v[None, :]],
            ]
        )

    # Approach the fold from t=0 using only the previous real root.
    point = start
    for t in np.arange(0, 101) * 0.01:
        step = root(lambda x: value(x, t), point, jac=lambda x: jac(x, t), tol=1e-12)
        if np.max(abs(step.fun)) > 1e-9:
            break
        point, last = step.x, t
    v = np.linalg.svd(jac(point, last))[2][-1]
    ans = root(system, np.r_[point, last, v], jac=derivative, tol=1e-12)
    assert np.max(abs(ans.fun)) < 1e-10
    x, t, v = ans.x[:n], ans.x[n], ans.x[n + 1 :]
    u, s, _ = np.linalg.svd(jac(x, t))
    left = u[:, -1]
    b = left @ slope(x)
    c = left @ (p + t * null) @ scale @ (q @ v @ v)
    print(
        "EKT" if use_ekt else "identity",
        "t",
        t,
        "last singular values",
        s[-2:],
        "transversality",
        b,
        "quadratic term",
        c,
    )
    assert last < t < last + 0.011
    assert s[-1] < 1e-10 and s[-2] > 0.05
    assert abs(b) > 0.05 and abs(c) > 0.05 and c / b > 0
    # Follow the conjugate pair just beyond the fold, then to t=1.
    z = x + 1j * np.sqrt(1e-4 * b / c) * v
    for lam in np.linspace(t + 1e-4, 1, 101):
        for _ in range(40):
            z -= np.linalg.solve(jac(z, lam), value(z, lam))
            if np.max(abs(value(z, lam))) < 1e-12:
                break
        assert np.max(abs(value(z, lam))) < 1e-10
    print(
        "t=1",
        "residual",
        np.max(abs(polynomial(z))),
        "imaginary norm",
        np.linalg.norm(z.imag),
    )
    return x, z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explicit", action="store_true")
    args = parser.parse_args()
    inputs = system()
    data = interpolate(make_transform(inputs, False))
    x, z = branch(data)
    _, alt = branch(data, use_ekt=False)
    if np.linalg.norm(z.conj() - alt) < np.linalg.norm(z - alt):
        alt = alt.conj()
    np.testing.assert_allclose(z, alt, atol=5e-9, rtol=0)
    if args.explicit:
        _, _, check = packed_functions(make_transform(inputs, True))
        for y in (x, data[0], z.real, z.imag, z.real + z.imag):
            delta = np.max(abs(data[3](y) - check(y)))
            print("maximum explicit sector error", delta)
            assert delta < 1e-11


if __name__ == "__main__":
    main()
