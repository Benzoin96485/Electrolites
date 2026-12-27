"""Dense analytic Newton steps for the MR-EOM amplitude equations.

Only the independent doubles enter. The derivative of a spatial product
is another contraction with one generator removed. No finite differences
of the molecular Hamiltonian or of the amplitude residuals are needed.
"""

import numpy as np
from scipy.linalg import solve

from ._mr_eom_spatial import _plan


def workspace(n, nc, no, stages, krylov=(), space=48):
    """Additional bytes for the largest requested dense or Krylov step."""
    v, a = n - no, no - nc
    count = {
        "T": v * no * (v * no + 3) // 2,
        "SXD": v * a * (no**2 - a**2),
        "U": a * nc * (a * nc + 1) // 2,
    }
    # Include the T cumulant projection, derivative contractions, index
    # maps, LU solve and work arrays. Stages do not overlap.
    size = 0
    for name in stages:
        m = count[name]
        extra = v * a**3 if name == "T" else 0
        size = max(size, 8 * (10 * m**2 + 6 * extra * m + 4 * n**4))
    for name in krylov:
        m = count[name]
        k = min(space, m)
        # Spatial index maps, partial blocks, right-preconditioned GMRES,
        # rotations and fresh directions. No dense tangent in this mode.
        size = max(size, 8 * (6 * n**4 + m * (k + 96) + 3 * k**2))
    return size


def _scatter(jac, target, source, key, leg, weight, vals, labels):
    """Accumulate one derivative in symmetric pair coordinates.

    A label common to the target and the removed source is a Kronecker
    delta. Index both maps with the same array along that leg, avoiding
    potentially large explicit identity tensors.
    """
    delta = "".join(i for i in key if i in leg)
    out = "".join(i for i in key if i not in leg)
    inp = "".join(i for i in leg if i not in key)
    spec = ",".join(labels) + "->" + out + inp
    value = np.einsum(spec, *vals, optimize=True) * weight
    value = value.reshape(value.shape + (1,) * len(delta))
    order = out + inp + delta

    def broadcast(array, axes):
        prev = [i for i in order if i in axes]
        sh = dict(zip(axes, array.shape))
        return array.transpose([axes.index(i) for i in prev]).reshape(
            tuple(sh.get(i, 1) for i in order)
        )

    rows = broadcast(target, key)
    cols = broadcast(source, leg)
    # Rows or columns outside the independent space go to an extra
    # scratch row or column (-1). Repeated indices accumulate both terms
    # related by simultaneous exchange.
    np.add.at(jac, (rows, cols), value)


def line_factor(r, trial):
    """Minimize the exact squared quadratic residual on the Newton ray.

    J d = -r implies R(x + f*d) = (1-f)*r + f**2*R(x+d).
    Include the full step and all positive stationary points.
    """
    a, b, c = r @ r, r @ trial, trial @ trial
    if c == 0:
        return 1.0
    roots = np.roots([2 * c, -3 * b, a + 2 * b, -a])
    choices = [1.0] + [x.real for x in roots if x.real > 0 and abs(x.imag) < 1e-10]
    return float(min(choices, key=lambda f: np.linalg.norm((1 - f) * r + f**2 * trial)))


class Newton:
    """Build the tangent from the same spatial Wick vertices at each step."""

    def __init__(self, tr, km, name, m1, m2, null, alternate):
        g = tr.g
        self.n, self.nc, self.no = n, c, o = g.n, tr.nc, tr.no
        self.name = name
        self.plan = _plan(name, n, c, o, True, alternate)
        self.d = g.d
        self.lam = g.spatial_two(g.lambda2, (slice(o),) * 4)
        self.inv = tr.inverse_d[:o, :o]
        self.one = g.spatial_one(km[1])
        self.two = g.spatial_two(km[2])
        self.n1 = ns = int(m1.sum())
        self.i1 = i1 = np.full((n, n), -1, dtype=np.intp)
        i1[m1] = np.arange(ns)
        self.i2 = i2 = np.full((n,) * 4, -1, dtype=np.intp)
        # Flatten the two particle-hole labels in lexical order. One
        # representative of (p,q,i,j) and (q,p,j,i) is sufficient.
        p, q, i, j = np.nonzero(m2)
        keep = (p < q) | ((p == q) & (i <= j))
        # Use the virtual-first orientation in SXD.
        if name == "SXD":
            keep = p >= o
        self.ix = p, q, i, j = tuple(z[keep] for z in (p, q, i, j))
        self.nx = nx = ns + len(p)
        i2[p, q, i, j] = i2[q, p, j, i] = np.arange(ns, nx)
        self.scale = np.sqrt(2.0 - ((p == q) & (i == j)))
        # The auxiliary W[v,a,a,a] block only contributes to R1.
        self.nrows = nx
        if name == "T":
            shape = (n - o,) + (o - c,) * 3
            self.nrows += (n - o) * (o - c) ** 3
            extra = np.arange(nx, self.nrows).reshape(shape)
            i2[o:, c:o, c:o, c:o] = extra
            i2[c:o, o:, c:o, c:o] = extra.transpose(1, 0, 3, 2)
        self.fixed = null @ null.T if null.size else None

    def pack(self, r1, r2):
        """Residual of one independent component, preserving Frobenius norms."""
        first = r1[self.no :, : self.no] @ self.inv if self.n1 else np.empty(0)
        return np.concatenate([first.ravel(), self.scale * r2[self.ix]])

    def unpack(self, step):
        u = np.zeros_like(self.one)
        t = np.zeros_like(self.two)
        if self.n1:
            u[self.no :, : self.no] = step[: self.n1].reshape(-1, self.no)
        p, q, i, j = self.ix
        t[p, q, i, j] = t[q, p, j, i] = step[self.n1 :] / self.scale
        return u, t

    def _constraints(self, jac):
        """Use Q R and (I-Q)(x-x_init), with the latter kept zero.

        In each external pair the discarded modes are constrained. Their
        derivative is the identity. Apply it through ordered active labels,
        then restore the packed Frobenius factors.
        """
        c, o = self.nc, self.no
        if self.name == "T":
            ids = self.i2[o:, o:, c:o, c:o]
        else:
            ids = self.i2[c:o, c:o, :c, :c].transpose(2, 3, 0, 1)
        active = (o - c) ** 2
        # Include one representative of each external pair. A diagonal
        # pair may contain both orders of an active mode with the same
        # packed coordinate. Form their corrections before writing either.
        slots = ids[np.triu_indices(ids.shape[0])].reshape(-1, active)
        chunk = max(1, 256 // active)
        for start in range(0, len(slots), chunk):
            rows = slots[start : start + chunk]
            scale = self.scale[rows - self.n1, None]
            diff = -jac[rows]
            y, b = np.indices(rows.shape)
            diff[y, b, rows] += 1
            jac[rows] = jac[rows] + scale * (self.fixed @ (diff / scale))

    def jacobian(self, one, two):
        tensors = {
            ("H", 1): self.one,
            ("H", 2): self.two,
            ("Y", 1): one,
            ("Y", 2): two,
            ("d", 1): self.d,
            ("L", 2): self.lam,
        }
        maps = {1: self.i1, 2: self.i2}
        nx, ns = self.nx, self.n1
        jac = np.zeros((self.nrows + 1, nx + 1))
        for weight, args, spec, _, dest in self.plan:
            product, key = spec.split("->")
            labels = product.split(",")
            vals = [tensors[z][ix] for z, ix in args]
            out = maps[len(key) // 2][dest]
            for k, ((typ, rank), ix) in enumerate(args):
                if typ != "Y":
                    continue
                _scatter(
                    jac,
                    out,
                    maps[rank][ix],
                    key,
                    labels[k],
                    weight,
                    vals[:k] + vals[k + 1 :],
                    labels[:k] + labels[k + 1 :],
                )
        jac = jac[:-1, :nx]
        jac[:, ns:] /= self.scale
        jac[ns:nx] *= (2 / self.scale)[:, None]
        if ns:
            n, c, o = self.n, self.nc, self.no
            f = jac[:ns].reshape(n - o, o, nx)
            h = jac[nx:].reshape((n - o,) + (o - c,) * 3 + (nx,))
            a = slice(c, o)
            lam = self.lam[a, a, a, a]
            r = np.einsum("vix,ji->vjx", f, self.d[:o, :o])
            r[:, a] += np.einsum("vijkx,mijk->vmx", h, 2 * lam - lam.swapaxes(2, 3))
            f[:] = np.einsum("vix,ij->vjx", r, self.inv)
        jac = jac[:nx]
        if self.fixed is not None:
            self._constraints(jac)
        return jac

    def step(self, one, two, r):
        j = self.jacobian(one, two)
        try:
            return self.unpack(solve(j, -r, assume_a="gen"))
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"Singular MR-EOM {self.name} Jacobian") from exc
