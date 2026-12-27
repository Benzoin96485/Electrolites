"""Matrix-free Newton steps for the MR-EOM projected amplitude equations."""

from math import prod

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from ._mr_eom_newton import Newton
from ._mr_eom_steps import _blocks, _rotate


def _chain(spec, vals, route, direction, budget):
    """Pull contractions independent of the trial vector out of a Jv.

    The existing binary plan gives one path from the directional operand
    to the output. Each node on that path is a matrix product with a
    fixed factor. Retain only these factors and bound their combined size.
    """
    args, target = spec.split("->")
    labels = args.split(",")
    data = list(vals)
    data[direction] = None
    extents = {i: d for key, x in zip(labels, vals) for i, d in zip(key, x.shape)}
    if any(len(set(key)) != len(key) for key in labels):
        return None
    chain, size = [], 0
    for p, q in route[1:]:
        if data[q] is None:
            p, q = q, p
        left, right = labels[p], labels[q]
        common = [i for i in left if i in right]
        a = [i for i in left if i not in common]
        b = [i for i in right if i not in common]
        if data[p] is None:
            size += data[q].size
            if size > budget:
                return None
            inner = prod(extents[i] for i in common)
            mat = data[q].transpose([right.index(i) for i in common + b])
            mat = np.ascontiguousarray(mat.reshape(inner, -1))
            perm = tuple(left.index(i) for i in a + common)
            shape = tuple(extents[i] for i in a + b)
            chain.append((perm, mat, shape))
            value = None
        else:
            axes = ([left.index(i) for i in common], [right.index(i) for i in common])
            value = np.tensordot(data[p], data[q], axes=axes)
        for i in sorted((p, q), reverse=True):
            del labels[i], data[i]
        labels.append("".join(a + b))
        data.append(value)
    order = tuple(labels[0].index(i) for i in target)
    return size, chain, order


def line_minimum(residual, slope, trial):
    """Minimize the exact quartic on the ray of an inexact Newton direction."""
    q = trial - residual - slope
    coefficients = [
        2 * (q @ q),
        3 * (q @ slope),
        slope @ slope + 2 * (residual @ q),
        residual @ slope,
    ]
    points = [0.0, 1.0]
    for z in np.roots(coefficients):
        if z.real > 0 and abs(z.imag) < 1e-10 * max(1, z.real):
            points.append(float(z.real))
    return min(points, key=lambda f: np.linalg.norm(residual + f * (slope + f * q)))


class Krylov(Newton):
    """Apply the tangent by replacing one generator per spatial product."""

    def __init__(
        self,
        tr,
        km,
        name,
        m1,
        m2,
        null,
        alternate,
        space,
        tol=0.0,
        *,
        device=None,
        rtol=0.1,
    ):
        super().__init__(tr, km, name, m1, m2, null, alternate)
        self.space = min(self.nx, space)
        self.tol = tol
        self.rtol = rtol
        self.device = device
        self.iterations = []
        self.errors = []
        self.slope = None
        c, o = self.nc, self.no
        if null.size:
            if name == "T":
                ids = self.i2[o:, o:, c:o, c:o]
            else:
                ids = self.i2[c:o, c:o, :c, :c].transpose(2, 3, 0, 1)
            self.slots = ids.reshape(-1, (o - c) ** 2)
            self.weights = self.scale[self.slots - self.n1]

        den = tr.den
        self.den = den
        self.blocks = []
        for block in _blocks(c, o, name):
            a, b, i, j = block
            # Both orientations of SXD use the same coordinates.
            if (name == "SXD" and a.start != o) or not m2[block].size:
                continue
            gaps = den.one[a, i][:, None, :, None] + den.one[b, j][None, :, None, :]
            ids = self.i2[block]
            rot = (
                den.particle[a, a],
                den.particle[b, b],
                den.hole[i, i],
                den.hole[j, j],
            )
            self.blocks.append((ids, self.scale[ids - self.n1], rot, gaps))

    def frozen(self, x):
        """The modes held fixed by the pair projector, in scaled coordinates."""
        if self.fixed is None:
            return 0.0
        y = np.zeros_like(x)
        y[self.slots] = ((x[self.slots] / self.weights) @ self.fixed) * self.weights
        return y

    def precondition(self, x):
        """Positive inverse EKT denominators on the retained pair modes."""
        hold = self.frozen(x)
        x = x - hold
        y = np.empty_like(x)
        if self.n1:
            o = self.no
            den = self.den
            p, h = den.particle[o:, o:], den.hole[:o, :o]
            work = p.T @ x[: self.n1].reshape(-1, o) @ h
            y[: self.n1] = (p @ (work / den.one[o:, :o]) @ h.T).ravel()
        for ids, scale, rot, gaps in self.blocks:
            tmp = _rotate(x[ids] / scale, *rot) / gaps
            y[ids] = scale * _rotate(tmp, *(u.T for u in rot))
        return y - self.frozen(y) + hold

    def _compile(self, one, two):
        """Prepare the terms for the analytic Jv.

        Each contraction has exactly the original operand shapes and bound
        on intermediate sizes. Work in the partial residual blocks to avoid
        allocating a quartic tensor per Krylov product.
        """
        tensors = {
            ("H", 1): self.one,
            ("H", 2): self.two,
            ("Y", 1): one,
            ("Y", 2): two,
            ("d", 1): self.d,
            ("L", 2): self.lam,
        }
        cuts = {1: self.i1, 2: self.i2}
        inputs, outputs, terms, paths = {}, {}, [], []
        budget = 4 * self.n**4 + 24 * self.nx
        for weight, args, spec, route, dest in self.plan:
            key = tuple((s.start, s.stop) for s in dest)
            if key not in outputs:
                rows = cuts[len(dest) // 2][dest]
                outputs[key] = (rows, np.empty(rows.shape))
            vals = [tensors[z][ix] for z, ix in args]
            for k, ((typ, rank), ix) in enumerate(args):
                if typ != "Y":
                    continue
                block = tuple((s.start, s.stop) for s in ix)
                if block not in inputs:
                    ids = cuts[rank][ix]
                    inputs[block] = (ids, np.empty(ids.shape))
                work = vals.copy()
                work[k] = inputs[block][1]
                compiled = _chain(spec, work, route, k, budget)
                if compiled is None:
                    terms.append((outputs[key][1], weight, spec, work, route))
                else:
                    size, chain, order = compiled
                    budget -= size
                    paths.append((outputs[key][1], weight, work[k], chain, order))

        return inputs, outputs, terms, paths

    def tangent(self, one, two):
        """Return the analytic Jv including singles and fixed-pair constraints."""
        inputs, outputs, terms, paths = self._compile(one, two)
        nx, ns = self.nx, self.n1
        c, o = self.nc, self.no
        lam = self.lam[c:o, c:o, c:o, c:o]
        cumulant = 2 * lam - lam.swapaxes(2, 3)

        def apply(z):
            # Invalid coordinates (-1) and auxiliary W[v,a,a,a] slots
            # carry zero amplitude. Their outputs enter only the singles.
            vec = np.zeros(self.nrows + 1)
            vec[:ns] = z[:ns]
            vec[ns:nx] = z[ns:] / self.scale
            for ids, buf in inputs.values():
                np.take(vec, ids, out=buf)
            for _, buf in outputs.values():
                buf.fill(0)
            for out, weight, spec, vals, route in terms:
                out += weight * np.einsum(spec, *vals, optimize=route)
            for out, weight, arg, chain, order in paths:
                for perm, mat, shape in chain:
                    arg = (arg.transpose(perm).reshape(-1, len(mat)) @ mat).reshape(
                        shape
                    )
                out += weight * arg.transpose(order)
            raw = np.zeros_like(vec)
            for rows, buf in outputs.values():
                np.add.at(raw, rows, buf)
            raw[ns:nx] *= 2 / self.scale
            if ns:
                f = raw[:ns].reshape(-1, o)
                h = raw[nx:-1].reshape((self.n - o,) + (o - c,) * 3)
                r = f @ self.d[:o, :o].T
                r[:, c:o] += np.einsum("vijk,mijk->vm", h, cumulant)
                f[:] = r @ self.inv
            y = raw[:nx]
            return y + self.frozen(z - y)

        return apply

    def _host(self, one, two, r, goal):
        action = self.tangent(one, two)
        right = LinearOperator(
            (self.nx,) * 2, matvec=lambda x: action(self.precondition(x)), dtype=float
        )
        history = []
        x, status = gmres(
            right,
            -r,
            restart=self.space,
            maxiter=4,
            atol=0,
            rtol=goal,
            callback=history.append,
            callback_type="pr_norm",
        )
        delta = self.precondition(x)
        delta -= self.frozen(delta)
        return delta, action(delta), len(history), status == 0

    def _device(self, one, two, r, goal):
        from ._mr_eom_krylov_cuda import actions, solve, Torch

        if self.device == "graph":
            xp = Torch()
        else:
            import cupy as xp

        action, pre, frozen = actions(self, one, two, xp=xp)

        def right(x):
            return action(pre(x))

        # U is small and usually converges in very few products.
        product = (
            xp.capture(right, r)
            if self.device == "graph" and self.name != "U"
            else right
        )
        x, it, converged = solve(product, -r, self.space, goal, xp=xp)
        delta = pre(x)
        delta -= frozen(delta)
        # Recheck slopes eagerly, independently of graph replay.
        return xp.asnumpy(delta), xp.asnumpy(action(delta)), it, converged

    def step(self, one, two, r):
        norm = np.linalg.norm(r)
        if not norm > 0:
            raise RuntimeError(f"MR-EOM {self.name} tangent has zero right-hand side")
        # Stop tightening the inner solve once the predicted residual is
        # already below the outer target. The actual nonlinear residual
        # still has to pass the full, unscaled test.
        goal = min(self.rtol, max(1e-5, np.sqrt(np.max(abs(r))), 0.8 * self.tol / norm))
        run = self._device if self.device else self._host
        delta, self.slope, it, converged = run(one, two, r, goal)
        err = np.linalg.norm(self.slope + r) / norm
        if not converged or not err <= goal * 1.01:
            raise RuntimeError(
                f"MR-EOM {self.name} GMRES did not converge after {it} "
                f"directions (relative residual {err:.3g}, target {goal:.3g})"
            )
        self.errors.append(float(err))
        self.iterations.append(it)
        return self.unpack(delta)
