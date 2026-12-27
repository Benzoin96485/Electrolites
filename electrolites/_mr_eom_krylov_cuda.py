"""Device actions and restarted GMRES for MR-EOM Newton directions.

Only small Hessenberg columns and scalars cross to the host within Arnoldi.
The routines also accept NumPy so that the device algorithm can be checked
independently against SciPy GMRES and the explicit host tangent.
"""

import numpy as np
from scipy.linalg import solve_triangular


def _array(x, xp):
    return x if xp is np else xp.asnumpy(x)


def solve(action, rhs, restart, tol, *, xp, cycles=4):
    """Right-preconditioned GMRES with twice-orthogonalized Arnoldi vectors."""
    b = xp.asarray(rhs)
    norm = float(xp.linalg.norm(b))
    if not norm > 0:
        raise ValueError("GMRES needs a nonzero right-hand side")
    space = min(restart, len(b))
    basis = xp.empty((space + 1, len(b)))
    x = xp.zeros_like(b)
    r = b
    nsteps = 0
    for _ in range(cycles):
        beta = float(xp.linalg.norm(r))
        if beta <= tol * norm:
            return x, nsteps, True
        basis[0] = r / beta
        upper = np.zeros((space, space))
        rot = []
        g = np.zeros(space + 1)
        g[0] = beta
        for j in range(space):
            v = basis[: j + 1]
            z = action(basis[j])
            h = v @ z
            z = z - h @ v
            h2 = v @ z
            z -= h2 @ v
            length = xp.linalg.norm(z)
            col = _array(xp.concatenate((h + h2, length.reshape(1))), xp)
            nsteps += 1
            for i, (c, s) in enumerate(rot):
                a, b0 = col[i], col[i + 1]
                col[i], col[i + 1] = c * a + s * b0, c * b0 - s * a
            rho = np.hypot(col[-2], col[-1])
            if not np.isfinite(rho) or rho == 0:
                raise RuntimeError("MR-EOM Arnoldi breakdown in GMRES")
            c, s = col[-2:] / rho
            rot.append((c, s))
            col[-2] = rho
            upper[: j + 1, j] = col[:-1]
            g[j], g[j + 1] = c * g[j], -s * g[j]
            if abs(g[j + 1]) <= tol * norm or col[-1] == 0:
                break
            basis[j + 1] = z / length
        k = j + 1
        coeff = solve_triangular(upper[:k, :k], g[:k])
        x += xp.asarray(coeff) @ basis[:k]
        # Re-evaluate the actual residual after every restart.
        r = b - action(x)
        if float(xp.linalg.norm(r)) <= tol * norm:
            return x, nsteps, True
    return x, nsteps, False


def _indices(ids, xp, both=False):
    """Keep one copy of each packed coordinate, or sum both orientations.

    Scatter assignments with repeated indices need not be deterministic
    on GPUs. Preserve the last orientation used by the NumPy preconditioner
    and gather all valid contributions to the derivative.
    """
    flat = ids.ravel()
    pos = np.flatnonzero(flat >= 0)
    if not both:
        pos = pos[::-1]
    keys, idx = np.unique(flat[pos], return_index=True)
    result = [(xp.asarray(keys), xp.asarray(pos[idx]))]
    if both and len(pos) > len(idx):
        remaining = np.delete(pos, idx)
        keys = flat[remaining]
        if len(np.unique(keys)) != len(keys):
            raise RuntimeError("MR-EOM tangent has more than two pair orientations")
        result.append((xp.asarray(keys), xp.asarray(remaining)))
    return result


class Torch:
    """Float64 actions on one NVIDIA device for an optional CUDA graph."""

    def __init__(self):
        import torch

        if not torch.cuda.is_available() or not torch.version.cuda:
            raise RuntimeError("MR-EOM graphs require a CUDA-enabled PyTorch build")
        self.torch = torch
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.linalg = torch.linalg
        self.zeros_like, self.empty_like = torch.zeros_like, torch.empty_like
        self.concatenate = torch.cat
        self.transpose = torch.permute

    def asarray(self, x):
        return self.torch.as_tensor(x, device=self.device)

    def zeros(self, shape):
        return self.torch.zeros(shape, device=self.device, dtype=self.torch.float64)

    def empty(self, shape):
        return self.torch.empty(shape, device=self.device, dtype=self.torch.float64)

    def asnumpy(self, x):
        return x.cpu().numpy()

    def einsum(self, spec, *vals, optimize):
        """Follow the bounded spatial path for any uncached contractions."""
        source, target = spec.split("->")
        labels, arrays = source.split(","), list(vals)
        for p, q in optimize[1:]:
            left, right = labels[p], labels[q]
            a, b = arrays[p], arrays[q]
            for i in sorted((p, q), reverse=True):
                del labels[i], arrays[i]
            needed = set("".join(labels) + target)
            out = (
                "".join(dict.fromkeys(i for i in left + right if i in needed))
                if labels
                else target
            )
            arrays.append(self.torch.einsum(f"{left},{right}->{out}", a, b))
            labels.append(out)
        return (
            arrays[0]
            if labels[0] == target
            else self.torch.einsum(f"{labels[0]}->{target}", arrays[0])
        )

    def capture(self, action, x):
        """Record only the fixed right-preconditioned product for one solve."""
        cuda = self.torch.cuda
        stream = cuda.Stream(device=self.device)
        graph = cuda.CUDAGraph()
        stream.wait_stream(cuda.current_stream(self.device))
        with cuda.stream(stream):
            source = self.asarray(x).clone()
            for _ in range(2):
                action(source)
        cuda.current_stream(self.device).wait_stream(stream)
        with cuda.graph(graph, stream=stream):
            target = action(source)

        def replay(z):
            # The captured input and output cannot outlive the graph or
            # be shared with another, potentially overlapping action.
            source.copy_(z)
            graph.replay()
            return target.clone()

        return replay


def _rotate(x, matrices, xp):
    # Move the leading index to the end after each mode product.
    for mat in matrices:
        x = (mat.T @ x.reshape(len(mat), -1)).reshape(x.shape)
        x = xp.transpose(x, (1, 2, 3, 0))
    return x


def actions(step, one, two, *, xp):
    """Return tangent, EKT inverse and projection on held coordinates."""
    arr = xp.asarray
    nx, ns = step.nx, step.n1
    c, o = step.nc, step.no
    if step.fixed is not None:
        slots, weights, fixed = map(arr, (step.slots, step.weights, step.fixed))
        rows, take = _indices(step.slots, xp)[0]

    def frozen(x):
        if step.fixed is None:
            return 0.0
        y = xp.zeros_like(x)
        held = ((x[slots] / weights) @ fixed) * weights
        y[rows] = held.ravel()[take]
        return y

    blocks = []
    for ids, scale, rot, gaps in step.blocks:
        idx, select = _indices(ids, xp)[0]
        blocks.append(
            (arr(ids), arr(scale), tuple(map(arr, rot)), arr(gaps), idx, select)
        )
    if ns:
        den = step.den
        p, h, gap = map(arr, (den.particle[o:, o:], den.hole[:o, :o], den.one[o:, :o]))

    def precondition(x):
        held = frozen(x)
        x = x - held
        y = xp.empty_like(x)
        if ns:
            work = p.T @ x[:ns].reshape(-1, o) @ h
            y[:ns] = (p @ (work / gap) @ h.T).ravel()
        for ids, scale, rot, gaps, idx, select in blocks:
            tmp = _rotate(x[ids] / scale, rot, xp) / gaps
            updated = scale * _rotate(tmp, (u.T for u in rot), xp)
            y[idx] = updated.ravel()[select]
        return y - frozen(y) + held

    ins, outs, terms, paths = step._compile(one, two)
    buffers = {
        id(buf): xp.empty(buf.shape) for _, buf in (*ins.values(), *outs.values())
    }
    inputs = [(arr(ids), buffers[id(buf)]) for ids, buf in ins.values()]
    outputs = [
        (_indices(ids, xp, True), buffers[id(buf)]) for ids, buf in outs.values()
    ]
    work = []
    for out, weight, arg, chain, order in paths:
        packed = [(perm, arr(mat), shape) for perm, mat, shape in chain]
        work.append((buffers[id(out)], weight, buffers[id(arg)], packed, order))
    # Reuse fixed views in the uncached contractions. The precomputed
    # route still bounds the largest intermediate.
    extra = []
    for out, weight, spec, vals, route in terms:
        operands = []
        for x in vals:
            if id(x) not in buffers:
                buffers[id(x)] = arr(x)
            operands.append(buffers[id(x)])
        extra.append((buffers[id(out)], weight, spec, operands, route))
    scale = arr(step.scale)
    if ns:
        lam = step.lam[c:o, c:o, c:o, c:o]
        cumulant = arr((2 * lam - lam.swapaxes(2, 3)).reshape(o - c, -1))
        density, inv = arr(step.d[:o, :o]), arr(step.inv)

    def tangent(z):
        vec = xp.zeros(step.nrows + 1)
        if ns:
            vec[:ns] = z[:ns]
        vec[ns:nx] = z[ns:] / scale
        for ids, buf in inputs:
            buf[:] = vec[ids]
        for _, buf in outputs:
            buf[...] = 0
        for out, weight, spec, vals, route in extra:
            out += weight * xp.einsum(spec, *vals, optimize=route)
        for out, weight, arg, chain, order in work:
            for perm, mat, shape in chain:
                arg = (xp.transpose(arg, perm).reshape(-1, len(mat)) @ mat).reshape(
                    shape
                )
            out += weight * xp.transpose(arg, order)
        raw = xp.zeros_like(vec)
        for selections, buf in outputs:
            for keys, take in selections:
                raw[keys] += buf.ravel()[take]
        raw[ns:nx] *= 2 / scale
        if ns:
            f = raw[:ns].reshape(-1, o)
            w = raw[nx:-1].reshape(step.n - o, -1)
            r = f @ density.T
            r[:, c:o] += w @ cumulant.T
            f[:] = r @ inv
        y = raw[:nx]
        return y + frozen(z - y)

    return tangent, precondition, frozen
