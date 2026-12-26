"""Amplitude spaces and successive KM transformations for small-space MR-EOM."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag


@dataclass(frozen=True)
class Step:
    """One transformation. Tensor axes are creations, then annihilations."""

    name: str
    iterative: bool
    iterations: int
    residual: float
    energy: float
    one: np.ndarray
    two: np.ndarray
    omitted_pairs: int
    initial_residual: float
    initial_doubles_norm2: float
    sxd_equations: str | None = None
    km_residual: float | None = None
    unprojected_residual: float | None = None


def _ekt(f, numerator, metric):
    """Diagonalize the IP or EA problem in symmetrically orthogonalized modes."""
    m, u = np.linalg.eigh(metric)
    valid = m > 1e-10
    x = u[:, valid] / np.sqrt(m[valid])
    e, v = np.linalg.eigh(x.T @ ((numerator + numerator.T) * 0.5) @ x)
    c = u[:, valid] @ v
    if not valid.all():
        # EKT is undefined on null modes. Complete them in a semicanonical
        # gauge so the many-body amplitude equations remain well-defined.
        z = u[:, ~valid]
        ez, vz = np.linalg.eigh(z.T @ f @ z)
        e = np.r_[e, ez]
        c = np.column_stack((c, z @ vz))
    return e, c


def _rotate(w, p, h):
    return np.einsum("abcd,ai,bj,ck,dl->ijkl", w, p, p, h, h, optimize=True)


def _natural_fock(f, d):
    """Diagonal Fock elements in the natural gauge, canonical within degeneracies."""
    occ, u = np.linalg.eigh(d)
    for group in np.split(np.arange(len(occ)), np.flatnonzero(np.diff(occ) > 1e-9) + 1):
        orbitals = u[:, group]
        u[:, group] = orbitals @ np.linalg.eigh(orbitals.T @ f @ orbitals)[1]
    return (u.T @ f @ u).diagonal(), u


class _Energies:
    def __init__(self, alg, km, nc, no):
        a = slice(nc, no)
        f = km[1][alg.ia]
        h = alg.projected(km)[a, a]
        p = f[a, a] - h
        d = alg.d[a, a]
        ec, c = np.linalg.eigh(f[:nc, :nc])
        ev, v = np.linalg.eigh(f[no:, no:])
        ei, i = _ekt(f[a, a], h, d)
        ea, b = _ekt(f[a, a], p, np.eye(no - nc) - d)
        self.hole = block_diag(c, i, v)
        self.particle = block_diag(c, b, v)
        self.one = np.r_[ec, ea, ev][:, None] - np.r_[ec, ei, ev]
        self.two = self.one[:, None, :, None] + self.one[None, :, None, :]
        self.natural = _natural_fock(f[a, a], d)
        self.virtual = ev, v
        self.ip = (i * ei) @ i.T

    def step(self, r1, r2, m1, m2):
        """Negative inverse zeroth-order denominators applied in the EKT bases."""
        p, h = self.particle, self.hole
        one = np.zeros_like(r1)
        two = np.zeros_like(r2)
        if np.any(abs(self.one[m1]) < 1e-9) or np.any(abs(self.two[m2]) < 1e-9):
            raise ValueError("Degenerate MR-EOM denominator, check the active space")
        if m1.any():
            one[m1] = -(p.T @ r1 @ h)[m1] / self.one[m1]
        two[m2] = -_rotate(r2, p, h)[m2] / self.two[m2]
        return p @ one @ h.T, _rotate(two, p.T, h.T)

    def singular_t(self, w, null):
        """Solve the projected perturbative equation Q (V + D T) = 0.

        The pair projector and EKT denominators need not commute. Each
        virtual pair has a small linear system in the discarded active modes.
        """
        ev, v = self.virtual
        d = len(self.ip)
        eye = np.eye(d)
        ip = np.kron(self.ip, eye) + np.kron(eye, self.ip)
        energies, u = np.linalg.eigh(null.T @ ip @ null)
        q = null @ u
        gaps = ev[:, None, None] + ev[None, :, None] - energies
        if np.any(abs(gaps) < 1e-9):
            raise ValueError("Degenerate projected EKT denominator")
        rhs = np.einsum("abij,ax,by->xyij", w, v, v, optimize=True)
        amplitudes = -((rhs.reshape(len(ev), len(ev), d * d) @ q) / gaps) @ q.T
        return np.einsum(
            "xyij,ax,by->abij", amplitudes.reshape(w.shape), v, v, optimize=True
        )


def _masks(n, nc, no, name):
    c, o, a, v = (
        np.arange(n) < nc,
        np.arange(n) < no,
        np.arange(n) >= nc,
        np.arange(n) >= no,
    )
    a = a & o

    def mask(p, q, i, j):
        return (
            p[:, None, None, None] & q[None, :, None, None] & i[None, None, :, None] & j
        )

    m1 = np.zeros((n, n), dtype=bool)
    if name == "T":
        m1[no:, :no] = True
        m2 = mask(v, v, o, o)
    elif name == "SXD":
        half = mask(v, a, c, o) | mask(v, a, a, c)
        m2 = half | half.transpose(1, 0, 3, 2)
    else:
        m2 = mask(a, a, c, c)
    return m1, m2


def _diis(history, x, correction, space=14):
    """Pulay mixing of Jacobi updates with linearly dependent directions dropped."""
    history.append((x + correction, correction))
    if len(history) > space:
        del history[0]
    if len(history) == 1:
        return history[-1][0]
    trial, errors = map(np.asarray, zip(*history))
    weights = np.linalg.lstsq((errors[:-1] - errors[-1]).T, -errors[-1], rcond=1e-11)[0]
    return trial[-1] + weights @ (trial[:-1] - trial[-1])


def _pair_projector(g, nc, no, name, threshold):
    """Select spin-summed T pairs or opposite-spin U hole modes."""
    if name == "SXD" or (name == "T" and threshold == 0.0):
        return (lambda w: w), np.empty((0, 0))
    a = slice(nc, no)
    dim = no - nc
    pair = g.gamma[2][g.iab][a, a, a, a].reshape(dim**2, dim**2)
    if name == "T":
        # The spin sum is 2 A - A(exchange). A symmetric spatial
        # mode keeps its eigenvalue, an antisymmetric one gets 3x.
        exchange = pair.reshape((dim,) * 4).swapaxes(2, 3)
        pair = 2 * pair - exchange.reshape(pair.shape)
    else:
        d = g.d[a, a]
        eye = np.eye(dim)
        pair = pair + np.eye(dim**2) - np.kron(eye, d) - np.kron(d, eye)
    e, v = np.linalg.eigh(pair)
    u = v[:, e >= threshold]
    p = u @ u.T

    def project(w):
        out = w.copy()
        if name == "T":
            block = out[no:, no:, a, a]
            block[:] = (block.reshape(-1, dim**2) @ p).reshape(block.shape)
        else:
            block = out[a, a, :nc, :nc]
            block[:] = (p @ block.reshape(dim**2, -1)).reshape(block.shape)
        return out

    return project, v[:, e < threshold]


class Transform:
    def __init__(self, alg, km, nc, no):
        self.g = alg
        self.h = km
        self.nc, self.no = nc, no
        self.den = _Energies(alg, km, nc, no)
        self.inverse_d = np.linalg.pinv(alg.d, rcond=1e-10, hermitian=True)
        # The 4p and 3p1h components are held at their bare values.
        v = np.arange(alg.n) >= no
        z = v[:, None].astype(int) + v
        self.preserve = alg.iab[z[:, :, None, None] + z >= 3]

    def _operator(self, one, two):
        return self.g.bare([np.zeros(1), self.g.one(one), self.g.two(two)])

    def _transform(self, h, one, two, name):
        op = self._operator(one, two)
        out = self.g.transformed(h, op, normal_exp=name == "SXD")
        v = self.preserve
        out[2][v] = self.h[2][v]
        out[2] = self.g.two(out[2][self.g.iab])
        return out

    def adjoint(self, km, t):
        """Apply the second transformation with generator -T^dagger."""
        if not t.iterative or t.omitted_pairs:
            w = km[2][self.g.iab]
            w[self.no :, self.no :, : self.no, : self.no] = 0.0
            km = [km[0], km[1], self.g.two(w)]
        h = self.g.sectors(self.g.bare(km))
        out = self._transform(h, -t.one.T, -t.two.transpose(2, 3, 0, 1), "Td")
        # The decoupled two-virtual blocks do not enter the SXD equations.
        w = out[2][self.g.iab]
        w[: self.no, : self.no, self.no :, self.no :] = 0.0
        out[2] = self.g.two(w)
        return out

    def solve(
        self,
        km,
        name,
        iterative,
        tol,
        maxiter,
        singular_pt=0.0,
        u_threshold=0.05,
        ccpt_singles="orca7",
        sxd_equations="km",
        diis_space=14,
    ):
        g = self.g
        h = g.sectors(g.bare(km))
        m1, m2 = _masks(g.n, self.nc, self.no, name)
        n1 = m1.sum()
        project, null = _pair_projector(
            g, self.nc, self.no, name, u_threshold if name == "U" else singular_pt
        )

        def pack(a, b):
            return np.r_[a[m1], b[m2]]

        one, two = self.den.step(np.zeros_like(g.d), km[2][g.iab], m1, m2)
        if name == "U":
            two = project(two)
        if name == "T" and null.size and iterative:
            a, v = slice(self.nc, self.no), slice(self.no, None)
            two = project(two)
            two[v, v, a, a] += self.den.singular_t(km[2][g.iab][v, v, a, a], null)
        if not iterative and name == "T" and n1:
            doubles = self._transform(h, one, two, name)
            r = g.projected(doubles)
            one, _ = self.den.step(r, np.zeros_like(two), m1, m2)
            if ccpt_singles == "orca7":
                # Empirical ORCA 7.0.0 convention, see docs/M5_MR_EOM.md.
                a, v = slice(self.nc, self.no), slice(self.no, None)
                ev, u = self.den.virtual
                ea, b = self.den.natural
                gap = ev[:, None] - ea
                if np.any(abs(gap) < 1e-9):
                    raise ValueError(
                        'Degenerate CCPT active Fock gap, try ccpt_singles="ekt"'
                    )
                one[v, a] -= u @ ((u.T @ r[v, a] @ b) / gap) @ b.T
        x = pack(one, two)
        initial_norm2 = float(0.5 * np.sum((2 * two - two.swapaxes(2, 3)) * two))
        history = []
        alternate = name == "SXD" and sxd_equations == "orca7"
        if alternate:
            from ._mr_eom_sxd import (
                SXDQuadratic,
                closed_creation_difference,
                single_active_difference,
            )

            w, o, v = self.nc, slice(None, self.no), slice(self.no, None)
            single = self.no == w + 1 and abs(g.d[w, w] - 0.5) < 1e-12
            if single:
                fock, interaction = km[1][g.ia], km[2][g.iab]
            else:
                quadratic = SXDQuadratic(g, km, self.no)
        for it in range(1, maxiter + 1):
            one[m1], two[m2] = x[:n1], x[n1:]
            out = self._transform(h, one, two, name)
            km_residual = None
            if alternate:
                r = out[2][g.iab]
                km_residual = float(np.max(abs(r[m2]), initial=0.0))
                if single:
                    q = single_active_difference(fock, interaction, two, self.nc)
                    r[v, w, o, o] -= q
                    r[w, v, o, o] -= q.swapaxes(1, 2)
                else:
                    q = quadratic.difference(two[v, o, o, o])
                    r[v, o, o, o] -= q
                    r[o, v, o, o] -= q.transpose(1, 0, 3, 2)
                out[2] = g.two(r)
            r1, r2 = g.projected(out), project(out[2][g.iab])
            err = np.max(abs(pack(r1, r2)), initial=0.0)
            if it == 1:
                initial_residual = float(err)
            if not np.isfinite(err):
                raise RuntimeError(f"MR-EOM {name} residual diverged")
            if not iterative or err < tol:
                if alternate and single:
                    # This unprojected block is needed only by the final operator.
                    c = slice(None, w)
                    q = closed_creation_difference(fock, interaction, two, self.nc)
                    r[v, c, o, o] -= q
                    r[c, v, o, o] -= q.transpose(1, 0, 3, 2)
                    out[2] = g.two(r)
                unprojected = None
                if null.size:
                    unprojected = float(
                        np.max(abs(pack(r1, out[2][g.iab])), initial=0.0)
                    )
                return out, Step(
                    name,
                    iterative,
                    it,
                    float(err),
                    float(out[0][0]),
                    one,
                    two,
                    null.shape[1],
                    initial_residual,
                    initial_norm2,
                    sxd_equations if name == "SXD" else None,
                    km_residual,
                    unprojected,
                )
            if it == maxiter:
                break
            ds, dt = self.den.step(r1 @ self.inverse_d, r2, m1, m2)
            x = _diis(history, x, pack(ds, project(dt)), diis_space)
        raise RuntimeError(
            f"MR-EOM {name} did not converge in {maxiter} iterations "
            f"(residual {err:.3g})"
        )

    def symmetrize(self, km, level="SXD", *, u_input=None):
        """Hermitize and impose the vertex symmetry of two-electron integrals."""
        f = km[1][self.g.ia]
        w = km[2][self.g.iab]
        o, v = slice(None, self.no), slice(self.no, None)
        if u_input is not None:
            if level != "U":
                raise ValueError("The U midpoint requires the U step")
            # The active exchange block couples 1h to 1p. Average before
            # enforcing Hermiticity and vertex symmetry, outside the solver.
            a, c = slice(self.nc, self.no), slice(None, self.nc)
            pre = u_input[2][self.g.iab[v, a, a, c]]
            w[v, a, a, c] = 0.5 * (pre + w[v, a, a, c])
            w[a, v, c, a] = w[v, a, a, c].transpose(1, 0, 3, 2)
        h = 0.5 * (f + f.T)
        b = 0.5 * (w + w.transpose(2, 3, 0, 1))
        # At most one virtual electron occurs in the EOM space. Complete
        # the absent vv/oo block from the exchange block before averaging.
        b[v, v, o, o] = b[v, o, o, v].swapaxes(1, 3)
        b[o, o, v, v] = b[o, v, v, o].swapaxes(1, 3)
        if level != "T":
            # Preserve the decoupled 1h1p and 2h1p matrix elements.
            h[v, o], h[o, v] = f[v, o], f[v, o].T
            b[v, o, o, o] = w[v, o, o, o]
            b[o, v, o, o] = w[o, v, o, o]
            b[o, o, v, o] = w[v, o, o, o].transpose(2, 3, 0, 1)
            b[o, o, o, v] = w[o, v, o, o].transpose(2, 3, 0, 1)
        w = (2 * b + b.swapaxes(0, 2) + b.swapaxes(1, 3)) * 0.25
        return [km[0], self.g.one(h), self.g.two(w)]
