"""Spin-free active channels and the projected Dyall equations.

For each class take one model with distinct external indices. Resolve
permutation symmetry *before* diagonalizing the metric and H_act. Then
a change of local orbital basis acts only on external indices, and the
same active channels can be used for every pair, including i=i or a=a.
"""
from dataclasses import dataclass

import numpy as np

from . import caspt2_gpu as cas
from . import fic_mrci as fic
from .fic_nevpt2_gpu import _dyall_terms


def host_strings(ci, h, g, n, ne):
    """CPU version of the folded Dyall strings of caspt2_gpu.

    Contract Y_fx = sum_y E_xy sum_wz (wz|fy) E_wz before forming
    <E E Y>. This avoids the active four-body density. Keep explicit
    H|0> strings so that residual CI errors affect both backends alike.
    """
    s = fic._Strings(ci, h, g, n, ne, np)
    strings = {tuple(k): s(tuple(k)) for k in ('E', 'EE', 'EEE', 'H', 'HE', 'HEE',
                                                'EHE', 'EHEE')}
    t = s._right(('E',)).reshape(n*n, -1)
    w = (g.reshape(n*n, n*n).T @ t).reshape(n, n, *ci.shape)
    y = np.zeros_like(w)
    for x in range(n):
        for j in range(n):
            y[:, x] += s.sp.apply(x, j, w[:, j])
    left = s._right(('E', 'E')).reshape(n**4, -1)
    eey = (left @ y.reshape(n*n, -1).T).reshape((n,) * 6)
    strings['E', 'E', 'Y'] = eey.transpose(3, 2, 1, 0, 4, 5)
    return strings


@dataclass
class Channels:
    shifts: np.ndarray
    project: np.ndarray
    parity: np.ndarray
    holes: int
    particles: int

    def by_energy(self):
        """Group the two exchange parities of a Koopmans root.

        Exactly degenerate roots share a density. Selecting their PNOs
        separately would depend on the arbitrary eigenvectors.
        """
        order = np.argsort(self.shifts)
        for k in np.split(order, np.where(np.diff(self.shifts[order]) > 1e-9)[0] + 1):
            if len(k):
                yield Channels(self.shifts[k], self.project[k], self.parity[k],
                               self.holes, self.particles)


def channels(cls, strings, h, g, e_act, thresh, backend):
    """Active energies relative to the reference and the map W^T S.

    S and B are evaluated on a tiny model with at most two holes and
    two particles using the same active strings as FIC-NEVPT2.
    """
    nc, nv = cas._MODEL[cls]
    n = len(h)
    xp = cas.cp if backend == 'gpu' else np
    data = cas._model_data(cls, n, strings, h_act=h, g_act=g, eh=e_act, xp=xp)
    s, b = cas._model_blocks(cls, data, _dyall_terms, e_act)
    pair = cas._subcases(cls, n, nc, nv)[0]
    ix = [(p, idx[:, 0]) for p, idx, _, _ in pair.groups]

    def matrix(blocks):
        x = np.block([[blocks[p, q][np.ix_(i, j)] for q, j in ix] for p, i in ix])
        return .5 * (x + x.T)
    s, b = matrix(s), matrix(b)
    # B/F exchange two active labels. In E/G/H exchange permutes the
    # two raw operator groups instead. H has equal hole and particle parity.
    eye = np.eye(len(s))
    projectors = [(1, eye)]
    if max(nc, nv) == 2:
        perm = (np.arange(n*n).reshape(n, n).T.ravel() if cls in 'BF'
                else np.roll(np.arange(len(s)), len(s) // 2))
        i = np.arange(len(s))
        projectors = []
        for sign in (1, -1):
            k = i[i <= perm] if sign == 1 else i[i < perm]
            x = eye[:, k] + sign * eye[:, perm[k]]
            projectors.append((sign, x / np.linalg.norm(x, axis=0)))
    energies, maps, parity = [], [], []
    for sign, p in projectors:
        w, u = np.linalg.eigh(p.T @ s @ p)
        keep = w > thresh
        t = (p @ u[:, keep]) / np.sqrt(w[keep])
        e, v = np.linalg.eigh(t.T @ b @ t)
        energies.append(e)
        maps.append((t @ v).T @ s)
        parity.extend([sign] * len(e))
    # For ordered external indices the normalization includes 1/sqrt(p! q!).
    # On a diagonal the raw positive-parity function has sqrt(2) times
    # its distinct-index norm, cancelling that factor on the repeated axis.
    scale = np.sqrt(max(nc, 1) * max(nv, 1))
    return Channels(np.concatenate(energies), np.vstack(maps) / scale,
                    np.asarray(parity), nc, nv)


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

    def density(self):
        """Two-particle density in orthonormal exchange channels."""
        t = self.rhs / self.diag
        return 2. * np.einsum('rab,rcb->ac', t, t)

    def energy(self):
        return -float((self.rhs.ravel() / self.diag.ravel()) @ self.rhs.ravel())

    def sc_energy(self):
        """One state per ordered external tuple for a screened dipole tail."""
        w = self.rhs**2
        num = w.sum(axis=0)**2
        den = (w * self.diag).sum(axis=0)
        return -float(np.divide(num, den, out=np.zeros_like(num), where=den > 0.).sum())


class Equation:
    """One class in a direct sum of local spaces. Only i <= j is stored."""

    def __init__(self, cls, model, fc):
        self.cls = cls
        self.model = model
        self.fc = fc
        self.blocks = {}
        self.correction = 0.
        self.screened = 0.
        self.ranks = {}

    def _block(self, key, domain, rhs):
        e = self.model.shifts - sum(self.fc[k, k] for k in key)
        q = self.model.particles
        d = e
        if q == 1:
            d = e[:, None] + domain.eps
        if q == 2:
            d = e[:, None, None] + domain.eps[:, None] + domain.eps
        if d.size and d.min() <= 0:
            raise ValueError(f'nonpositive Dyall denominator in class {self.cls} {key}')
        return Block(key, domain, rhs, d)

    def trial(self, key, domain, raw, bound=False):
        """Map the coefficients of H|0> into normalized active channels."""
        q = self.model.particles
        shape = (domain.size,) * q if q else ()
        transform = abs(self.model.project) if bound else self.model.project
        b = transform @ raw.reshape(transform.shape[1], -1)
        b = b.reshape((len(b),) + shape) * np.sqrt(_weight(key))
        if len(key) == 2 and key[0] == key[1]:
            b[self.model.parity < 0] = 0.
        return self._block(key, domain, b)

    def keep(self, trial, domain=None):
        """Assemble the projected source. Record the semicanonical tail."""
        key = trial.key
        block = trial
        if domain is not None and domain is not trial.domain:
            u = trial.domain.u.T @ domain.u
            b = _project(trial.rhs, u, self.model.particles)
            block = self._block(key, domain, b)
            # Project both the exchange integrals and the PAO amplitudes.
            # Rebuilding a diagonal solution after projection changes the
            # tail because projection and taking the inverse do not commute.
            t = _project(-trial.rhs / trial.diag, u, self.model.particles)
            self.correction += trial.energy() - float(np.vdot(b, t))
        if trial.domain is not None:
            self.ranks[key] = (trial.domain.size, block.domain.size)
        if block.rhs.size:
            self.blocks[key] = block

    def _links(self):
        """Off-diagonal core Fock elements in the packed pair basis."""
        links = []
        for key in self.blocks:
            for axis, i in enumerate(key):
                for k, f in enumerate(self.fc[i]):
                    if i == k or f == 0:
                        continue
                    ix = key[:axis] + (k,) + key[axis+1:]
                    other = tuple(sorted(ix))
                    if other not in self.blocks:
                        continue
                    factor = -f * np.sqrt(_weight(key) / _weight(other))
                    links.append((key, other, factor, ix != other))
        return links

    def solve(self, tol, max_cycle):
        """Preconditioned CG with the semicanonical solution as the start.

        The projected equation is A t = -v. Overlaps S_ij,kl = U_ij^T U_kl
        are made on demand so there is no table of all pairwise overlaps.
        """
        if not self.blocks:
            return 0., 0, 0., 0.
        sections, offset = {}, 0
        for key, block in self.blocks.items():
            sections[key] = slice(offset, offset + block.rhs.size)
            offset += block.rhs.size
        rhs = np.concatenate([block.rhs.ravel() for block in self.blocks.values()])
        diag = np.concatenate([block.diag.ravel() for block in self.blocks.values()])
        links = self._links()
        q = self.model.particles
        signs = self.model.parity.reshape((-1,) + (1,) * q)

        def apply(x):
            y = diag * x
            for key, other, f, exchange in links:
                a, b = self.blocks[key], self.blocks[other]
                z = x[sections[other]].reshape(b.rhs.shape)
                if q and a.domain is not b.domain:
                    z = _project(z, b.domain.u.T @ a.domain.u, q)
                if exchange:
                    z = signs * z
                y[sections[key]] += f * z.ravel()
            return y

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
                    return float(x @ (rhs - r)), cycle, norm, float(x @ x)
                p = r / diag
                rz = r @ p
            if cycle == max_cycle:
                break
            ap = apply(p)
            curvature = p @ ap
            if not curvature > 0:
                raise ValueError(f'nonpositive Dyall curvature in class {self.cls}')
            alpha = rz / curvature
            x += alpha * p
            r -= alpha * ap
            z = r / diag
            next_rz = r @ z
            p = z + (next_rz / rz) * p
            rz = next_rz
        raise RuntimeError(f'class {self.cls} failed to converge after {max_cycle} iterations '
                           f'(residual {np.linalg.norm(r):.2e})')
