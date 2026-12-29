"""Restricted strong-pair amplitudes and on-demand weak-pair completion."""
from dataclasses import dataclass, replace

import numpy as np
from pyscf import lib

from ._local_eom_panels import Panels
from ._local_eom_pno import _inputs, _reference_ov, _strong_pairs
from ._local_eom_ri_factors import Dressed, _pair, contract
from ._local_eom_space import LocalSpace, _array, _integer, _sector


def _eri(ov, k):
    """Return G[k,l,a,b] for fixed k. No four-index ERIs are retained."""
    return _pair(ov[:, k], ov).transpose(1, 0, 2)


def _spin(g):
    return 2*g-g.swapaxes(1, 2)


def _mp2_row(x, y, i, missing, antisymmetric=False):
    """Semicanonical MP2 in one requested LMO row, allowing distinct spins."""
    a, f, u = x
    b, g, w = y
    n, v = a.shape[1:]
    m, r = b.shape[1:]
    ex, ey = f.diagonal(), g.diagonal()
    dx = ex[:n, None]-ex[None, n:]
    dy = ey[:m, None]-ey[None, m:]
    panel = np.zeros((m, v, r))
    for k, weight in enumerate(u[:, i]):
        if weight != 0.:
            values = _pair(a[:, k], b).transpose(1, 0, 2)
            values /= dx[k, :, None]+dy[:, None, :]
            panel += weight*values
    if antisymmetric:
        panel -= panel.swapaxes(1, 2).copy()
    return (w[:, missing].T @ panel.reshape(m, -1)).reshape(-1, v, r)


@dataclass(frozen=True)
class PairReference:
    """Fixed CCSD amplitudes in independent local PNO frames.

    cc supplies fitted AO integrals, occupations and memory settings.
    Its global amplitudes are deliberately unset. Treat all arrays as
    read only, also when reusing the reference across several problems.
    """
    cc: object
    occupied: np.ndarray
    blocks: tuple
    amplitudes: tuple
    singles: np.ndarray
    strong: np.ndarray
    represented: np.ndarray
    missing: str
    e_reference: float
    e_corrected: float
    _fock: np.ndarray
    _ov: np.ndarray

    @property
    def amplitude_bytes(self):
        """Independent T1 and T2 coefficients, excluding the PNO frames."""
        n = len(self.occupied)
        return self.singles.nbytes+sum(self.amplitudes[i*n+j].nbytes for i in range(n)
                                       for j in range(i, n) if self.strong[i, j])

    @property
    def frame_bytes(self):
        """Occupation rotation and independent PNO frames."""
        n = len(self.occupied)
        return self.occupied.nbytes+sum(self.blocks[i*n+j].nbytes for i in range(n)
                                       for j in range(i, n))

    def local_space(self, sector):
        """Strong-pair IP or diagonal-pair EA virtual frames."""
        sector = _sector(sector)
        n = len(self.occupied)
        blocks = self.blocks if sector == 'IP' else self.blocks[::n+1]
        return LocalSpace(sector, self.occupied, blocks)

    def full_space(self, sector):
        """Complete active excitations in the ground occupied frame."""
        sector = _sector(sector)
        n, v = self.singles.shape
        blocks = (np.eye(v),)*(n*n if sector == 'IP' else n)
        return LocalSpace(sector, self.occupied, blocks)

    def doubles(self, i):
        """One localized T2[i,j,a,b] panel in active virtual coordinates."""
        n, v = self.singles.shape
        if _integer(i, 'occupied index', 0) >= n:
            raise IndexError('occupied index out of range')
        values = np.zeros((n, v, v))
        present = self.strong[i]
        if self.missing == 'mp2' and not present.all():
            x = self._ov, self._fock, self.occupied
            values[~present] = _mp2_row(x, x, i, ~present)
        for j in np.flatnonzero(present):
            q = self.blocks[i*n+j]
            values[j] = q @ self.amplitudes[i*n+j] @ q.T
        return values

    def _energy(self):
        """RHF connected reference energy before any additive corrections."""
        n = len(self.occupied)
        ov = self.occupied.T @ self._ov
        t = self.singles
        e = 2*np.sum((self.occupied.T @ self._fock[:n, n:])*t)
        for i in range(n):
            tau = self.doubles(i)
            tau += t[i, :, None]*t[:, None, :]
            e += np.einsum('jab,jab->', _spin(_eri(ov, i)), tau)
        if not np.isfinite(e):
            raise RuntimeError('nonfinite pair reference energy')
        return float(self.cc._scf.e_tot+e)


def from_dlpno(solver, *, missing='mp2', tile=32):
    """Read RHF DLPNO-CCSD strong pairs directly into local coordinates.

    Weak or eliminated pairs use full RI-MP2 in the LMO basis by default.
    Use missing='zero' to omit these pairs. tile bounds the unpacked
    AO auxiliary panels when the occupied-virtual factors are read.
    """
    if missing not in ('zero', 'mp2'):
        raise ValueError("missing must be 'mp2' or 'zero'")
    tile = _integer(tile, 'tile')
    s, cc, u, pao, strong, represented = _inputs(solver)
    n, v = len(u), len(pao)
    t = np.empty((n, v))
    blocks = [np.empty((v, 0))]*(n*n)
    amplitudes = [None]*(n*n)
    for i, j, raw, values in _strong_pairs(s, pao, strong):
        q, r = np.linalg.qr(raw)
        a = r @ values @ r.T
        if i == j:
            t[i] = raw @ _array(s.T1[i], 'singles')
            a = (a+a.T)*.5
        blocks[i*n+j] = blocks[j*n+i] = q
        amplitudes[i*n+j], amplitudes[j*n+i] = a, a.T
    eris, ov = _reference_ov(cc, tile)
    ref = PairReference(cc, u, tuple(blocks), tuple(amplitudes), t, strong, represented,
                        missing, np.nan, float(cc._scf.e_tot+s.e['ccsd']), eris.fock, ov)
    return replace(ref, e_reference=ref._energy())


class PairDressed(Dressed):
    """Use one occupied row per contraction, including in residual diagnostics."""
    def __init__(self, reference, mo, sector, tile):
        self.reference, self.tile = reference, tile
        u = self.u = reference.occupied
        t = self.t = reference.singles
        n, v = t.shape
        co = mo[:, :n] @ u
        cv = mo[:, n:]
        ov = self.ov = u.T @ reference._ov
        self.oo = np.empty((len(ov), n, n))
        self.vv = np.empty((len(ov), v, v))
        end = 0
        for block in reference.cc.with_df.loop(blksize=tile):
            start, end = end, end+len(block)
            ao = lib.unpack_tril(block)
            self.oo[start:end] = co.T @ ao @ co
            self.vv[start:end] = cv.T @ ao @ cv
        if end != len(ov):
            raise RuntimeError('incomplete RI factors for the pair Hamiltonian')
        d = self.d = Panels(n, reference.doubles, cache=True)
        g = self.g = Panels(n, lambda i: _eri(ov, i), cache=True)
        self.j = Panels(n, lambda i: _spin(g[i]))
        tau = Panels(n, lambda i: d[i]+t[i, :, None]*t[:, None, :])
        self._dress(reference._fock, sector, tau)

    def _partners(self, i):
        if self.reference.missing == 'zero':
            return np.flatnonzero(self.reference.strong[i])
        return range(len(self.t))

    def _column_ab(self, i):
        # Fix l to evaluate all three G*D terms from the same strip.
        a = self.g[i].copy()
        b = _pair(self.oo[:, :, i], self.vv)
        row = self.d[i]
        for partner in self._partners(i):
            d, g = row[partner], self.g[partner]
            a += (2*d-d.T) @ g - d @ g.swapaxes(1, 2)
            b -= d.T @ g.swapaxes(1, 2)
        return a, b

    def _row_ab(self, k):
        g = self.g[k]
        a = g.swapaxes(1, 2).copy()
        b = _pair(self.oo[:, k], self.vv)
        for i in range(len(a)):
            row = self.d[i]
            for partner in self._partners(i):
                d = row[partner]
                a[i] += (2*d-d.T) @ g[partner].T - d @ g[partner]
                b[i] -= d.T @ g[partner]
        return a, b

    def _apply_g(self, x, swap=False):
        """G acting on occupied-virtual vectors, contracting the RI legs first."""
        xp = getattr(self, 'xp', np)
        ein = contract if xp is np else xp.einsum
        if not swap:
            return ein('Pmd,rP->rmd', self.ov, ein('Pkc,rkc->rP', self.ov, x))
        y = xp.zeros_like(x)
        for start in range(0, len(self.ov), self.tile):
            b = self.ov[start:start+self.tile]
            z = ein('Pmc,rkc->rPmk', b, x)
            y += ein('rPmk,Pkd->rmd', z, b)
        return y

    def _apply_d(self, x, swap=False):
        """D times one or several vectors in the strong pair's own frame."""
        y = np.zeros_like(x)
        r, n = self.reference, len(self.t)
        for i in range(n):
            for j in np.flatnonzero(r.strong[i]):
                q = r.blocks[i*n+j]
                a = r.amplitudes[i*n+j]
                y[:, i] += ((x[:, j] @ q) @ (a if swap else a.T)) @ q.T
            if r.missing == 'mp2' and not r.strong[i].all():
                weak = ~r.strong[i]
                d = self.d[i][weak]
                if swap:
                    d = d.swapaxes(1, 2)
                y[:, i] += contract('mad,rmd->ra', d, x[:, weak])
        return y

    def ip_correlation(self, x, left, exchange):
        """Factor the two-body terms of Wovvo and Wovov applied to x."""
        g, d = self._apply_g, self._apply_d
        if exchange:
            return g(d(x, True), True) if left else d(g(x, True), True)
        if left:
            y = d(x)
            return g(x+2*y-d(x, True))-g(y, True)
        y = g(x)
        return y+d(2*y-g(x, True))-d(y, True)
