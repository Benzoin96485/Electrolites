"""Spin-resolved QRO/ROHF pair amplitudes and UCCSD occupied strips."""
from dataclasses import dataclass, replace
from functools import lru_cache, partial

import numpy as np
from pyscf import lib

from ._local_eom_pair_reference import _mp2_row
from ._local_eom_panels import Panels
from ._local_eom_ri_factors import _pair, contract
from ._local_eom_space import _integer
from ._local_ueom_pno import _amplitudes, _inputs, _ov_factors, _space
from ._local_ueom_ri_factors import Dressed


_SPINS = ((0, 0), (0, 1), (1, 1))


def _integrals(ov, s, t, i):
    g = _pair(ov[s][:, i], ov[t]).transpose(1, 0, 2)
    return g-g.swapaxes(1, 2) if s == t else g


@dataclass(frozen=True)
class PairReference:
    """Actual open-shell determinant with spin-specific virtual PNO frames.

    The beta virtual space includes the SOMOs in the pair domain.
    Only independent oriented coefficient matrices are stored. cc is
    the fitted integral provider. Treat these arrays as read only.
    """
    cc: object
    occupied: tuple
    blocks: dict
    amplitudes: dict
    singles: tuple
    strong: np.ndarray
    missing: str
    e_reference: float
    e_corrected: float
    _fock: tuple
    _ov: tuple

    @property
    def amplitude_bytes(self):
        return sum(a.nbytes for a in self.singles)+sum(a.nbytes for a in self.amplitudes.values())

    @property
    def frame_bytes(self):
        return (sum(u.nbytes for u in self.occupied)
                + sum(x.nbytes for (i, j, _), x in self.blocks.items() if i <= j))

    def local_space(self, spin, *, sector='IP'):
        """Use the retained spectator frames or diagonal-pair particle frames."""
        o, v = zip(*(x.shape for x in self.singles))
        return _space(self, o, v, spin, sector)

    def full_space(self, spin, *, sector='IP'):
        """Complete one active spin sector in the ground occupied frame."""
        o, v = zip(*(x.shape for x in self.singles))
        return _space(self, o, v, spin, sector, full=True)

    def doubles(self, s, t, i):
        """Return T2[i,j,a,b] for fixed i, in the spin order (s,t,s,t)."""
        if s not in (0, 1) or t not in (0, 1):
            raise ValueError('expected spin indices 0 or 1')
        n, v = self.singles[s].shape
        m, w = self.singles[t].shape
        if _integer(i, 'occupied index', 0) >= n:
            raise IndexError('occupied index out of range')
        panel = np.zeros((m, v, w))
        present = self.strong[i, :m]
        if self.missing == 'mp2' and not present.all():
            a = self._ov[s], self._fock[s], self.occupied[s]
            b = self._ov[t], self._fock[t], self.occupied[t]
            panel[~present] = _mp2_row(a, b, i, ~present, s == t)
        for j in np.flatnonzero(present):
            if s == t and i == j:
                continue
            a, x, b = self._factors(s, t, i, j)
            panel[j] = a @ x @ b.T
        return panel

    def _factors(self, s, t, i, j):
        if s > t or (s == t and i < j):
            x = self.amplitudes[t, s, j, i].T
        else:
            x = self.amplitudes[s, t, i, j]
        return self.blocks[i, j, s], x, self.blocks[i, j, t]

    def _energy(self):
        ov = [u.T @ a for u, a in zip(self.occupied, self._ov)]
        value = float(self.cc._scf.e_tot)
        for u, f, t in zip(self.occupied, self._fock, self.singles):
            n = len(u)
            value += np.sum((u.T @ f[:n, n:])*t)
        for s, t in _SPINS:
            for i in range(len(self.occupied[s])):
                g = _integrals(ov, s, t, i)
                d = self.doubles(s, t, i)
                x = self.singles[s][i, :, None]*self.singles[t][:, None, :]
                if s == t:
                    d *= .25
                    x *= .5
                value += np.einsum('jab,jab->', g, d+x)
        if not np.isfinite(value):
            raise RuntimeError('nonfinite unrestricted pair energy')
        return float(value)


def from_dlpno(solver, *, missing='mp2', tile=32):
    """Read a completed QRO/ROHF DLPNO-CCSD solver without a global spin T2.

    Weak pairs use the semicanonical RI-MP2 equations or are omitted
    with missing='zero'. The occupied determinant is never reoptimized.
    """
    if missing not in ('zero', 'mp2'):
        raise ValueError("missing must be 'mp2' or 'zero'")
    tile = _integer(tile, 'tile')
    obj, cc, strong, u, raw, blocks, singles = _inputs(solver, reuse_fock=True)
    amplitudes = {}
    for s, t in _SPINS:
        for i in range(len(u[s])):
            for j in range(i if s == t else len(u[t])):
                if not strong[i, j]:
                    continue
                a = blocks[i, j, s].T @ raw[i, j, s]
                b = blocks[i, j, t].T @ raw[i, j, t]
                x = a @ _amplitudes(obj, i, j, s, t) @ b.T
                amplitudes[s, t, i, j] = .5*(x-x.T) if s == t else x
    fock, ov = _ov_factors(cc, tile, (obj.Fa_ao, obj.Fb_ao))
    ref = PairReference(cc, u, blocks, amplitudes, singles, strong, missing,
                        np.nan, float(cc._scf.e_tot+obj.e['ccsd']), fock, ov)
    return replace(ref, e_reference=ref._energy())


def _panels(occupied, source):
    # A column shares the cached row of its spin-reversed partner.
    make = {(s, t): lru_cache(maxsize=1)(partial(source, s, t))
            for s in (0, 1) for t in (0, 1)}
    return {(s, t): Panels(len(occupied[s]), fn, partner=make[t, s], m=len(occupied[t]))
            for (s, t), fn in make.items()}


class PairDressed(Dressed):
    def __init__(self, reference, mo, sector, tile):
        self.reference = reference
        u = self.u = reference.occupied
        ov = self.ov = [r.T @ x for r, x in zip(u, reference._ov)]
        aux = len(ov[0])
        oo, vv, co, cv = [], [], [], []
        for c, r, t in zip(mo, u, reference.singles):
            n, v = t.shape
            oo.append(np.empty((aux, n, n)))
            vv.append(np.empty((aux, v, v)))
            co.append(c[:, :n] @ r)
            cv.append(c[:, n:])
        end = 0
        for block in reference.cc.with_df.loop(blksize=tile):
            start, end = end, end+len(block)
            ao = lib.unpack_tril(block)
            for s in (0, 1):
                oo[s][start:end] = co[s].T @ ao @ co[s]
                vv[s][start:end] = cv[s].T @ ao @ cv[s]
        if end != aux:
            raise RuntimeError('incomplete spin RI factors for the pair Hamiltonian')
        self._d = _panels(u, reference.doubles)
        self._g = _panels(u, partial(_integrals, ov))
        self._dress(oo, ov, vv, reference.singles, reference._fock, recycle_tile=tile)

    def g(self, s, t):
        return self._g[s, t]

    def d(self, s, t):
        return self._d[s, t]

    def _mixed_link(self, x, y, i, exchange, left):
        """Absorb the Coulomb terms into j and project the remaining exchange."""
        ov, ref = self.ov, self.reference
        s, t = (x, y) if exchange else (y, x)
        if left:
            g = _pair(ov[y], ov[s][:, i])
            if exchange:
                return contract('naf,mnfe->mae', g, self.d(x, y))
            direct = _pair(self.j[x], ov[y][:, i]).swapaxes(1, 2)
            return direct-contract('naf,mnef->mae', g, self.d(x, y))

        width = ov[y].shape[-1] if exchange else ov[x].shape[-1]
        out = np.zeros((len(self.u[x]), ov[y].shape[-1], width))
        for n in range(len(self.u[t])):
            if s == t and n == i:
                continue
            if ref.strong[i, n]:
                q, m, r = ref._factors(s, t, i, n)
                a, b = (q @ m, r) if exchange else (r @ m.T, q)
                z = contract('Pmk,Pe->mke', ov[x] @ a, ov[t][:, n])
                out += b @ z
            elif ref.missing == 'mp2':
                d = self.d(s, t)[i, n]
                z = ov[x] @ (d if exchange else d.T)
                out += contract('Pma,Pe->mae', z, ov[t][:, n])
        if exchange:
            return out
        return _pair(ov[x], self.j[y][:, i]).swapaxes(1, 2)-out

    def _occupied_correlation(self, s, t, i, j, left):
        """Contract the strong pair in its own PNOs before summing over RI.

        For equal spins the antisymmetry of D already supplies the
        exchange part and cancels the one-half coefficient.
        """
        ref, a, b = self.reference, self.ov[s], self.ov[t]
        if s == t and i == j:
            return 0.
        if left:
            g = a[:, i].T @ b[:, j]
            return contract('klef,ef->kl', self.d(s, t), g)
        if ref.strong[i, j]:
            q, d, r = ref._factors(s, t, i, j)
            return contract('Pkc,Plc->kl', a @ (q @ d), b @ r)
        if ref.missing == 'zero':
            return 0.
        return contract('Pkc,Plc->kl', a @ self.d(s, t)[i, j], b)

    def _strip(self, s, t, rows, amplitudes, tile):
        """Direct mixed links in local T2 or RI coordinates."""
        if amplitudes:
            ref = self.reference
            n, v = ref.singles[t].shape
            y = np.zeros((len(rows), n, v))
            for i in range(len(self.u[s])):
                mask = ref.strong[i, :n]
                for j in np.flatnonzero(mask):
                    if s == t and i == j:
                        continue
                    q, d, r = ref._factors(s, t, i, j)
                    y[:, j] += ((rows[:, i] @ q) @ d) @ r.T
                if ref.missing == 'mp2' and not mask.all():
                    y[:, ~mask] += contract('re,nef->rnf', rows[:, i], self.d(s, t)[i][~mask])
            return y
        a, b = self.ov[s], self.ov[t]
        y = contract('rP,Pnf->rnf', contract('rme,Pme->rP', rows, a), b)
        if s == t:
            for start in range(0, len(a), tile):
                z = a[start:start+tile]
                u = contract('rme,Pne->rPnm', rows, z)
                y -= contract('rPnm,Pmf->rnf', u, z)
        return y
