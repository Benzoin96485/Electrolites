"""Spin-conserving RI blocks for local IP/EA-EOM-UCCSD.

Every two-spin T2 and G block is stored in paired order (s,t,s,t).
Use antisymmetry to recover crossed orders. No spin-orbital zero
blocks or three- and four-virtual integral tensors are needed.
"""
import numpy as np
from pyscf import lib
from pyscf.cc import dfuccsd

from ._local_eom_panels import project
from ._local_eom_ri_factors import _pair, contract
from ._local_eom_space import _array, _rotate


class Factors:
    """Active-space Fock matrices and three-index factors of the UCCSD run."""

    def __init__(self, cc, mo, gpu):
        if gpu:
            if not (hasattr(cc, '_build_ints') and hasattr(cc, '_fao')):
                raise TypeError('use Electrolites DFUCCSD on GPU')
            fit = cc._build_ints()
            self.b = [{k: _array(x, 'RI factors').transpose(2, 0, 1) for k, x in b.items()}
                      for b in fit.B]
            fock = [_array(x, 'Fock') for x in cc._fao]
        else:
            if not isinstance(cc, dfuccsd.DFUCCSD):
                raise TypeError('use PySCF DFUCCSD or a fitted PNO reconstruction')
            mf = cc._scf
            dm = mf.make_rdm1(cc.mo_coeff, cc.mo_occ)
            fock = mf.get_fock(dm=dm, vhf=mf.get_veff(cc.mol, dm))
            fit = cc.with_df
            naux = fit.get_naoaux()
            self.b = []
            for c, no in zip(mo, cc.nocc):
                nv = c.shape[1]-no
                self.b.append(dict(oo=np.empty((naux, no, no)),
                                   ov=np.empty((naux, no, nv)),
                                   vv=np.empty((naux, nv, nv))))
            end = 0
            for block in fit.loop():
                first, end = end, end+len(block)
                a = lib.unpack_tril(block)
                for c, no, b in zip(mo, cc.nocc, self.b):
                    z = c.T @ a @ c
                    b['oo'][first:end] = z[:, :no, :no]
                    b['ov'][first:end] = z[:, :no, no:]
                    b['vv'][first:end] = z[:, no:, no:]
            if end != naux:
                raise RuntimeError('incomplete DF three-index tensor')
        self.fock = [c.T @ f @ c for c, f in zip(mo, fock)]
        self.t1 = [_array(t, 'T1') for t in cc.t1]
        self.t2 = [_array(d, 'T2') for d in cc.t2]


def _two_spin(array, s, t):
    a = array[s+t]
    return a.transpose(1, 0, 3, 2) if s > t else a


def _oovv(a, b):
    g = _pair(a, b).transpose(0, 2, 1, 3)
    if a is b:
        return g - g.swapaxes(2, 3)
    return np.ascontiguousarray(g)


class Dressed:
    """Transform each three-index factor by T1, then add connected T2 terms."""

    def __init__(self, fit, u):
        self.u = u
        t = [z.T @ v for z, v in zip(u, fit.t1)]
        oo = [z.T @ b['oo'] @ z for z, b in zip(u, fit.b)]
        ov = self.ov = [z.T @ b['ov'] for z, b in zip(u, fit.b)]
        vv = [b['vv'] for b in fit.b]
        self._g, self._d = [], []
        for s, w in ((0, 0), (0, 1), (1, 1)):
            self._g.append(_oovv(ov[s], ov[w]))
            self._d.append(np.ascontiguousarray(_rotate(fit.t2[s+w], u[s], u[w])))
        self._dress(oo, ov, vv, t, fit.fock)

    def _dress(self, oo, ov, vv, t, fock, *, recycle_tile=None):
        """Common spin dressing for global arrays and occupied panels."""
        u = self.u
        o = tuple(map(len, u))
        self.f, self.fo, self.fv = [], [], []
        self.z, self.c, self.l, self.j = [], [], [], []
        rho = sum(contract('Pia,ia->P', b, a) for b, a in zip(ov, t))
        for s, (n, a, r, f) in enumerate(zip(o, t, u, fock)):
            z = oo[s] + ov[s] @ a.T
            fov = r.T @ f[:n, n:]
            fo = r.T @ f[:n, :n] @ r + contract('Pmi,P->mi', oo[s], rho)
            fv = f[n:, n:] + contract('Pae,P->ae', vv[s], rho)
            fo -= contract('Pme,Pni,ne->mi', ov[s], oo[s], a)
            fv -= contract('Pme,Paf,mf->ae', ov[s], vv[s], a)
            if recycle_tile is None:
                c = vv[s] - a.T @ ov[s]
            else:
                # Only a private, single-use pair workspace can be recycled.
                c = vv[s]
                for first in range(0, len(c), recycle_tile):
                    sl = slice(first, first+recycle_tile)
                    c[sl] -= a.T @ ov[s][sl]
            # Store the vo block with its occupied index first.
            dressed = ov[s] + (c @ a.T).swapaxes(1, 2) - oo[s].swapaxes(1, 2) @ a
            j = dressed.copy()
            for w in (0, 1):
                g, d = self.g(s, w), self.d(s, w)
                weight = .5 if s == w else 1.
                j += contract('Pne,jnbe->Pjb', ov[w], d)
                fov += contract('mnef,nf->me', g, t[w])
                fo += weight*contract('mnef,inef->mi', g, d)
                fv -= weight*contract('mnef,mnaf->ae', g, d)
            self.f.append(fov)
            self.fo.append(fo + fov @ a.T)
            self.fv.append(fv - a.T @ fov)
            self.c.append(c)
            self.z.append(z)
            self.l.append(dressed)
            self.j.append(j)

    def d(self, s, t):
        return _two_spin(self._d, s, t)

    def g(self, s, t):
        return _two_spin(self._g, s, t)

    def link(self, x, y, i, *, exchange=False, left=False):
        """W[m,a,e,i] panels. Direct spins (x,y,x,y), exchange (x,y,y,x).

        The adjoint exchanges the bra and ket fields of each dressed
        factor and the roles of G and T2.
        """
        if exchange or x == y:
            z = self.z[x][:, i] if left else self.z[x][:, :, i]
            c = self.c[y].swapaxes(1, 2) if left else self.c[y]
            w = -_pair(z, c)
            if x != y:
                return w+self._mixed_link(x, y, i, True, left)
        a = self._mixed_link(x, y, i, False, left)
        return w+a if x == y else a

    def _mixed_link(self, x, y, i, exchange, left):
        g, d = (self.d, self.g) if left else (self.g, self.d)
        if exchange:
            return contract('mnfe,nfa->mae', g(x, y), d(x, y)[i])
        ov, dressed = (self.l, self.ov) if left else (self.ov, self.l)
        a = _pair(ov[x], dressed[y][:, i]).swapaxes(1, 2)
        for r in (0, 1):
            a += contract('mnef,naf->mae', g(x, r), d(y, r)[i])
        return a

    def occupied(self, s, t, i, j, left=False):
        """Scalar coefficients for one target IP pair, including -P(ij) Foo."""
        if left:
            x, y = self.z[s][:, i], self.z[t][:, j]
            a, b = self.fo[s][i], self.fo[t][j]
        else:
            x, y = self.z[s][:, :, i], self.z[t][:, :, j]
            a, b = self.fo[s][:, i], self.fo[t][:, j]
        w = x.T @ y
        w[:, j] -= a
        w[i, :] -= b
        if s == t:
            w -= w.T.copy()
        return w+self._occupied_correlation(s, t, i, j, left)

    def _occupied_correlation(self, s, t, i, j, left):
        g, d = (self.d(s, t), self.g(s, t)) if left else (self.g(s, t), self.d(s, t))
        return (.5 if s == t else 1.)*contract('klef,ef->kl', g, d[i, j])

    def ip12(self, s, t, i, j):
        """Singles rows, doubles columns. IP singles remain canonical."""
        a = self.z[s][:, i].T @ self.ov[t][:, j]
        a[i] -= self.f[t][j]
        if s == t:
            a -= self.z[s][:, j].T @ self.ov[t][:, i]
            a[j] += self.f[s][i]
        return self.u[s] @ a

    def ip21(self, s, t, i, j, tile, *, q):
        """W[m,b,i,j] projected on the particle q in auxiliary batches."""
        z, w = self.z[s], self.z[t]
        d = self.d(s, t)
        y = z[:, :, i].T @ self.j[t][:, j] + self.f[s] @ d[i, j]
        if s == t:
            y -= z[:, :, j].T @ self.j[s][:, i]
        y = y @ q
        a, b = d[:, j] @ q, d[i] @ q
        for first in range(0, len(z), tile):
            p = slice(first, first+tile)
            x = d[i, j] @ (q.T @ self.c[t][p]).swapaxes(1, 2)
            x -= contract('Pn,neb->Peb', z[p, :, i], a)
            x -= contract('Pn,neb->Peb', w[p, :, j], b)
            y += contract('Pme,Peb->mb', self.ov[s][p], x)
        return y.T @ self.u[s].T

    def ip21_rows(self, s, singles):
        """Project W[m,b,i,j] on a few singles rows before restoring b."""
        r = singles @ self.u[s]
        z, f, ov = r @ self.z[s], r @ self.f[s], r @ self.ov[s]
        flat = ov.reshape(len(ov), -1).T

        def cross(t, i):
            # Keep the other hole free only for this target. Storing
            # all such panels would cost roots x v x o^2 elements.
            x = flat @ self.z[t][:, :, i]
            return x.reshape(*ov.shape[1:], -1)

        def apply(t, i, j):
            d = self.d(s, t)
            y = z[:, :, i].T @ self.j[t][:, j] + f @ d[i, j]
            if s == t:
                y -= z[:, :, j].T @ self.j[s][:, i]
            # Keep C in Pbe order and the temporary at P x roots x v.
            y += np.einsum('Pre,Pbe->rb', ov @ d[i, j], self.c[t])
            y -= contract('ren,neb->rb', cross(s, i), d[:, j])
            y -= contract('ren,neb->rb', cross(t, j), d[i])
            return y
        return apply

    def direct_strip(self, x, y, rows, left, tile):
        """Direct W links with one shared hole and a free target hole."""
        ov, dressed = (self.l, self.ov) if left else (self.ov, self.l)
        a = contract('rP,Pia->ria', contract('rme,Pme->rP', rows, ov[x]), dressed[y])
        for r in (0, 1):
            u = self._strip(x, r, rows, left, tile)
            a += self._strip(r, y, u, not left, tile)
        if x == y:
            z = self.z[x].swapaxes(1, 2) if left else self.z[x]
            c = self.c[y].swapaxes(1, 2) if left else self.c[y]
            for first in range(0, len(z), tile):
                p = slice(first, first+tile)
                strip = contract('Pmi,rme->rPie', z[p], rows)
                a -= contract('rPie,Pae->ria', strip, c[p])
        return a

    def _strip(self, s, t, rows, amplitudes, tile):
        factor = self.d(s, t) if amplitudes else self.g(s, t)
        return contract('rme,mnef->rnf', rows, factor)

    def ea12(self, s, t, i, q=None, r=None, m=None):
        """EA singles rows and two outgoing particle legs, before packing.

        Supply (q,r) for local particles, or m for a batch of singles.
        """
        if m is None:
            a, b = self.c[s] @ q, self.ov[t][:, i] @ r
            f, overlap = self.f[t][i] @ r, q
        else:
            a, b = m.T @ self.c[s], self.ov[t][:, i]
            f, overlap = self.f[t][i], m.T
        z = contract('Pac,Pd->acd', a, b) + overlap[:, :, None]*f
        return z-z.swapaxes(1, 2) if s == t else z

    def ea21(self, s, t, i, q=None, r=None, m=None, local_t=None):
        """W[a,b,e,i] with either (a,b) or e projected first."""
        d = self.d(s, t)
        x, y, b = self.c[s], self.c[t], self.ov[s]
        j, f = self.j[t][:, i], self.f[s]
        if m is None:
            x, y, j = q.T @ x, r.T @ y, j @ r
            a, e = q.T @ d[:, i], d[:, i] @ r
            d = project(d, q, r) if local_t is None else local_t
            z = contract('Pae,Pb->abe', x, j)
        else:
            a = e = d[:, i]
            b, f = b @ m, f @ m
            z = contract('Pae,Pb->abe', x @ m, j)
        if s == t:
            z -= z.swapaxes(0, 1).copy()
        h = contract('Pme,Pn->mne', b, self.z[t][:, :, i])
        z += contract('mne,mnab->abe', h, d)
        z -= contract('me,mab->abe', f, d[:, i])
        for k in range(len(a)):
            if m is None:
                pair = x @ e[k] + a[k] @ y.swapaxes(1, 2)
                z -= contract('Pab,Pe->abe', pair, b[:, k])
            else:
                c = contract('Pe,Paf->eaf', b[:, k], x)
                w = c if s == t else contract('Pe,Pbf->ebf', b[:, k], y)
                z -= (c @ e[k] + a[k] @ w.swapaxes(1, 2)).transpose(1, 2, 0)
        return z
