"""RHF RI factors and occupied-space similarity intermediates for local EOM.

The fitted Hamiltonian is the ground solver's. All occupied labels in
Dressed refer to the same localized frame. Virtual labels remain active
MO indices until projection. No integral with more than two virtual
indices is formed. See docs/M3_LOCAL_EOM_RI.md.
"""
import numpy as np
from pyscf import lib
from pyscf.cc import dfccsd

from . import _local_eom_panels as panels
from ._local_eom_space import _array, _rotate


def contract(expr, *args):
    if any(isinstance(a, panels.Panels) for a in args):
        return panels.contract(expr, args)
    return np.einsum(expr, *args, optimize=True)


def _pair(x, y):
    """Contract the leading auxiliary index."""
    return (x.reshape(len(x), -1).T @ y.reshape(len(y), -1)).reshape(
        x.shape[1:] + y.shape[1:])


class Factors:
    """Read the active three-index Hamiltonian once, without cc.ao2mo()."""

    def __init__(self, cc, mo, gpu):
        if gpu:
            if not (hasattr(cc, '_build_df') and hasattr(cc, '_gscf')):
                raise TypeError('use Electrolites DFCCSD on GPU')
            fit = cc._build_df()
            self.b = _array(fit.B, 'GPU RI factors').transpose(2, 0, 1)
            mf = cc._gscf
            fock = _array(mf.get_fock(dm=mf.make_rdm1()), 'Fock')
        else:
            if not isinstance(cc, dfccsd.RCCSD):
                raise TypeError('use a PySCF DFCCSD reference or fitted PNO reconstruction')
            mf = cc._scf
            dm = mf.make_rdm1(cc.mo_coeff, cc.mo_occ)
            fock = mf.get_fock(dm=dm, vhf=mf.get_veff(cc.mol, dm))
            fit = cc.with_df
            self.b = np.empty((fit.get_naoaux(), mo.shape[1], mo.shape[1]))
            end = 0
            for block in fit.loop():
                first, end = end, end+len(block)
                self.b[first:end] = mo.T @ lib.unpack_tril(block) @ mo
            if end != len(self.b):
                raise RuntimeError('incomplete DF three-index tensor')
        self.fock = mo.T @ fock @ mo
        self.t1 = _array(cc.t1, 'T1')
        self.t2 = _array(cc.t2, 'T2')


class Dressed:
    """One- and two-body blocks with at most two virtual labels.

    The dressed particle factor c[P,a,d] = (ad|P) - t[k,a] (kd|P)
    also supplies the EA three- and four-virtual actions.
    """

    def __init__(self, factors, u, sector):
        self.u = u
        n = len(u)
        t = self.t = u.T @ factors.t1
        d = self.d = np.ascontiguousarray(_rotate(factors.t2, u))
        b = factors.b
        oo = self.oo = u.T @ b[:, :n, :n] @ u
        ov = self.ov = u.T @ b[:, :n, n:]
        vv = self.vv = b[:, n:, n:]
        fock = factors.fock
        # g[klcd] = (kc|ld). Use contiguous spin combinations for GEMMs.
        g = self.g = _pair(ov, ov).transpose(0, 2, 1, 3)
        j = self.j = np.ascontiguousarray(2*g)
        j -= g.swapaxes(2, 3)
        tau = contract('ic,jd->ijcd', t, t)
        tau += d
        self._dress(fock, sector, tau)

    def _dress(self, fock, sector, tau):
        """Shared dressing for global tensors and streamed pair panels."""
        t, d, g, j = self.t, self.d, self.g, self.j
        oo, ov, vv, u = self.oo, self.ov, self.vv, self.u
        n = len(u)
        f = u.T @ fock[:n, n:]
        h = _pair(ov, oo)
        x = self.x = ov @ t.T
        self.f = f + contract('klcd,ld->kc', j, t)
        self.lo = (u.T @ fock[:n, :n] @ u + f @ t.T
                   + contract('klcd,ilcd->ki', j, tau)
                   + 2*contract('lcki,lc->ki', h, t)
                   - contract('kcli,lc->ki', h, t))
        self.lv = (fock[n:, n:] - t.T @ f
                   - contract('klcd,klad->ac', j, tau)
                   + 2*contract('Pii,Pac->ac', x, vv)
                   - contract('Pkc,Pka->ac', ov, t @ vv))
        self.e = h.transpose(2, 0, 3, 1) + contract('ic,klcd->klid', t, g)
        if sector == 'EA':
            self.c = vv - t.T @ ov
            return
        self.z = oo+x
        # W[k,b,i,j]. Contract T1 before T2 in the mixed terms.
        # Limit the (kc|bd) tau[j,i,d,c] scratch with auxiliary panels.
        y = self.y = (2*contract('ldki,ljdb->kbij', h, d)
                      - contract('ldki,jldb->kbij', h, d)
                      - contract('kdli,ljdb->kbij', h, d)
                      - contract('kclj,libc->kbij', h, d)
                      + contract('kc,ijcb->kbij', self.f, d)
                      + h.transpose(3, 1, 2, 0))
        y += contract('kjcb,ic->kbij', g, t)
        y += contract('klid,jlbd->kbij', contract('klcd,ic->klid', j, t), d)
        y -= contract('klid,ljbd->kbij', contract('klcd,ic->klid', g, t), d)
        y += contract('Pki,Pjb->kbij', oo, t @ vv)
        y -= contract('klcj,ilcb->kbij', contract('klcd,jd->klcj', g, t), d)
        for k in range(n):
            y[k] -= contract('lij,lb->bij', self.occupied(k), t)
        for j0 in range(n):
            panel = tau[j0]
            for start in range(0, len(ov), 32):
                sl = slice(start, start+32)
                aux = contract('Pkc,idc->Pkid', ov[sl], panel)
                y[:, :, :, j0] += contract('Pbd,Pkid->kbi', vv[sl], aux)

    def occupied(self, k):
        """One W[k,ell,i,j] slab. The full o^4 block is never assembled."""
        return (contract('Pi,Plj->lij', self.z[:, k], self.z)
                + contract('lcd,ijcd->lij', self.g[k], self.d))

    def column(self, i):
        """All mixed links ending at i, using four o x v x v panels."""
        t = self.t
        a, b = self._column_ab(i)
        wa = (a - contract('la,lkc->kac', t, self.e[:, :, i])
              + contract('Pkc,Pa->kac', self.ov, self.vv @ t[i]))
        wb = (b - contract('kld,lb->kbd', self.e[:, :, i], t)
              + _pair(self.x[:, :, i], self.vv))
        return a, b, wa, wb

    def _column_ab(self, i):
        g, d = self.g, self.d
        a = (g[:, i].transpose(0, 2, 1)
             + contract('klcd,lad->kac', self.j, d[i])
             - contract('klcd,lad->kac', g, d[:, i]))
        b = (_pair(self.oo[:, :, i], self.vv)
             - contract('klcd,lcb->kbd', g, d[i]))
        return a, b

    def row(self, k):
        """Transposed connectivity for omitted-space diagnostics."""
        t = self.t
        a, b = self._row_ab(k)
        wa = (a - contract('la,lic->iac', t, self.e[:, k])
              + contract('Pc,Pia->iac', self.ov[:, k], t @ self.vv))
        wb = (b - contract('lid,lb->ibd', self.e[k], t)
              + _pair(self.x[:, k], self.vv))
        return wa, wb

    def _row_ab(self, k):
        g, d = self.g, self.d
        a = (g[k].transpose(0, 2, 1)
             + contract('lcd,ilad->iac', self.j[k], d)
             - contract('lcd,liad->iac', g[k], d))
        b = (_pair(self.oo[:, k], self.vv)
             - contract('lcd,ilcb->ibd', g[k], d))
        return a, b

    def ea12(self, j, q=None, m=None):
        """<singles m|J|2p1h j,q,q>. None denotes an identity frame."""
        if q is None:
            c, b, f, overlap = m.T @ self.c, self.ov[:, j], self.f[j], m.T
        else:
            c, b, f, overlap = self.c @ q, self.ov[:, j] @ q, self.f[j] @ q, q
        z = contract('Pac,Pd->acd', c, b) + overlap[:, :, None]*f
        return 2*z-z.swapaxes(1, 2)

    def ea21(self, j, a, b, *, q=None, m=None, local_t=None):
        """<2p1h j,q,q|J|singles m>. Project the particle or singles legs."""
        t, d, ov = self.t, self.d, self.ov
        if q is None:
            # Full output for a few singles directions m, in diagnostics.
            tq, local_t = t, d
            x = ov @ m
            y, z = self.vv, self.c
            a, b, f = a @ m, b @ m, self.f @ m
            ovj = ov[:, j]
            d1, d2 = d[:, j], d[j]
        else:
            tq = t @ q
            x = ov
            y, z = q.T @ self.vv, q.T @ self.c
            a, b, f = q.T @ a, q.T @ b, self.f
            ovj = ov[:, j] @ q
            d1, d2 = d[:, j] @ q, d[j] @ q
        h = contract('Pkc,Pl->klc', x, self.oo[:, :, j])
        g = contract('Pkc,Pl->klc', x, self.x[:, :, j])
        w = (-contract('lac,lb->abc', b, tq)
             - contract('kbc,ka->abc', a, tq)
             + contract('klc,klab->abc', h+g, local_t)
             + contract('kbc,ka->abc', contract('klc,lb->kbc', h, tq), tq)
             - contract('kc,kab->abc', f, local_t[:, j]))
        r = ovj + contract('Pld,ldb->Pb', ov, 2*d1-d2)
        w += contract('Pac,Pb->abc', y if m is None else y @ m, r)
        for ell in range(len(t)):
            if m is None:
                pair = y @ d1[ell] + (y @ d2[ell]).swapaxes(1, 2)
                w -= contract('Pab,Pc->abc', pair, x[:, ell])
            else:
                leg = contract('Pc,Pad->cad', x[:, ell], y)
                pair = leg @ d1[ell] + (leg @ d2[ell]).swapaxes(1, 2)
                w -= pair.transpose(1, 2, 0)
        w += contract('Pac,Pb->abc', z if m is None else z @ m, z @ t[j])
        return w
