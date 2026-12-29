"""An opt-in SXD residual convention for a general active space.

The difference from the explicit KM transformation is homogeneous of
degree two in the amplitudes and linear in the supplied T-dagger
Hamiltonian. See docs/M5_MR_EOM_WICK.md for the contraction rule
and docs/M5_MR_EOM_SXD.md for the single-orbital reduction.
"""

import numpy as np


def _contract(subscripts, *arrays):
    return np.einsum(subscripts, *arrays, optimize=True)


class SXDQuadratic:
    """Linked Y H Y terms with no contraction joining the first two factors.

    All remaining links join either Y on the left or H to Y on the
    right, including two-body cumulants. A virtual contraction joins H
    to the right factor. At least one link must join the two Y factors.
    The result has one virtual creation index. See M5_MR_EOM_WICK.md.
    """

    def __init__(self, g, km, no):
        o, v = slice(None, no), slice(no, None)
        f = self.f = g.spatial_one(km[1])[o, v]
        h = self.h = g.spatial_two(km[2], (o, o, v, o))
        d = self.d = g.d[o, o]
        lam = self.lam = g.spatial_two(g.lambda2, (o, o, o, o))
        eta = self.eta = np.eye(no) - d
        # Opposite-spin lambda, with its exchange partner for like spins.
        self.u = _contract("wn,rx->wrxn", d, eta) - lam.swapaxes(2, 3)
        self.v = self.u + 2 * lam
        self.fd = _contract("kb,kn->bn", f, d) + _contract(
            "klbu,klnu->bn", h, 2 * lam - lam.swapaxes(2, 3)
        )
        self.hd = _contract("plbj,lk->pkbj", h, d)
        self.hx = _contract("lpbj,lk->pkbj", h, d)

    def difference(self, y):
        """KM minus alternative in [virtual, occupied, occupied, occupied]."""
        e = _contract
        bar = 2 * y - y.swapaxes(2, 3)
        yd = e("brnm,kn,lm->brkl", bar, self.d, self.d)
        # One free occupied index on the right, or all three on the left.
        b = self.eta.T @ (
            e("klbj,brkl->rj", self.h, yd) - e("bn,brnj->rj", self.fd, bar)
        )
        a = (
            e("kb,bpkw->wp", self.f, yd)
            + e("plbu,ru,brwl->wp", self.h, self.eta, yd)
            + e("kpbu,ru,brkw->wp", self.h, self.eta, yd)
        )
        q = e("apix,xj->apij", y, b) + e("apxj,xi->apij", y, b)
        q += e("awij,wp->apij", y, a)

        # Two active lines connect the two amplitudes. Include both
        # density products and the irreducible active four-leg link.
        hbar = self.hd - 2 * self.hx
        direct = e("pb,brjn->prjn", self.f, y) - e("pkbj,brkn->prjn", hbar, y)
        cross = e("pb,brnj->prjn", self.f, y) - e("pkbj,brnk->prjn", self.hd, y)
        k = e("pkbj,brnk->prjn", self.hx, y)
        mixed = cross + 2 * k
        s = e("prjn,wrxn->wxpj", mixed - 2 * direct, self.v)
        t = (
            e("prjn,wrxn->wxpj", direct, self.v)
            - e("prjn,wrxn->wxpj", mixed, self.lam)
            - e("prjn,wrxn->wxpj", k, self.u)
        )
        z = e("prjn,wrxn->wxpj", cross, self.u)
        q += e("awix,wxpj->apij", y, s)
        q += e("awxi,wxpj->apij", y, t)
        q += e("awxj,wxpi->apij", y, z)
        return q


def single_active_difference(fock, interaction, two, nc):
    """Return KM minus alternative, only the independent (a,w,i,j) block.

    The indices i,j include the active orbital w=nc. Fock and interaction
    are normal-ordered, with the interaction in creation-first order.
    Every contraction is over an entire inactive or virtual subspace.
    """
    w = nc
    no = w + 1
    c, o, v = slice(None, nc), slice(None, no), slice(no, None)
    z = two[v, w, o, o]
    s, x, d = z[:, c, c], z[:, w, c], z[:, c, w]
    # De-excitation blocks M[t,a,i,j] and f[t,a]. No Hermitization.
    m = interaction[o, o, v, o].transpose(3, 2, 0, 1)
    f, fw, mw = fock[c, v], fock[w, v], m[w, :, w, w]
    sb = s - 0.5 * s.swapaxes(1, 2)
    j = np.einsum("taij,aij->t", m[:, :, c, c], sb)
    mixed = np.einsum("tai,ai->t", m[:, :, w, c], x - 0.5 * d)
    mixed += np.einsum("tai,ai->t", m[:, :, c, w], d - 0.5 * x)
    k = -0.25 * np.einsum("tai,ai->t", m[:, :, w, c], x)

    q = np.zeros_like(z)
    b = j[w] + mixed[w]
    q[:, w, c] = (b + 2 * k[w]) * x
    q[:, c, w] = b * d + k[w] * x

    # Terms with an inactive free hole on each leg. The contributions
    # involving f[c,v] equal the restricted double commutator / 2.
    h = j[c] + 0.5 * mixed[c] - np.einsum("ka,aki->i", f, sb)
    u = fw - 0.5 * mw
    left = h + 2 * k[c] + 0.25 * (mw @ x + u @ d)
    right = h + 0.25 * (u @ (d - 2 * x))
    scale = 0.5 * mixed[w] + np.sum(f.T * (d - 0.5 * x))
    q[:, c, c] = (
        scale * s
        + x[:, None, :] * left[None, :, None]
        + d[:, :, None] * right
        + x[:, :, None] * (k[c] + 0.25 * (fw @ x))
    )
    return q


def closed_creation_difference(fock, interaction, two, nc):
    """Companion KM minus alternative block with a closed creation index.

    It does not enter the residual. It contributes to couplings between
    different hole counts in a final CI including 1h1p or 2h1p.
    """
    w = nc
    c, o, v = slice(None, nc), slice(None, nc + 1), slice(nc + 1, None)
    z = two[v, w, o, o]
    s, x, d = z[:, c, c], z[:, w, c], z[:, c, w]
    m = interaction[c, c, v, w]
    mixed = np.einsum("pkb,bk->p", m, x - 0.5 * d)
    mixed += np.einsum("kpb,bk->p", m, d - 0.5 * x)
    k = -0.25 * np.einsum("pkb,bk->p", m, x)
    t = fock[c, v] @ x - np.einsum("pkbi,bk->pi", interaction[c, c, v, c], x)
    q = np.zeros_like(two[v, c, o, o])
    q[:, :, w, c] = (0.5 * mixed + 2 * k)[None, :, None] * x[:, None, :]
    q[:, :, c, w] = (0.5 * mixed)[None, :, None] * d[:, None, :] + k[None, :, None] * x[
        :, None, :
    ]
    q[:, :, c, c] = (
        0.5 * mixed[None, :, None, None] * s[:, None]
        + 0.25 * x[:, None, :, None] * t[None, :, None, :]
        + 0.5 * x[:, None, None, :] * t[None, :, :, None]
    )
    return q
