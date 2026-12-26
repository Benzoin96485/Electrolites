"""An opt-in SXD residual convention for one active electron.

The difference from the explicit KM transformation is homogeneous of
degree two in the amplitudes and linear in the supplied T-dagger
Hamiltonian. See docs/M5_MR_EOM_SXD.md for evidence and limitations.
"""

import numpy as np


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
