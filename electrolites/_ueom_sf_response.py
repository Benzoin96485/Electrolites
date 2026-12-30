"""Spin-orbital projection of the DF-EOM-SF-CCSD Lagrangian.

See docs/M3_UEOM_SF_GRAD.md. The physical spin basis is ordered
[occupied alpha, occupied beta, virtual alpha, virtual beta].
"""
from copy import copy

import numpy as np

from ._ueom_sf_density import _permutations


class SpinOrbitals:
    """Embed all physical spin sectors in one antisymmetric orbital space."""

    def __init__(self, t1, xp=np):
        self.xp = xp
        (a, x), (b, y) = (t.shape for t in t1)
        self.no, self.nv = a + b, x + y
        self.o = (slice(0, a), slice(a, a+b))
        self.v = (slice(0, x), slice(x, x+y))
        self.orbitals = (xp.asarray(np.r_[0:a, a+b:a+b+x]),
                         xp.asarray(np.r_[a:a+b, a+b+x:a+b+x+y]))

    def diagonal(self, blocks, kind):
        """Embed a pair of spin-diagonal Fock or fitted integral arrays."""
        slices = {'o': self.o, 'v': self.v}
        nr, nc = (slices[k][1].stop for k in kind)
        out = self.xp.zeros((nr, nc) + blocks[0].shape[2:])
        for s, block in enumerate(blocks):
            out[slices[kind[0]][s], slices[kind[1]][s]] = block
        return out

    def embed(self, blocks):
        """Embed full MO pairs into [oA, oB, vA, vB] order."""
        n = self.no + self.nv
        out = self.xp.zeros((n, n) + blocks[0].shape[2:])
        for i, block in zip(self.orbitals, blocks):
            out[i[:, None], i] = block
        return out

    def project(self, m):
        return tuple(m[i[:, None], i] for i in self.orbitals)

    def amplitudes(self, sf, ground=None):
        """T+R, L alone, or Z+L. Each SF doubles block has one like pair."""
        singles, doubles = sf
        one = self.xp.zeros((self.no, self.nv))
        two = self.xp.zeros((self.no, self.no, self.nv, self.nv))

        def put(labels, arrays):
            for spin, block in zip(labels, arrays):
                for (i, j, a, b), sign, data in _permutations(spin, block):
                    two[self.o[i], self.o[j], self.v[a], self.v[b]] = (
                        data if sign == 1 else -data)

        one[self.o[0], self.v[1]], one[self.o[1], self.v[0]] = singles
        put(((1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 1, 1), (1, 1, 0, 1)), doubles)
        if ground is not None:
            for s, a in enumerate(ground[0]):
                one[self.o[s], self.v[s]] = a
            put(((0, 0, 0, 0), (0, 1, 0, 1), (1, 1, 1, 1)), ground[1])
        return one, two

    def source(self, x, left, omega, action):
        """Project the homogeneous off-solution Lambda action at T+R.

        When L and R have the same definite spin change, only one R can
        contribute to the spin-conserving blocks. Remove the extra Lambda
        singles term L2 (J R)1 = omega L2 R1 from the off-solution action.
        """
        a, b = action(x, left)
        r1 = x[0].copy()
        for s in (0, 1):
            r1[self.o[s], self.v[s]] = 0.
        a -= omega * self.xp.einsum('ijab,jb->ia', left[1], r1)
        return (tuple(a[self.o[i], self.v[i]].copy() for i in (0, 1)),
                tuple(b[self.o[i], self.o[j], self.v[i], self.v[j]].copy()
                      for i, j in ((0, 0), (0, 1), (1, 1))))

    def pad(self, pair):
        """Use the UCCSD like-spin code for the full antisymmetric tensors.

        Only its first channel carries physical orbitals. An uncoupled
        zero block keeps the second channel's array dimensions nonempty.
        This embedding is used solely for contractions, never a solve.
        """
        single, double = pair
        zero = self.xp.zeros
        return ((single, zero((1, 1))),
                (double, zero((self.no, 1, self.nv, 1)), zero((1, 1, 1, 1))))

    def eris(self, physical):
        """Block-diagonal physical Fock and DF factors in the embedded basis."""
        from .dfuccsd import _UEris

        ints = copy(physical.ints)
        factors = {key: self.diagonal((a, ints.B[1][key]), key)
                   for key, a in ints.B[0].items()}
        zero = self.xp.zeros
        ints.B = [factors, {key: zero((1, 1, ints.naux)) for key in factors}]
        ints.nocc, ints.nmo = (self.no, 1), (self.no + self.nv, 2)
        fock = self.embed((physical.focka, physical.fockb))
        return _UEris(ints, fock, zero((2, 2)), physical.e_hf)


def _source(mc, space, x, left, omega):
    from . import dfuccsd_grad as grad

    def action(right, bra):
        eris = space.eris(mc.ao2mo())
        # This action is needed only once. Recompute occupied slices of
        # three-virtual intermediates instead of keeping all of W.
        local = copy(mc)
        local._lambda_direct = True
        t = space.pad(right)
        dual = space.pad(bra)
        imds = grad.make_intermediates(local, *t, eris)
        a, b = grad.update_lambda(local, *t, *dual, eris, imds, linear=True)
        return a[0], b[0]

    return space.source(x, left, omega, action)


def _memory(space, naux, available):
    # Both spin-orbital doubles, the fitted factors and their matching
    # accumulator coexist in gamma_P. This is a lower bound, excluding the
    # native UCCSD arrays, virtual slabs and other working storage.
    o, v = space.no, space.nv
    required = 16 * ((o*v)**2 + (o+v)**2 * naux)
    if required >= available:
        raise MemoryError(
            f'SF response with {o} occupied and {v} virtual spin orbitals needs '
            f'at least {required/1e9:.2f} GB additional device memory, '
            f'{available/1e9:.2f} GB free')


def density(mc, rv, lv, omega):
    """Solve for Z in the original UCCSD space and supply fitted densities."""
    import cupy as cp
    from . import dfuccsd_grad as grad
    from .dfuccsd import _avail
    from .ueom_sf_density import _unpacker

    unpack = _unpacker(mc)
    space = SpinOrbitals(mc.t1, cp)
    eris = mc.ao2mo()
    eris.drop()
    _memory(space, eris.ints.naux, _avail())
    t = tuple(tuple(cp.asarray(b) for b in a) for a in (mc.t1, mc.t2))
    x = space.amplitudes(unpack(rv), t)
    left = space.amplitudes(unpack(lv))
    source = _source(mc, space, x, left, omega)
    del x, left
    conv, z1, z2 = grad.solve_lambda(mc, eris, *t, max_cycle=mc.max_cycle,
                                     tol=mc.conv_tol_normt, source=source)
    if not conv:
        raise RuntimeError('spin-flip amplitude response did not converge')

    def build(c):
        # Project G(T+R, Z+L) onto its spin-diagonal blocks. This keeps
        # G(T,Z) and precisely the term bilinear in L and R.
        x = space.amplitudes(unpack(rv), t)
        y = space.amplitudes(unpack(lv), (z1, z2))
        args = space.pad(x) + space.pad(y)
        d = grad.gamma1(*args)[0]
        fit = space.embed(c), cp.zeros((2, 2, c[0].shape[2]))
        g = grad.gamma_P(*args, fit)[0]
        return space.project(d), list(space.project(g))

    return build
