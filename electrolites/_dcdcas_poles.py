"""Adjoints of the uncontracted DCD-CAS(2) dressing and bias correction.

The active ladders of dcdcas are used on just two vectors. The full
perturber matrix is never built. In particular, no derivative of a
canonical orbital or of a Dyall eigenvector is needed.
"""
import numpy as np


def dressed_adjoint(block):
    """Return the root, its reduced-resolvent adjoint, Delta and dB/dDelta."""
    r = block._moment_root
    u = block.coeff[:, r]
    ex = block.e_cas - block.e_cas[0]
    delta = (u * ex) @ u
    k = np.arange(1, len(block._moments) + 1)
    w = (k * delta ** (k - 1)) @ (block._moments @ u)
    # Half the derivative of the (negative) bias with respect to u.
    rhs = -(delta ** k) @ block._moments - w * ex * u
    # The eigenvector derivative includes lower and higher dressed states.
    # The Dyall pole reference E0 remains the lowest *bare* CAS root.
    keep = np.arange(len(u)) != r
    other = block.coeff[:, keep]
    z = other @ ((other.T @ rhs) / (block.e_dressed[r] - block.e_dressed[keep]))
    projected = rhs - u * (u @ rhs)
    residual = block.e_dressed[r] * z - block.hamiltonian @ z - projected
    if not (np.linalg.norm(residual) < 1.e-9 * (1. + np.linalg.norm(rhs))
            and abs(u @ z) < 1.e-10 * (1. + np.linalg.norm(z))):
        raise RuntimeError('inaccurate dressed-state response solution')
    return u, z, delta, w


def _stack(vecs):
    """Place an active-operator index just before the root index."""
    return np.stack(vecs, axis=-2)


def _gram(x, y, axis):
    """Partial trace over all axes except one."""
    n = x.shape[axis]
    a = x.swapaxes(0, axis).reshape(n, -1)
    b = y.swapaxes(0, axis).reshape(n, -1)
    return a @ b.T


class Adjoints:
    """Accumulate derivatives with respect to the effective one-body
    operator, bare ERIs, inactive Fock blocks and active Hamiltonians.

    All integral arrays use the canonical MO basis of dcdcas2, including
    the frozen core. Only the active creation/annihilation strings and the
    small sector eigensystems are prepared on the host.
    """

    def __init__(self, xp, act, fcore, eri, ref, block, nfrozen):
        self.xp, self.act = xp, act
        self.fcore, self.eri = fcore, eri
        self.one = xp.zeros_like(fcore)
        self.two = xp.zeros_like(eri)
        self.fock = xp.zeros_like(fcore)
        self.hact = {}
        self._basis = {}
        self.nelec = block.nelec
        self.order = len(block._moments)
        states = block.ci_cas.reshape(-1, len(block.e_cas))
        bare = states.T @ act.dense(self.nelec) @ states
        self.e0 = bare[0, 0]
        if not np.allclose(bare, np.diag(block.e_cas - block.e_cas[0] + self.e0),
                           rtol=0., atol=1.e-9):
            raise ValueError('inconsistent bare CAS Hamiltonian for the integral response')
        c, n = ref.ncore, ref.ncas
        self.a = slice(c, c + n)
        self.i = slice(nfrozen, c)
        self.v = slice(c + n, None)
        ec, ev = ref.orbital_energies
        self.ec, self.ev = xp.asarray(ec), xp.asarray(ev)
        self.dressing = xp.zeros(self.order + 1)
        self.e0_weight = xp.zeros(())
        self.min_expanded_gap = np.inf
        u, z, self.delta, w = dressed_adjoint(block)
        self.z_norm = np.linalg.norm(z)
        # Dressed energy, eigenvector response, explicit Delta response.
        p = (1. - w) * np.outer(u, u) + np.outer(u, z) + np.outer(z, u)
        p[0, 0] += w
        self._initial = xp.asarray(states @ p @ states.T)
        self._ground = xp.asarray(states[:, 0])
        self._c = block.ci_cas @ np.stack([u, z], axis=1)

    def _add(self, ne, *terms, factor=1., exchange=None):
        """One spin channel with a common string of external particles/holes.

        Each term consists of an MO integral signature and the two active
        vectors operated on by its active indices, in t,u,v,w order.
        The labels a,b are virtual particles and i,j are core holes.
        """
        xp = self.xp
        if ne is None:  # common MP2 shift, no active energy or bias
            eig, basis = xp.zeros(1), xp.ones((1, 1))
            last = 0
        else:
            if ne not in self._basis:
                e, u = self.act.eigh(ne)
                self._basis[ne] = xp.asarray(e - self.e0), xp.asarray(u)
                self.hact[ne] = xp.zeros(u.shape)
            eig, basis = self._basis[ne]
            last = self.order
        ext = ''.join(k for k in 'abij' if k in terms[0][0])
        blocks = []
        for key, vectors in terms:
            sl = tuple(self.v if k in 'ab' else self.i if k in 'ij' else self.a
                       for k in key)
            axes = tuple(key.index(k) for k in 'tuvw' + ext if k in key)
            value, deriv = (self.fcore, self.one) if len(key) == 2 else (self.eri, self.two)
            arr = value[sl].transpose(axes)
            shape = arr.shape[-len(ext):]
            flat = np.prod(shape, dtype=int)
            ops = xp.asarray(vectors.reshape(len(eig), -1, 2))
            blocks.append((ops, arr.reshape(-1, flat), deriv[sl].transpose(axes)))

        # Q and Qz are the two coupling vectors in a common Dyall basis.
        ops = xp.concatenate([b[0] for b in blocks], axis=1)
        ints = xp.concatenate([b[1] for b in blocks])
        op = basis.T @ ops.reshape(len(eig), -1)
        op = op.reshape(len(eig), -1, 2)
        q = (op[:, :, 0] @ ints).reshape(len(eig), *shape)
        qz = (op[:, :, 1] @ ints).reshape(q.shape)
        gap = eig.reshape(len(eig), *([1] * len(ext)))
        for j, k in enumerate(ext):
            e = self.ev if k in 'ab' else -self.ec
            gap = gap + e.reshape(*([1] * (j + 1)), -1, *([1] * (len(ext) - j - 1)))
        minimum = float(gap.min())
        if ne is not None:
            self.min_expanded_gap = min(self.min_expanded_gap, minimum)
        if not minimum > 1.e-3:
            raise ValueError('DCD-CAS(2) gradient requires positive gaps above 1e-3 Eh')

        def metric(x):
            if exchange is None:
                return factor * x
            a, b = (ext.index(k) + 1 for k in exchange)
            return 2 * x - x.swapaxes(a, b)

        # P_j = Delta^j R^(j+1) Q, R = (H_D - E0)^(-1).
        # The inverse derivative at each of the k+1 possible positions
        # gives sum_{l+j=k} P_l^T (dH_D - dE0) M P_j.
        inv = 1. / gap
        first = q * inv
        mp = metric(first)
        mz = metric(qz * inv)
        tail, ratio = mp, self.delta * inv
        # Descend in the left power. Horner summation on the right
        # avoids numerical cancellation from subtracting two tails.
        for pos in range(last, -1, -1):
            power = ratio ** pos if pos else 1.
            p = first * power
            self.dressing[pos] += (q * (mp * power)).sum()
            # The z term is present only for the uncorrected Hamiltonian.
            right = tail + 2. * mz if pos == 0 else tail
            if ne is not None:
                self.hact[ne] += _gram(p, right, 0)
                self.e0_weight -= (p * right).sum()
            for j, k in enumerate(ext):
                t = _gram(p, right, j + 1)
                if k in 'ab':
                    self.fock[self.v, self.v] += t
                else:
                    self.fock[self.i, self.i] -= t
            if pos == 0:
                # Differentiate both couplings at fixed u,z.
                d = op[:, :, 0].T @ (tail + mz).reshape(len(eig), -1)
                d += op[:, :, 1].T @ mp.reshape(len(eig), -1)
                start = 0
                for _, block, grad in blocks:
                    end = start + len(block)
                    grad -= 2 * d[start:end].reshape(grad.shape)
                    start = end
            if pos:
                tail = mp + ratio * tail

    def run(self, block, difference_dedicated):
        """Classes A-H in the conventions of dcdcas._Dresser."""
        n, lad = self.act.norb, self.act.ladder
        c, ne = self._c, self.nelec
        nc, nv = len(self.ec), len(self.ev)

        def shift(ne, spin, op):
            return tuple(k + (s == spin) * op for s, k in enumerate(ne))

        def ladder(op, s, vec, ne):
            return _stack([lad.apply(op, s, t, vec, ne) for t in range(n)])

        single = np.zeros((2, *c.shape[:2], n, n, 2))
        for s in range(2):
            dn = shift(ne, s, -1)
            if lad.valid(dn):
                w = ladder(-1, s, c, ne)
                single[s] = ladder(1, s, w, dn).swapaxes(2, 3)
        euv = single.sum(axis=0)
        for s in range(2):
            up, dn = shift(ne, s, 1), shift(ne, s, -1)
            if nc and lad.valid(up):
                plus = ladder(1, s, c, ne)
                triple = np.moveaxis(ladder(1, s, euv, ne), -2, 2)
                self._add(up, ('ti', plus), ('tiuv', triple))  # A
                if nv:
                    self._add(up, ('aitj', plus), exchange='ij')  # E
            if nv and lad.valid(dn):
                minus = ladder(-1, s, c, ne)
                # E_uv a_t = a_t E_uv - delta_tu a_v.
                triple = np.moveaxis(ladder(-1, s, euv, ne), -2, 2)
                triple -= np.einsum('tu,ijvk->ijtuvk', np.eye(n), minus)
                self._add(dn, ('at', minus), ('atuv', triple))  # C
                if nc:
                    self._add(dn, ('aibt', minus), exchange='ab')  # G
            if nc and nv:
                self._add(ne, ('ai', c), ('aitu', euv), ('auti', -single[s]))  # D
                end = shift(dn, 1 - s, 1)
                if lad.valid(end):
                    flip = ladder(1, 1 - s, minus, dn).swapaxes(2, 3)
                    self._add(end, ('auti', flip))
        for op, key, size in ((1, 'tiuj', nc), (-1, 'atbu', nv)):  # B, F
            if not size:
                continue
            for s in range(2):
                mid = shift(ne, s, op)
                if not lad.valid(mid):
                    continue
                inner = ladder(op, s, c, ne)
                for t in range(2):
                    end = shift(mid, t, op)
                    if lad.valid(end):
                        pair = ladder(op, t, inner, mid).swapaxes(2, 3)
                        self._add(end, (key, pair), factor=.5)
        if nc and nv:  # H
            if difference_dedicated:
                self._add(None, ('aibj', np.array([1., 0.])), exchange='ab')
            else:
                self._add(ne, ('aibj', c), exchange='ab')

        for sector, (_, basis) in self._basis.items():
            self.hact[sector] = basis @ self.hact[sector] @ basis.T
        xp = self.xp
        self.hact[ne] = (self.hact.get(ne, 0.) + self._initial
                         + self.e0_weight * xp.outer(self._ground, self._ground))
        # Independent two-vector contractions must reconstruct every
        # moment of the original all-root energy calculation.
        u = block.coeff[:, block._moment_root]
        check = np.r_[-u @ sum(block.classes.values()) @ u,
                      (block._moments @ u) * self.delta ** np.arange(1, self.order + 1)]
        self.reconstruction = float(abs(self.dressing - xp.asarray(check)).max())
        if not self.reconstruction < 1.e-9:
            raise RuntimeError('DCD-CAS(2) pole contractions disagree with the energy')
        return self
