"""Subtracted electric-dipole action on singlet ADC(2) response vectors.

The metric adjoint of _adc_esa._pair, specialized to symmetric one-body
operators and the restricted singlet layout. See M3_ADC_SECOND_HYPERPOLARIZABILITY.
"""
from ._population import array_module


def _exchange(t):
    return 2.*t-t.swapaxes(2, 3)


def _symmetrize(d):
    return d+d.transpose(1, 0, 3, 2)


def _apply(o, v, d):
    """Apply one occupied and one virtual matrix, then restore the pair."""
    return _symmetrize((o @ d.reshape(len(d), -1)).reshape(d.shape) + v @ d)


def _contract(d, v, xp):
    return xp.einsum('ijab,jb->ia', d, v)


def _reduce(a, b, xp):
    return (xp.einsum('ijab,kjab->ik', a, b),
            xp.einsum('ijab,ijcb->ac', a, b))


class Operator:
    """All three Cartesian components in the physical singlet metric."""

    def __init__(self, es, mu):
        self.xp = xp = array_module(mu)
        o = es._nocc
        self.t = t = xp.asarray(es.t2[0])
        self.s = xp.asarray(es.t1[0])
        self.kt = _exchange(t)
        self.occ, self.vir = _reduce(t, self.kt, xp)
        self.blocks = []
        for matrix in mu:
            h, p, q = -matrix[:o, :o], matrix[:o, o:], matrix[o:, o:]
            b = _exchange(_apply(h, q, t))
            occ, vir = _reduce(b, t, xp)
            # Doubles and MP2 singles in the transformed singles block.
            occ += self.s @ p.T+p @ self.s.T
            vir += self.s.T @ p+p.T @ self.s
            self.blocks.append((h, p, q, b, occ, vir, p+self._remove(p)))

    def _remove(self, u):
        return _contract(self.kt, u, self.xp)

    def _gram(self, u):
        return -self.occ @ u-u @ self.vir+self._remove(self._remove(u))

    def _column(self, column):
        xp = self.xp
        n = self.s.size
        u = column[:n].reshape(self.s.shape)
        d = column[n:].reshape(self.t.shape)
        kd = _exchange(d)
        do, dv = _reduce(kd, self.t, xp)
        gram, removed = self._gram(u), self._remove(u)
        singles, doubles = [], []
        for h, p, q, b, occ, vir, pe in self.blocks:
            def act(x):
                return h @ x+x @ q

            # Singles, connected triples, Gram correction and mixed terms.
            w = act(u)
            single = w+_contract(b, removed, xp)-occ @ u-u @ vir.T
            single += .5*(self._gram(w)-act(gram))
            single += _contract(kd, pe, xp)-do @ p-p @ dv.T
            # The inverse metric on restricted doubles cancels the exchange
            # on the bra. Both simultaneous pair orientations are restored.
            double = _apply(h, q, d)-_apply(u @ p.T, u.T @ p, self.t)
            double += _symmetrize(u[:, None, :, None]*pe[None, :, None, :])
            singles.append(single.ravel())
            doubles.append(double.ravel())
        return xp.concatenate((xp.stack(singles), xp.stack(doubles)), axis=1)

    def apply(self, columns):
        """Input index first, inserted Cartesian index second."""
        return self.xp.stack([self._column(col) for col in columns])
