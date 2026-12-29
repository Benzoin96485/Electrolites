"""Second-order Van Vleck transformation in a harmonic-oscillator basis (I13).

The rovibrational Hamiltonian at J=0 is H0 + H1 + H2 with the cubic force
field in H1 and the quartic field, the Coriolis term and the Watson term in
H2. Resonant matrix elements stay in the effective Hamiltonian. All other
off-diagonal elements are removed by the generators S1 and S2. Everything
here is in hartree and uses explicit matrix elements, so the closed formulas
in anharmonic.py are an independent route to the same energies.
"""
from itertools import combinations_with_replacement
from math import factorial

import numpy as np
from scipy import sparse

CM = 219474.63136314          # hartree to cm^-1


class Basis:
    """Harmonic product states with at most `quanta` + 3 quanta.

    The first `nf` states have at most `quanta` quanta. Operators act on
    these columns only and reach every connected state of the full list.
    """

    def __init__(self, nmode, quanta):
        states = []
        for total in range(quanta+4):
            for c in combinations_with_replacement(range(nmode), total):
                states.append(np.bincount(np.array(c, int), minlength=nmode))
            if total == quanta:
                self.nf = len(states)
        self.occ = np.array(states)
        index = {s.tobytes(): i for i, s in enumerate(self.occ)}
        self.size = n = len(states)
        inside = np.flatnonzero(self.occ.sum(axis=1) < quanta+3)
        self.raising = []
        for i in range(nmode):
            up = self.occ[inside].copy()
            up[:, i] += 1
            rows = [index[s.tobytes()] for s in up]
            self.raising.append(sparse.csr_matrix(
                (np.sqrt(up[:, i]), (rows, inside)), shape=(n, n)))
        self.q = [((a+a.T)/np.sqrt(2)).tocsr() for a in self.raising]
        # p = i d with the real antisymmetric matrix d.
        self.d = [((a-a.T)/np.sqrt(2)).tocsr() for a in self.raising]
        self.start = sparse.identity(n, format='csc')[:, :self.nf]
        self.qf = [(q @ self.start).tocsc() for q in self.q]
        self._qq = {}

    def qq(self, i, j):
        i, j = min(i, j), max(i, j)
        if (i, j) not in self._qq:
            self._qq[i, j] = (self.q[i] @ self.qf[j]).tocsc()
        return self._qq[i, j]

    def sum(self, terms):
        """Add sparse column blocks by concatenating their entries."""
        rows, cols, data = [], [], []
        for c, m in terms:
            m = m.tocoo()
            rows.append(m.row)
            cols.append(m.col)
            data.append(c*m.data)
        if not rows:
            return sparse.csc_matrix((self.size, self.nf))
        return sparse.csc_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(self.size, self.nf))


def _weight(idx):
    """Number of distinct orderings divided by the factorial of the order."""
    return 1/np.prod([factorial(c) for c in np.bincount(idx)])


def polynomial(basis, tensor, cutoff=1e-14):
    """Columns of sum T_ij.. q_i q_j .. / n! for a symmetric tensor of rank 1 to 3."""
    terms = []
    for idx in combinations_with_replacement(range(len(tensor)), tensor.ndim):
        if abs(tensor[idx]) > cutoff:
            m = basis.qf[idx[0]] if len(idx) == 1 else basis.qq(*idx[-2:])
            if len(idx) == 3:
                m = basis.q[idx[0]] @ m
            terms.append((tensor[idx]*_weight(idx), m))
    return basis.sum(terms)


def _quartic(basis, tensor, cutoff=1e-14):
    out = np.zeros((basis.nf, basis.nf))
    for idx in combinations_with_replacement(range(len(tensor)), 4):
        if abs(tensor[idx]) > cutoff:
            m = basis.qq(*idx[:2]).T @ basis.qq(*idx[2:])
            out += tensor[idx]*_weight(idx)*m.toarray()
    return out


def angular_momentum(basis, zeta, omega):
    """Columns of P for pi = i P, one vibrational angular momentum component."""
    n = len(omega)
    return basis.sum([(zeta[i, j]*np.sqrt(omega[j]/omega[i]), basis.q[i] @ (basis.d[j] @ basis.start))
                      for i in range(n) for j in range(n) if abs(zeta[i, j]) > 1e-12])


def _commutator(s, x):
    """[S, X] between retained states, for antisymmetric S and symmetric X."""
    t = -(s.T @ x)
    return np.asarray((t+t.T).toarray())


class Transformed:
    """Effective Hamiltonian and transition moments of a force field."""

    def __init__(self, ff, resonances, quanta, window, shift):
        self.ff = ff
        w = self.omega = ff['omega']
        b = self.basis = Basis(len(w), quanta)
        self.e0 = b.occ @ w
        h1 = polynomial(b, ff['cubic']).tocoo()
        h1.eliminate_zeros()
        change = b.occ[h1.row]-b.occ[h1.col]
        kept = np.zeros(len(h1.data), bool)
        for r in resonances:
            i, j, k = r['modes']
            d = np.zeros(len(w), int)
            d[i] += 1
            d[j] += 1
            d[k] -= 1
            kept |= (change == d).all(axis=1) | (change == -d).all(axis=1)
        # A flagged element that leaves the retained space is an incomplete polyad.
        self.incomplete = np.unique(h1.col[kept & (h1.row >= b.nf)])
        gap = self.e0[h1.row]-self.e0[h1.col]
        s1 = np.divide(h1.data, gap, out=np.zeros_like(gap), where=~kept)

        def build(data):
            return sparse.csc_matrix((data, (h1.row, h1.col)), shape=(b.size, b.nf))

        self.h1, self.s1 = build(h1.data), build(s1)
        resonant = build(np.where(kept, h1.data, 0.))
        v = _quartic(b, ff['quartic'])
        self.angular = [angular_momentum(b, z, w) for z in ff['zeta']]
        for be, p in zip(ff['rotational'], self.angular):
            v += be*(p.T @ p).toarray()
        v += ff['watson']*np.eye(b.nf)
        v += .5*_commutator(self.s1, self.h1+resonant)
        self.second = v
        ef = self.e0[:b.nf]
        gap = ef[:, None]-ef
        # Keep K if it moves a level by more than `shift` within the window,
        # and always between degenerate levels.
        # Sum K^2 over degenerate levels to stay independent of their basis.
        order = np.argsort(ef, kind='stable')
        label = np.empty(b.nf, int)
        label[order] = np.r_[0, np.cumsum(np.diff(ef[order]) > 1/CM)]
        member = np.eye(label.max()+1)[label]
        size = member.sum(axis=0)
        k2 = member.T @ v**2 @ member/np.minimum.outer(size, size)
        near = (abs(gap) < window) & (k2[label][:, label] >= shift*abs(gap))
        near |= abs(gap) < 1/CM
        # The vacuum is never part of the excited-state diagonalization.
        # Even for low-frequency bends its couplings must enter S2, or a
        # broad resonance window would silently drop ground-state admixtures
        # from the fundamental transition dipoles.
        near[0, :] = near[:, 0] = False
        np.fill_diagonal(near, True)
        self.h = np.diag(ef) + resonant[:b.nf].toarray() + np.where(near, v, 0.)
        self.coupling = np.where(near, v, 0.)
        self.s2 = np.divide(v, gap, out=np.zeros_like(v), where=~near)

    def moments(self):
        """<f|mu|0> for the transformed dipole, (state, xyz).

        First order in the anharmonicity for two quanta and second order for
        one quantum. Three-quanta moments are set to nan.
        """
        b, ff = self.basis, self.ff
        s1, nf = self.s1, b.nf
        total = b.occ[:nf].sum(axis=1)
        out = np.zeros((nf, 3))
        one = np.flatnonzero(total == 1)
        for x in range(3):
            m1, m2, m3 = (polynomial(b, ff[k][..., x]) for k in ('dipole1', 'dipole2', 'dipole3'))
            c1, c2 = _commutator(s1, m1), _commutator(s1, m2)
            r = m1[:nf]
            out[:, x] = (m1+m2)[:nf, 0].toarray()[:, 0] + c1[:, 0]
            second = m3[:nf, 0].toarray()[:, 0] + c2[:, 0]
            second += self.s2 @ r[:, 0].toarray()[:, 0] - r.T @ self.s2[:, 0]
            # Half of the double commutator S S m - 2 S m S + m S S.
            left = -(s1.T @ (s1 @ r[:, 0])).toarray()[:, 0]
            full = sum(ff['dipole1'][k, x]*(q @ s1[:, 0]) for k, q in enumerate(b.q))
            middle = -(s1.T @ full).toarray()[:, 0]
            right = -((s1 @ r).T @ s1[:, 0]).toarray()[:, 0]
            second += .5*(left-2*middle+right)
            out[one, x] += second[one]
        out[total > 2] = np.nan
        out[0] = 0
        return out

    def rotational(self, v):
        """Rotational constants of one harmonic product state."""
        ff, b = self.ff, self.basis
        out = []
        gap = self.e0[v]-self.e0
        for be, linear, quad, p in zip(ff['rotational'], ff['inverse_inertia1'],
                                       ff['inverse_inertia2'], self.angular):
            value = be + .5*(quad.diagonal()*(b.occ[v]+.5)).sum()
            bend = polynomial(b, linear)[:, v].toarray()[:, 0]
            cubic = self.h1[:, v].toarray()[:, 0]
            pi = p[:, v].toarray()[:, 0]
            far = abs(gap) > 1/CM
            value += (2*bend[far]*cubic[far]/gap[far]).sum()
            value += (4*be**2*pi[far]**2/gap[far]).sum()
            out.append(value)
        return np.array(out)
