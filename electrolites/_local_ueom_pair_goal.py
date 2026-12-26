"""Analytic spin-pair derivatives with respect to the physical fixed-T bra."""
import numpy as np
from scipy.linalg import block_diag

from . import local_eom, local_uee_pair as ee, local_ueom_pair_dyson as dy
from ._local_eom_ri_factors import contract as ein
from ._local_uee_pair_density import _moments, _products
from ._local_uee_pair_global import _weights
from ._local_uee_pair_space import SPINS, reverse
from ._local_ueom_pair_lambda import FockModel
from ._local_ueom_space import _spin, _unpack


def _cross(key, x, y):
    """Doubles projection of the product of two singles operators."""
    s, t, i, j = key
    z = np.outer(x[s][i], y[t][j])+np.outer(y[s][i], x[t][j])
    return z-z.T if s == t else z


def _pack(space, singles, pair, *, norm=False):
    """Project a streamed source and optionally measure its full norm."""
    out = np.empty((1, space.size))
    space._put_singles(out, [a[None] for a in singles])
    total = np.sum(out[0, :space.ns]**2) if norm else 0.
    for p in space.pairs:
        if not p.size and not norm:
            continue
        z = pair(p.key)
        if norm:
            total += _weights(p.key)*np.sum(z*z)
        if p.size:
            space._put(out, p, (p.q.T @ z @ p.r)[None])
    return (out[0], float(np.sqrt(total))) if norm else out[0]


class Charged:
    """Derivative of a weighted sum of signed Dyson residues."""
    def __init__(self, h, bra, roots, weights):
        data = dy.orbitals(bra, roots)
        self.values = data.residue
        self.h = h
        self.sp = sp = roots.space
        self.s = s = _spin(sp.spin)
        self.ip = sp.sector == 'IP'
        self.rows = (sp.compress(roots.right) if isinstance(roots, local_eom.Roots)
                     else roots.right)
        ref, n = bra.reference, sp.nocc[s]
        mask = ref.cc.get_frozen_mask()[s]
        c = data.charged_mo[s][:, mask]*weights[:, None]
        self.o, self.v = c[:, :n] @ sp.occupied[s], c[:, n:]
        self.singles = [np.zeros_like(x) for x in ref.singles]
        if self.ip:
            self.lookup = dy._ip_lookup(sp, s)
            self.v = self.v-self.o @ ref.singles[s]
            self.one = self.rows[:, :n] @ sp.occupied[s]
            self.singles[s] += self.one.T @ self.v
            for t, i, j in self.lookup:
                self.singles[t][j] -= self.o[:, i] @ self._holes((s, t, i, j))
        else:
            self.o = self.o+self.v @ ref.singles[s].T
            self.one = self.rows[:, :sp.nvir[s]]
            self.singles[s] -= self.o.T @ self.one
            for t in SPINS:
                for j in range(sp.nocc[t]):
                    self.singles[t][j] += ein('ka,kab->b', self.v, self._particles(t, j))

    def _holes(self, key):
        _, t, i, j = key
        k, sign = self.lookup[t, i, j]
        a, b = self.sp._offset[k:k+2]
        return sign*(self.rows[:, a:b] @ self.sp.blocks[k].T)

    def _particles(self, t, j):
        sp, s = self.sp, self.s
        k = j if s == t else sp.nocc[s]+j
        q, r = sp.blocks[k][0], sp.blocks[k][-1]
        a, b = sp._offset[k:k+2]
        x = self.rows[:, a:b]
        z = (_unpack(x, q.shape[1]) if s == t else
             x.reshape(len(x), q.shape[1], r.shape[1]))
        return q @ z @ r.T

    def _ordered(self, key):
        s, t, i, j = key
        d = self.h.d(s, t)[:, j]
        if self.ip:
            z = self.v.T @ self._holes(key)
            z += ein('m,mab->ab', self.one[:, i] @ self.o, d)
        else:
            z = ein('k,kab->ab', self.o[:, i], self._particles(t, j))
            z += (self.one.T @ self.v) @ d[i]
        return -_weights(key)*z

    def pair(self, key):
        s, t, i, j = key
        if s == t == self.s:
            z = self._ordered(key)+self._ordered(reverse(key)).T
            return z-z.T
        if s == self.s:
            return self._ordered(key)
        if t == self.s:
            return self._ordered(reverse(key)).T
        return np.zeros((self.sp.nvir[s], self.sp.nvir[t]))


class _Transition:
    """Derivative of one neutral strength, including dr0/dLambda."""
    def __init__(self, h, bra, root, space, r0, ao):
        self.h, self.r0 = h, r0
        self.x, self.panel = space._panels(root)
        ref = bra.reference
        self.oo, self.vv, self.dot_oo, self.dot_vv = [], [], [], []
        ov, self.g, dg = [], [], []
        for s, (t, x, c, mask) in enumerate(zip(ref.singles, self.x, ref.cc.mo_coeff,
                                                  ref.cc.get_frozen_mask())):
            n = len(t)
            orbital = c[:, mask] @ block_diag(space.occupied[s], np.eye(t.shape[1]))
            f = orbital.T @ ao @ orbital
            v = f[:n, n:]
            a = f[:n, :n]+v @ t.T
            b = f[n:, n:]-t.T @ v
            ov.append(v)
            self.oo.append(a)
            self.vv.append(b)
            self.dot_oo.append(v @ x.T)
            self.dot_vv.append(-x.T @ v)
            self.g.append((f[n:, :n]+f[n:, n:] @ t.T-t.T @ a).T)
            dg.append((b @ x.T-x.T @ a).T)
        for s in SPINS:
            for t in SPINS:
                for j, f in enumerate(ov[t]):
                    self.g[s] += h.d(s, t)[:, j] @ f
                    dg[s] += self.panel(s, t, j) @ f
        self.mean = bra.lam @ _pack(bra.space, self.g, self._ground)
        self.singles = [d+r0*g-self.mean*x for d, g, x in zip(dg, self.g, self.x)]

    @staticmethod
    def _action(occupied, virtual, i, d):
        return virtual @ d[i]-ein('m,mab->ab', occupied[:, i], d)

    def _term(self, key, derivative):
        s, t, i, j = key
        d = self.h.d(s, t)[:, j]
        y = self._action(self.oo[s], self.vv[s], i, d)
        if not derivative:
            return y
        w = self.panel(s, t, j)
        return (self.r0*y+self._action(self.dot_oo[s], self.dot_vv[s], i, d)
                +self._action(self.oo[s], self.vv[s], i, w)-.5*self.mean*w[i])

    def _ground(self, key):
        return self._term(key, False)+self._term(reverse(key), False).T

    def pair(self, key):
        return (self._term(key, True)+self._term(reverse(key), True).T
                +_cross(key, self.x, self.g))


class Neutral:
    """Derivative of a weighted sum of spin-conserving transition strengths."""
    def __init__(self, h, bra, roots, weights):
        if not isinstance(roots, ee.Roots) or roots._reference is not bra.reference:
            raise ValueError('use paired neutral roots on this reference')
        if roots.left is None:
            raise ValueError('paired neutral roots are required')
        cc = bra.reference.cc
        r0, a, b = _products(roots, bra)
        _, rev, self.values = _moments(cc, roots.energies, a, b)
        dipole = -cc.mol.intor_symmetric('int1e_r', comp=3)
        self.terms = []
        for k in np.flatnonzero(weights):
            v = (2./3.)*roots.energies[k]*weights[k]*rev[k]
            ao = ein('x,xab->ab', v, dipole)
            self.terms.append(_Transition(h, bra, roots.right[k], roots.space, r0[k], ao))
        self.singles = [sum(term.singles[s] for term in self.terms) for s in SPINS]

    def pair(self, key):
        return sum(term.pair(key) for term in self.terms)


def forward(problem, space, residual, rows):
    """Physical K action with the disconnected product in the doubles."""
    out = problem.action(space, rows)
    increment = np.zeros((1, space.size))
    for k, row in enumerate(rows):
        x = [u.T @ row[sl].reshape(len(u), v)
             for u, sl, v in zip(space.occupied, space.ss, space.nvir)]
        for p in space.pairs:
            if p.size:
                s, t, i, j = p.key
                delta = np.outer(x[s][i] @ p.q, residual[t][j] @ p.r)
                delta += np.outer(residual[s][i] @ p.q, x[t][j] @ p.r)
                if p.same:
                    delta -= delta.T.copy()
                space._put(increment, p, delta[None])
        out[k] += increment[0]
    return out


def _rank(x, y, floor):
    """Weight a singular direction by its unsigned property contribution.

    Replace the diagonal probe by a Frobenius bound for a repeated
    singular value. This handles equal-spin skew pairs without choosing
    an orientation in their two-dimensional singular subspace.
    """
    if not x.size:
        return x
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    # Remove roundoff before taking square roots of direction scores.
    noise = 32*np.finfo(float).eps*max(x.shape)*s[0]
    cutoff = max(1e-13, noise)
    if s[0] <= cutoff:
        return np.zeros_like(x)
    keep = s > cutoff
    u, s, vt = u[:, keep], s[keep], vt[keep]
    pair = u.T @ y @ vt.T
    probe = np.abs(np.diag(pair))
    split = np.flatnonzero(-np.diff(s) > np.maximum(1e-10*s[:-1], noise))+1
    for a, b in zip(np.r_[0, split], np.r_[split, len(s)]):
        if b-a > 1:
            probe[a:b] = np.linalg.norm(pair[a:b, a:b])/np.sqrt(b-a)
    score = s*(probe+floor*s)
    return (u*np.sqrt(score)) @ vt


def _importance(p, delta, gradient, floor):
    """Probe the singly omitted legs and the jointly omitted block separately."""
    q, r = p.q, p.r

    def split(x):
        # Inputs are orthogonal to the retained product q (x) r.
        a, b = x @ r, q.T @ x
        return a, b, x-a @ r.T-q @ b

    a, b, c = split(delta)
    d, e, f = split(gradient)
    z = np.zeros_like(delta)
    if len(q) > q.shape[1]:
        z += _rank(a, d, floor) @ r.T
    if len(r) > r.shape[1]:
        z += q @ _rank(b, e, floor)
    if len(q) > q.shape[1] and len(r) > r.shape[1]:
        # A joint direction contributes on both missing legs.
        z += _rank(c, f, floor)/np.sqrt(2.)
    return .5*(z-z.T) if p.same else z


class Model(FockModel):
    """Stream r_Q, the omitted dual residual and their Fock-weighted product."""
    def __init__(self, op, singles, obj, norm, v, min_gap, floor, select):
        super().__init__(op.h.reference, min_gap)
        self.op, self.obj, self.norm = op, obj, norm
        self.floor, self.select, self.singles = floor, select, singles
        self.eyes = tuple(map(np.eye, op.space.nvir))
        self.args = op.start(v[None], False)[1]
        self.x = [a[0] for a in self.args[0]]
        n = len(op.space.pairs)
        self.shifts = np.zeros(n)
        self.bounds = np.zeros(n)
        self.dual = np.zeros(n)

    def observe(self, index, p, errors):
        step = self.correction(p, errors[0][0])
        if step is None:
            return None
        if not self.norm:
            return (step[None],)
        s, t, i, j = p.key
        y = self.op.pair(p.key, self.eyes[s], self.eyes[t], self.args, False)[0]
        w = self.obj.pair(p.key)/self.norm-y-_cross(p.key, self.x, self.singles)
        if p.size:
            w -= p.q @ (p.q.T @ w @ p.r) @ p.r.T
        if p.same:
            w = .5*(w-w.T)
        self.shifts[index] = self.norm*_weights(p.key)*np.sum(step*w)
        self.dual[index] = self.norm*np.sqrt(_weights(p.key))*np.linalg.norm(w)
        self.bounds[index] = self.norms[-1]*self.dual[index]
        if self.select:
            return (_importance(p, step, w, self.floor)[None],)
        return None
