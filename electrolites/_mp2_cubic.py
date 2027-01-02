"""Static third field derivatives of the conventional MP2 relaxed densities."""
from itertools import combinations_with_replacement, permutations
from types import SimpleNamespace

import numpy as np

from ._mp2_raman import Static, _comm
from ._mp2_vcd import _fock, _one_body, _rotate
from ._mp2_vcd_hessian import pair_density
from ._population import host


def _directions():
    """Ten real vectors unisolvent for a homogeneous cubic in three fields."""
    axes = np.eye(3)
    lines = [a+s*b for i, a in enumerate(axes) for b in axes[:i] for s in (-1, 1)]
    d = np.vstack([axes, *lines, np.ones(3)])
    return d/np.linalg.norm(d, axis=1)[:, None]


def _expand(d, samples, order):
    """Invert the symmetric tensor contraction, with multinomial factors."""
    groups = [sorted(set(permutations(s))) for s in
              combinations_with_replacement(range(3), order)]
    matrix = np.stack([len(g)*d[:, g[0]].prod(axis=1) for g in groups], axis=1)
    samples = np.asarray(samples)
    flat = samples.reshape(len(d), -1)
    coeff = np.linalg.lstsq(matrix, flat, rcond=None)[0]
    out = np.empty((*samples.shape[1:], *(3,)*order))
    for values, group in zip(coeff, groups, strict=True):
        for address in group:
            out[(..., *address)] = values.reshape(samples.shape[1:])
    return out


def _transport(op, base, first, second, z, zz):
    """Third derivative of exp(L_K) A excluding A^(3) and L_{K^(3)} A.

    L_Z A = op(A, Z).  K and its derivatives need not commute.
    Use negative rotations to bring a moving density back to the lab.
    """
    linear = op(base, z)
    inner = .5*op(base, zz)+op(first+linear/3., z)+second
    return 3*(op(first+.5*linear, zz)+op(inner, z))


class Cubic(Static):
    """One analytic field direction at a time, through the third adjoint."""

    def _third(self, x, y, *, mixed=None):
        xp = self.xp
        # The spatial Raman path also moves the basis. Its one-body
        # perturbation is quadratic and the bare ERI varies linearly.
        h = _transport(_comm, self.h, x.v, 0. if mixed is None else mixed, x.z, y.z)
        if x.eri is None:
            g = 1.5*_rotate(x.g, y.z)+_rotate(y.g+.5*_rotate(self.g, y.z), x.z)
        else:
            g = _transport(_rotate, self.g, x.eri, 0., x.z, y.z)
        z, _, f = self.orbitals(h+_fock(g, self.o, xp))
        g += _rotate(self.g, z)
        rhs = self._pair(g).copy()
        for left, right in ((x, y), (y, x)):
            rhs += 3*_one_body(left.f, right.t, self.i, self.a, xp)
        t = self.amplitudes(rhs, f)
        third = SimpleNamespace(z=z, g=g, f=f, t=t, tau=self.weight(t))
        self._density(third, [(x, y), (y, x)], multiplicity=3)
        return third

    def _field_densities(self, u):
        """First through third relaxed responses in the fixed orthonormal frame."""
        xp = self.xp
        x = self.first(xp.einsum('x,xij->ij', u, self.dip), pair=False)
        y = self.second(x, x, pair=False)
        r = self._third(x, y)
        return x, y, r, self._back_transform(x, y, r)

    def _back_transform(self, x, y, r):
        d = r.relaxed+_comm(r.z, self.full)
        d += _transport(_comm, self.full, x.relaxed, y.relaxed, -x.z, -y.z)
        return d

    def _direction(self, u):
        xp = self.xp
        x, y, r, d = self._field_densities(u)
        moments = -xp.einsum('xij,yij->yx', self.dip, xp.stack([x.d, y.d, d]))
        if not self.nuclear:
            return moments, None

        def pair(s):
            return pair_density(self, s.relaxed, s.tau)

        gamma = pair(r)-_rotate(self.gamma, r.z)
        gamma += _transport(_rotate, self.gamma, pair(x), pair(y), -x.z, -y.z)
        dv = xp.einsum('x,rxij->rij', u, self.dv)
        return moments, self._forces(d, gamma, [(dv, 3*y.d)])

    def kernel(self):
        xp = self.xp
        dirs = _directions()
        moments, derivatives = zip(*(self._direction(u) for u in xp.asarray(dirs)), strict=True)
        values = host(xp.stack(moments))
        result = {}
        for order, name in enumerate(('alpha', 'beta', 'gamma'), 1):
            t = _expand(dirs, values[:, order-1], order)
            err = float(abs(t-t.swapaxes(0, 1)).max())
            if not np.isfinite(err) or err > 1.e-6:
                raise RuntimeError(f'asymmetric MP2 {name} ({err:.3g})')
            # The measured dipole axis can occupy each of the field slots.
            result[name] = sum(t.swapaxes(0, k) for k in range(order+1))/(order+1)
            result[name+'_asymmetry'] = err
        mu = self.mol.atom_charges() @ self.mol.atom_coords()
        mu -= host(xp.einsum('pq,xpq->x', self.full, self.dip))
        result.update(dipole=mu, e_corr=self.emp2, frozen=self.frozen,
                      gamma_average=float(np.einsum('iijj->', result['gamma'])/5),
                      response_residual=self.residual, canonical_residual=self.canonical,
                      backend='cpu' if xp is np else 'gpu')
        if self.nuclear:
            result['derivative'] = _expand(dirs, host(xp.stack(derivatives)), 3)
        if hasattr(self, 'hessian'):
            result.update(hessian=self.hessian, hessian_asymmetry=self.hess_error)
        return result
