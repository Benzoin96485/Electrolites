"""Charge and spin kernels and explicit geometry terms of CAS-srDFT roots."""
import numpy as np

from ._ct_grid import _DERIV, _ao
from ._population import array_module, host
from .cas_srdft import ct_mcpdft
from .cas_srdft_grad import _grid_blocks
from .dcdcas_grad import _eri_sym, _maxabs


def _hess(func, code, rho, spin):
    """Second derivatives in (rho, grad rho) on each physical spin channel."""
    points = rho.shape[-1]
    _, _, k = func._ni.eval_xc_eff(code, rho, 2, xctype=func.xctype, spin=spin)[:3]
    k = np.asarray(k).reshape(-1, points)
    if not np.isfinite(k).all():
        raise ValueError('nonfinite short-range kernel for this density and mu')
    size = rho.size//points
    return k.reshape(size, size, points)


def _vwn5_kernel(func, rho, spin):
    """Differentiate the PW92 to VWN5 substitution in the short-range potential."""
    x = rho.reshape(spin+1, -1)
    n = np.maximum(x.sum(axis=0), 1.e-30)
    u = (ct_mcpdft.B0*func.mu)**2 * (3./(4*np.pi*n))**(2/3)
    g = (1.+4*u)/(1.+u)**4
    gp = 8.*u**2/(1.+u)**5/n
    # g'' = g' [(10u/(1+u)-7)/3]/n.
    ngpp = gp*(10*u/(1.+u)-7.)/3.
    terms = []
    for code in ('LDA_C_VWN', 'LDA_C_PW'):
        e, v, k = func._ni.eval_xc_eff(code, rho, 2, xctype='LDA', spin=spin)[:3]
        v = np.asarray(v).reshape(spin+1, -1)
        k = np.asarray(k).reshape(spin+1, spin+1, -1)
        terms.append(k*g + gp*(v[:, None]+v) + e*ngpp)
    return terms[0]-terms[1]


def semilocal(func, q, *, second):
    """Energy density and local derivatives in total and spin-difference variables.

    The leading index comprises either just the charge or both charge and
    spin. Each carries the density and, for a GGA, its three spatial derivatives.
    """
    xp = array_module(q)
    ns, d, size = q.shape
    spin = ns-1
    change = np.array([[.5, .5], [.5, -.5]]) if spin else np.eye(1)
    transform = np.kron(change, np.eye(d))
    x = transform @ host(q).reshape(ns*d, size)
    rho = x.reshape(ns, d, size)
    if d == 1:
        rho = rho[:, 0]
    if not spin:
        rho = rho[0]
    e, v = func.eval(rho, spin)
    f = xp.asarray(e)*q[0, 0]
    v = xp.asarray(transform.T @ v.reshape(ns*d, size)).reshape(q.shape)
    if not second:
        return f, v

    exchange, correlation = func.codes
    k = _hess(func, correlation, rho, spin)
    if func.correlation == 'VWN5':
        k += _vwn5_kernel(func, rho, spin)
    # Match the energy's exact spin scaling 1/2 sum_s Ex[2 rho_s].
    for i in range(ns):
        b = slice(i*d, (i+1)*d)
        r = 2*rho[i] if spin else rho
        k[b, b] += (1.-func.hyb)*ns*_hess(func, exchange, r, 0)
    k = transform.T @ k.transpose(2, 0, 1) @ transform
    if not np.isfinite(k).all():
        raise ValueError('nonfinite short-range kernel')
    return f, v, xp.asarray(k.transpose(1, 2, 0)).reshape(ns, d, ns, d, size)


def _q(mo, densities):
    """Local charge and magnetization and their spatial gradients."""
    xp = array_module(mo)
    dq = xp.einsum('tip,sip->stp', mo, densities @ mo[0])
    dq[:, 1:] *= 2.
    return dq


def _exchange(g, hyb):
    return -.5*hyb*_eri_sym(g.swapaxes(1, 2))


def potential(g, channels, hyb, spin_exchange):
    """The Coulomb and exact exchange parts of the short-range potential."""
    xp = array_module(g)
    n = len(g)
    v = xp.zeros_like(channels)
    v[0] = (g.reshape(n*n, -1) @ channels[0].ravel()).reshape(n, n)
    if hyb:
        k = len(v) if spin_exchange else 1
        v[:k] += (channels[:k].reshape(k, -1) @ _exchange(g, hyb).reshape(n*n, -1)).reshape(k, n, n)
    return v


def interaction(q, p, hyb, spin_exchange):
    """ERI derivative of Q : V_Hx^sr[P] including all symmetry factors."""
    x = q[0, :, :, None, None] * p[0]
    answer = _eri_sym(x)
    if hyb:
        if len(q) > 1 and spin_exchange:
            x += q[1, :, :, None, None] * p[1]
        answer += _exchange(x, hyb)
    return answer


class Kernel:
    """Kernel in the independent real MO pairs per charge and spin channel."""

    def __init__(self, sr, c, average, g, size):
        xp = array_module(c)
        self.xp, self.sr, self.c = xp, sr, c
        self.size, self.avg = size, average
        self.d = 4 if sr.functional.xctype == 'GGA' else 1
        self.ns, self.n, _ = average.shape
        self.i, self.j = xp.tril_indices(self.n)
        self.off = 1.+(self.i != self.j)
        self.dim = len(self.i)
        self.hyb = sr.functional.hyb
        self.kspin = sr.exchange == 'spin'
        rows = self.i*self.n+self.j

        def packed(t):
            return t.reshape(self.n**2, -1)[rows[:, None], rows]

        shape = self.ns, self.dim
        k = xp.zeros(shape+shape)
        k[0, :, 0] = packed(g)
        if self.hyb:
            t = packed(_exchange(g, self.hyb))
            k[0, :, 0] += t
            if self.kspin and self.ns > 1:
                k[1, :, 1] += t
        field = xp.zeros(shape)
        total = 0.
        for _, ao, w, _ in self.blocks():
            mo = c.T @ ao[:self.d]
            rho = _q(mo, average)
            f, v, fx = semilocal(sr.functional, rho, second=True)
            total += float((w*f).sum())
            products = mo[:, self.i] * mo[0, self.j]
            products[1:] += mo[0, self.i] * mo[1:, self.j]
            a = products.transpose(0, 2, 1).reshape(-1, self.dim)
            field += (v*w).reshape(self.ns, -1) @ a
            for i in range(self.ns):
                for j in range(i+1):
                    left = (fx[i, :, j].transpose(2, 0, 1) * w[:, None, None]
                            @ products.transpose(2, 0, 1)).transpose(1, 0, 2)
                    add = a.T @ left.reshape(-1, self.dim)
                    k[i, :, j] += add
                    if i != j:
                        k[j, :, i] += add.T
        k = k.reshape(self.ns*self.dim, -1)
        if not _maxabs(k-k.T) < 1.e-8:
            raise ValueError('asymmetric short-range kernel')
        self.matrix = .5*(k+k.T)
        self.exc = total
        self.fields = self.unpack(field)+potential(g, average, self.hyb, self.kspin)

    def blocks(self):
        xp, mol = self.xp, self.sr.base.mol
        for owner, coords, w, dw in _grid_blocks(self.sr, self.size):
            ao = _ao(mol, coords, 2 if self.d == 4 else 1, xp)
            yield owner, ao, xp.asarray(w), xp.asarray(dw)

    def pack(self, values):
        return (values[..., self.i, self.j]*self.off).reshape(
            *values.shape[:-3], self.ns*self.dim)

    def unpack(self, values):
        x = self.xp.zeros_like(self.avg)
        x[:, self.i, self.j] = x[:, self.j, self.i] = values.reshape(self.ns, self.dim)
        return x

    def apply(self, delta):
        return self.unpack(self.matrix @ self.pack(delta))

    def geometry(self, density, delta):
        """Explicit XC derivative of E[density] + V[avg] : delta at fixed MOs."""
        xp, c, d = self.xp, self.c, self.d
        mol = self.sr.base.mol
        basis = xp.zeros((self.n, 3))
        points, weights = xp.zeros((2, mol.natm, 3))
        total = 0.
        for owner, ao, w, dw in self.blocks():
            mo = c.T @ ao[:d]
            q = _q(mo, density)
            avg = _q(mo, self.avg)
            dq = _q(mo, delta)
            f, v = semilocal(self.sr.functional, q, second=False)
            _, bar, k = semilocal(self.sr.functional, avg, second=True)
            dv = xp.einsum('atbup,bup->atp', k, dq)
            value = f + (bar*dq).sum(axis=(0, 1))
            total += float(w @ value)
            weights += dw @ value

            variation = xp.zeros_like(mo)
            for mat, pot in [(density, v), (delta, bar), (self.avg, dv)]:
                for channel, field in zip(mat, pot):
                    u = channel @ mo[0]
                    variation += field[:, None, :]*u
                    if d > 1:
                        variation[0] += channel @ (mo[1:]*field[1:, None, :]).sum(axis=0)
            for t, u in enumerate(variation):
                v = c @ (u*(2*w))
                for xyz, indices in enumerate(_DERIV):
                    per_ao = v*ao[indices[t]]
                    basis[:, xyz] -= per_ao.sum(axis=1)
                    if self.sr.gpu:
                        points[:, xyz] += xp.bincount(
                            owner, weights=per_ao.sum(axis=0), minlength=mol.natm)
                    else:
                        points[owner, xyz] += per_ao.sum()
        centers = xp.stack([basis[p:q].sum(axis=0) for p, q in mol.aoslice_by_atom()[:, 2:]])
        if not bool(xp.isfinite(centers+points+weights).all()):
            raise ValueError('nonfinite short-range grid derivative')
        return total, centers, points, weights
