"""Matrix-free Chebyshev propagation on a finite product of oscillator ladders."""
from math import acosh, ceil, exp, expm1, log, log1p, prod, sqrt

import numpy as np
from scipy.constants import c
from scipy.special import jv

from ._population import host

# exp(-i * energy_in_cm^-1 * time_in_fs * _RAD)
_RAD = 2*np.pi*c*1.e-13


def _order(z, tol, limit):
    """Bound the uniform tail, including both signs of the Bessel order.

    On |u|=exp(a), exp(z*(u-1/u)/2) has modulus <= exp(z*sinh(a)).
    For first omitted order n > z choose cosh(a) = n/z, then sum
    the resulting geometric majorant at this same radius.
    """
    if not np.isfinite(z) or z >= limit+1:
        raise ValueError('time interval exceeds the Chebyshev max_steps budget')
    if z == 0.:
        return 0, 0.

    def bound(n):
        a = acosh(n/z)
        return log(2.) + sqrt((n-z)*(n+z)) - n*a - log1p(-exp(-a))

    low, high = int(z), limit+1
    target = log(tol)
    if bound(high) > target:
        raise ValueError('time interval exceeds the Chebyshev max_steps budget')
    while high-low > 1:
        n = (low+high)//2
        if bound(n) <= target:
            high = n
        else:
            low = n
    return high-1, exp(bound(high))


def _cuda_action(cp):
    """A thread gathers the electronic and oscillator neighbors of one coefficient."""
    return cp.ElementwiseKernel(
        'raw complex128 v, raw complex128 prev, raw complex128 h, raw complex128 g, '
        'raw float64 diagonal, raw int64 stride, raw int64 levels, '
        'int64 n, int64 ns, int64 nm, int32 twice', 'complex128 y',
        r'''
        const long long q = i % n;
        const long long s = (i / n) % ns;
        const long long offset = i - q - s*n;
        complex<double> w = diagonal[q]*v[i];
        for (long long t=0; t<ns; ++t) {
            const long long j = offset + t*n + q;
            w += h[s*ns+t]*v[j];
        }
        for (long long m=0; m<nm; ++m) {
            const long long step = stride[m];
            const long long k = (q/step) % levels[m];
            const double lo = sqrt(0.5*k);
            const double hi = sqrt(0.5*(k+1));
            for (long long t=0; t<ns; ++t) {
                const complex<double> z = g[(m*ns+s)*ns+t];
                if (z.real() == 0. && z.imag() == 0.) continue;
                const long long j = offset + t*n + q;
                complex<double> x(0., 0.);
                if (k > 0) x += lo*v[j-step];
                if (k+1 < levels[m]) x += hi*v[j+step];
                w += z*x;
            }
        }
        y = twice ? 2.*w-prev[i] : w;
        ''', 'ic_lvc_chebyshev')


class _Action:
    """Scaled LVC matrix in [-1,1], electronic rows first, last mode fastest."""
    def __init__(self, freq, h, g, levels, xp):
        self.xp, self.levels, self.ns = xp, levels, len(h)
        self.n = prod(levels)
        self.dim = self.ns*self.n
        step = np.array([prod(levels[m+1:]) for m in range(len(levels))], dtype=np.int64)
        index = np.arange(self.n)
        harmonic = np.zeros(self.n)
        for nu, n, stride in zip(freq, levels, step):
            harmonic += nu*((index//stride) % n)
        self.harmonic = harmonic

        # Remove a potentially large energy zero before estimating the
        # bandwidth. The maximum row sum bounds the norm of each Q_m.
        h = np.array(h, dtype=complex, copy=True)
        diag = np.diag_indices(len(h))
        origin = h[0, 0].real.item()
        h[diag] -= origin
        g = np.moveaxis(g, -1, 0)
        e = np.linalg.eigvalsh(h)
        k = np.asarray(levels, float)
        qbound = np.sqrt(.5*(k-1)) + np.sqrt(.5*(k-2))
        mixing = qbound @ np.max(abs(np.linalg.eigvalsh(g)), axis=1)
        width = harmonic[-1]
        center = .5*(e[-1]+e[0])
        self.center = float(origin+center+.5*width)
        self.radius = float((.5*(e[-1]-e[0]+width)+mixing)*(1.+1.e-13))
        if not (np.isfinite([self.center, self.radius]).all() and self.radius > 0.):
            raise ValueError('invalid frequency or Hamiltonian range')
        h[diag] -= center
        self.diagonal = xp.asarray((harmonic-.5*width)/self.radius)
        self.h = xp.asarray(h/self.radius, order='C')
        self.g = xp.asarray(g/self.radius, dtype=complex, order='C')
        if xp is np:
            self.ladders = [(n, stride, np.sqrt(.5*np.arange(1, n))[:, None])
                            for n, stride in zip(levels, step)]
        else:
            self.stride = xp.asarray(step)
            self.count = xp.asarray(levels, dtype=xp.int64)
            self.kernel = _cuda_action(xp)

    def apply(self, v, out, prev=None):
        """Apply A or the recurrence 2 A v - prev to one row or a batch."""
        if self.xp is not np:
            self.kernel(v, v if prev is None else prev, self.h, self.g, self.diagonal,
                        self.stride, self.count, self.n, self.ns, len(self.levels),
                        int(prev is not None), out.ravel())
            return
        x = v.reshape(-1, self.ns, self.n)
        y = out.reshape(x.shape)
        np.matmul(self.h, x, out=y)
        y += self.diagonal*x
        for matrix, (n, stride, ladder) in zip(self.g, self.ladders):
            z = (matrix @ x).reshape(-1, n, stride)
            dest = y.reshape(z.shape)
            dest[:, 1:] += z[:, :-1]*ladder
            dest[:, :-1] += z[:, 1:]*ladder
        if prev is not None:
            out *= 2.
            out -= prev


def _schedule(action, time, window, tol, limit):
    """Per-window interpolation at the actual output times, starting at t=0."""
    plan = []
    budget = log1p(tol)/ceil(len(time)/window)
    if not budget:
        raise ValueError('tol too small for this number of windows')
    start = 0.
    for i in range(0, len(time), window):
        part = time[i:i+window]
        dt = (part-start)*_RAD
        z = dt*action.radius
        order, error = _order(z[-1], budget, limit)
        limit -= order
        plan.append((slice(i, i+len(part)), dt, order, error))
        start = part[-1]
    return plan


def _propagate(action, psi, dt, order):
    """Accumulate frame amplitudes from a rolling block of Chebyshev vectors."""
    xp = action.xp
    k = np.arange(order+1)
    coeff = jv(k[None, :], action.radius*dt[:, None])*np.take([1., -1j, -1., 1j], k % 4)
    coeff[:, 1:] *= 2.
    coeff *= np.exp(-1j*action.center*dt[:, None])
    if not np.isfinite(coeff).all():
        raise ValueError('time interval or energy too large for the expansion')
    coeff = xp.asarray(coeff)
    frames = xp.zeros((len(dt), action.dim), dtype=complex)
    block = min(12, order+1)
    basis = xp.empty((block, action.dim), dtype=complex)
    basis[0] = psi
    for j in range(order+1):
        slot = j % block
        if j:
            action.apply(basis[slot-1], basis[slot], None if j == 1 else basis[slot-2])
        if slot == block-1 or j == order:
            frames += coeff[:, j-slot:j+1] @ basis[:slot+1]
    return frames


def _observe(action, psi0, frames, weight, dest, where, resolved):
    """Measure unrenormalized amplitudes. Accumulate density matrices before purity."""
    xp = action.xp
    nt = len(frames)
    x = frames.reshape(nt, action.ns, action.n)
    rho = x @ x.conj().swapaxes(1, 2)
    dest['electronic_density'][where] += weight*rho
    dest['autocorrelation'][where] += weight*(frames @ psi0.conj())
    y = xp.empty_like(frames)
    action.apply(frames, y)
    energy = xp.sum(frames.conj()*y, axis=1).real
    dest['energy'][where] += weight*(action.radius*energy + action.center*rho.trace(axis1=1, axis2=2).real)
    prob = abs(frames)**2
    for m, n in enumerate(action.levels):
        stride = prod(action.levels[m+1:])
        shape = nt, -1, n, stride
        p = prob.reshape(shape).sum(axis=(1, 3))
        if resolved:
            resolved[m][where] += weight*p
        dest['boundary_population'][where, m] += weight*p[:, -1]
        dest['occupation'][where, m] += weight*(p @ xp.arange(n, dtype=float))
        a = frames.reshape(shape)
        # (1-P) H P raises exactly one top oscillator level. The omitted
        # sectors of different modes are orthogonal. Accumulate squared
        # norms before taking the ensemble RMS and undoing the scaling.
        top = a[:, :, -1].reshape(nt, action.ns, -1)
        missed = action.g[m] @ top
        dest['boundary_residual'][where, m] += weight*(.5*n)*xp.sum(abs(missed)**2, axis=(1, 2))
        pair = xp.sum(a[:, :, :-1].conj()*a[:, :, 1:], axis=(1, 3))
        qp = pair @ xp.sqrt(2.*xp.arange(1, n))
        dest['coordinate'][where, m] += weight*qp.real
        dest['momentum'][where, m] += weight*qp.imag


def propagate(action, time, packets, *, count, tol, window, max_steps, resolve_levels):
    """Ensemble of pure initial packets streamed one at a time."""
    xp = action.xp
    plan = _schedule(action, time, window, tol, max_steps)
    out = {k: xp.zeros((len(time), len(action.levels))) for k in
           ('coordinate', 'momentum', 'occupation', 'boundary_population', 'boundary_residual')}
    resolved = [xp.zeros((len(time), n)) for n in action.levels] if resolve_levels else []
    out.update(energy=xp.zeros(len(time)), autocorrelation=xp.zeros(len(time), dtype=complex),
               electronic_density=xp.zeros((len(time), action.ns, action.ns), dtype=complex))
    initial_energy = xp.zeros(())
    for w, x in packets:
        psi0 = psi = xp.asarray(x, dtype=complex).reshape(-1)
        if time[0] > 0.:
            # Reference the prepared state even if the first output is at t>0.
            y = xp.empty_like(psi0)
            action.apply(psi0, y)
            initial_energy += float(w)*(action.radius*xp.vdot(psi0, y).real
                                        + action.center*xp.vdot(psi0, psi0).real)
            del y
        for rows, dt, order, _ in plan:
            frames = _propagate(action, psi, dt, order)
            _observe(action, psi0, frames, float(w), out, rows, resolved)
            psi = frames[-1].copy()
            del frames
    out = {k: host(x) for k, x in out.items()}
    out['boundary_residual'] = action.radius*np.sqrt(out['boundary_residual'])
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ArithmeticError('nonfinite vibronic propagation result')
    rho = out['electronic_density']
    pop = rho.diagonal(axis1=1, axis2=2).real.copy()
    e0 = float(host(initial_energy)) if time[0] > 0. else float(out['energy'][0])
    out.update(population=pop, norm=pop.sum(axis=1), purity=(abs(rho)**2).sum(axis=(1, 2)),
               level_population=tuple(host(p) for p in resolved) if resolved else None,
               initial_energy=e0, max_energy_drift=float(abs(out['energy']-e0).max()),
               final_packet=host(psi).reshape(action.ns, *action.levels) if count == 1 else None,
               chebyshev_orders=tuple(p[2] for p in plan),
               truncation_bound=expm1(sum(log1p(p[3]) for p in plan)),
               energy_center=action.center, energy_radius=action.radius)
    return out
