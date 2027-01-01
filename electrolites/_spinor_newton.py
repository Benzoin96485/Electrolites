"""Orbital Newton refinement for a stationary Dirac-Coulomb spinor density."""
import numpy as np

from ._population import array_module, host
from ._sf_dhf import adjoint, eigenpairs


def _canonical(u, f):
    a = adjoint(u) @ f @ u
    e, c = eigenpairs((.5*(a+adjoint(a)))[None])
    return e[0], u @ c[0]


class Rotations:
    """Real-linear Jacobian on complex occupied-to-complement rotations."""

    def __init__(self, system, d, f):
        self.system, self.xp = system, system.xp
        k = system.nelec
        _, p = self.xp.linalg.eigh(d)
        eo, self.o = _canonical(p[:, -k:], f)
        ev, self.v = _canonical(p[:, :-k], f)
        self.negative = int(self.xp.count_nonzero(ev < -system.c**2))
        self.g = adjoint(self.v) @ f @ self.o
        self.delta = ev[:, None]-eo
        self.scale = 1./self.xp.sqrt(self.xp.maximum(.05, self.xp.abs(self.delta)))

    def action(self, z):
        x = self.v @ z @ adjoint(self.o)
        v = self.system.potential(x+adjoint(x))
        return self.delta*z + adjoint(self.v) @ v @ self.o

    def hessian(self, block_size):
        """Real symmetric orbital response, real/imaginary parts interleaved."""
        xp, dim = self.xp, 2*self.g.size
        h = xp.empty((dim, dim))
        for i in range(0, dim, block_size):
            n = min(block_size, dim-i)
            u = xp.zeros((n, dim))
            r = xp.arange(n)
            u[r, i+r] = 1.
            y = self.action(u.view(xp.complex128).reshape(n, *self.g.shape))
            h[i:i+n] = xp.ascontiguousarray(y).view(xp.float64).reshape(n, -1)
        error = float(xp.max(xp.abs(h-h.T)))
        if not error < 1.e-9*max(1., float(xp.max(xp.abs(h)))):
            raise ArithmeticError('asymmetric RKB orbital Hessian')
        return .5*(h+h.T), error

    def step(self):
        xp = self.xp

        def real(x):
            return xp.ascontiguousarray(x).view(xp.float64).ravel()

        def rotation(y):
            return self.scale*y.view(xp.complex128).reshape(self.g.shape)

        def apply(y):
            return real(self.scale*self.action(rotation(y)))

        y = _krylov(apply, -real(self.scale*self.g))
        z = rotation(y)
        length = float(xp.linalg.norm(z))
        if not np.isfinite(length):
            raise ArithmeticError('nonfinite spinor rotation')
        z *= .35/max(length, .35)
        w = self.o+self.v @ z
        return w @ xp.linalg.solve(adjoint(w) @ w, adjoint(w))


def _krylov(action, rhs):
    """Real Arnoldi in scaled coordinates with signed excitation gaps.

    Two orthogonalization passes separate nearly free spin rotations from
    the remaining electronic spectrum. Only the small Hessenberg problem
    and projection coefficients reach the host.
    """
    xp = array_module(rhs)
    beta = float(xp.linalg.norm(rhs))
    if not beta:
        return xp.zeros_like(rhs)
    count = min(len(rhs), 96)
    basis = xp.empty((count+1, len(rhs)))
    basis[0] = rhs/beta
    h = np.zeros((count+1, count))
    b = np.zeros(count+1)
    b[0] = beta
    tol = max(1.e-14, min(1.e-11, 2.e-8*beta))
    for j in range(count):
        size = j+1
        p = basis[:size]
        w = action(basis[j])
        c = p @ w
        w -= c @ p
        r = p @ w
        w -= r @ p
        h[:size, j] = host(c+r)
        norm = h[size, j] = float(xp.linalg.norm(w))
        last = size == count or norm < 1.e-14
        if last or size % 4 == 0:
            a, target = h[:size+1, :size], b[:size+1]
            coeff = np.linalg.lstsq(a, target, rcond=1.e-12)[0]
            if last or np.linalg.norm(a@coeff-target) < tol:
                return xp.asarray(coeff) @ p
        basis[size] = w/norm


def _capacity(state, max_memory):
    """Cap the total workspace in bytes by the available device memory."""
    xp = state._system.xp
    budget = max_memory*1.e6
    resident = state.workspace_mb*1.e6
    if xp is not np:
        pool = xp.get_default_memory_pool()
        free = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
        budget = min(budget, resident+free)
    return budget


def _setup(state, max_memory, *, reserve=0, dimension=None, task='stability'):
    """Check the dense workspace and recover the orthonormal-frame density."""
    system, xp = state._system, state._system.xp
    system._check()
    k, m = system.nelec, system.m
    dim = 2*(2*m-k)*k if dimension is None else dimension
    budget = _capacity(state, max_memory)
    resident = state.workspace_mb*1.e6
    per_column = 8*512*m*m
    required = resident+reserve+8*(8*dim**2+128*m*m)+per_column
    if required > budget:
        raise MemoryError(f'dense spinor {task} needs {required/1.e6:.2f} MB')
    inv = xp.linalg.inv(system.ao)
    d = inv @ state.rkb_density @ inv.T
    return d, 1+int(min(budget-required, 144.e6)/per_column)


def stability(state, tolerance, max_memory):
    """Electronic Hessian after eliminating negative-energy rotations.

    Curvatures use the real and imaginary parts of the complex rotation
    amplitudes with the conventional stationary-equation factor (half the
    second derivative). The complement includes all negative eigenstates.
    """
    system = state._system
    d, block_size = _setup(state, max_memory)
    rot = Rotations(system, d, system.h+system.potential(d))
    return _curvature(rot, tolerance, block_size)


def _curvature(rot, tolerance, block_size, *, directions=False):
    xp, m = rot.xp, rot.system.m
    if rot.negative != m:
        raise ArithmeticError('unexpected negative branch in the RKB complement')
    split = 2*m*rot.system.nelec
    h, error = rot.hessian(block_size)
    dim = len(h)
    neg = h[:split, :split]
    cross = h[:split, split:]
    top = float(xp.linalg.eigvalsh(neg)[-1])
    if not top < -tolerance:
        raise ArithmeticError('negative orbital Hessian block is not negative definite')
    if dim > split:
        fixed = h[split:, split:]
        positive = host(xp.linalg.eigvalsh(fixed))
        coupling = xp.linalg.solve(neg, cross)
        schur = fixed-cross.T @ coupling
        schur = .5*(schur+schur.T)
        if directions:
            e, u = xp.linalg.eigh(schur)
            eigen = host(e)
            g = xp.ascontiguousarray(rot.g).view(xp.float64).ravel()
            z = xp.linalg.solve(neg, g[:split])
            model = (u, host(u.T@(g[split:]-cross.T@z)), coupling, z)
        else:
            eigen = host(xp.linalg.eigvalsh(schur))
    else:
        eigen, positive, model = np.zeros(0), np.zeros(0), None
    data = dict(electronic=eigen, fixed=positive, largest_negative=top,
                symmetry_error=error, tolerance=tolerance, dimension=dim,
                unstable=int(np.count_nonzero(eigen < -tolerance)),
                unresolved=int(np.count_nonzero(abs(eigen) <= tolerance)))
    return (data, model) if directions else data


def _trust(e, g, radius):
    """Minimize 2 g·z + z·diag(e)·z inside a Euclidean ball.

    At an exact saddle even the gradient projection along the bottom
    eigenspace can vanish. Fill the remaining radius in that space.
    """
    left = max(0., -e[0])
    d = e+left
    zero = d < 1.e-13
    x = np.divide(-g, d, out=np.zeros_like(g), where=~zero)
    length = np.linalg.norm(x)
    if length <= radius and np.linalg.norm(g[zero]) <= 1.e-13:
        if left > 0.:
            x[0] = np.copysign(np.sqrt(max(0., radius**2-length**2)), -g[0])
        return x
    right = left+np.linalg.norm(g)/radius
    for _ in range(64):
        mid = .5*(left+right)
        if mid in (left, right):
            break
        if np.linalg.norm(g/(e+mid)) > radius:
            left = mid
        else:
            right = mid
    return -g/(e+right)


class _InnerConvergenceError(RuntimeError):
    """A trial point failed the negative-energy stationarity test."""


def _trial(rot, model, y, e):
    """Retract a positive step, optimizing its negative complement locally."""
    xp, system = rot.xp, rot.system
    u, _, coupling, z = model
    pos = u @ xp.asarray(y)
    t = xp.concatenate((-z-coupling@pos, pos)).view(xp.complex128).reshape(rot.g.shape)
    n = rot.negative
    # At fixed positive coordinates V_-^dagger(F W - W Lambda) must
    # vanish, where Lambda is expressed in the nonorthogonal trial MOs.
    # On a soft spin rotation, the leading energy drop can be much
    # smaller than the quartic cost of not relaxing the stiff modes.
    # Correct those modes in the original chart using its local Hessian.
    soften = (abs(e[0]) < 1.e-5 and np.linalg.norm(y) > 1.e-3
              and np.linalg.norm(model[1]) < 1.e-5)
    if soften:
        inv_e = xp.asarray(np.divide(1., e, out=np.zeros_like(e), where=e > .02))
        initial, last = t.copy(), .1
    for it in range(32):
        w = rot.o+rot.v@t
        inv = xp.linalg.solve(adjoint(w)@w, adjoint(w))
        d = w@inv
        f = system.h+system.potential(d)
        a = f@w
        r = adjoint(rot.v)@(a-w@(inv@a))
        if soften and it < 12:
            g = xp.ascontiguousarray(r[n:]).view(xp.float64).ravel()
            p = u@(inv_e*(u.T@g))
            length = float(xp.linalg.norm(p))
            if not length < last:
                t, soften = initial, False
                continue
            last = length
            if length > 5.e-11:
                t[n:] -= p.view(xp.complex128).reshape(t[n:].shape)
                t[:n] -= r[:n]/rot.delta[:n]
                continue
            soften = False
        if float(xp.linalg.norm(r[:n])) < 5.e-11:
            return .5*(d+adjoint(d)), .5*(f+adjoint(f))
        t[:n] -= r[:n]/rot.delta[:n]
    raise _InnerConvergenceError('negative spinor relaxation did not converge')


def stabilize(state, tolerance, conv_tol_grad, max_cycle, max_memory):
    """Local min-max trust-region search from a converged determinant."""
    from .x2c_spinor import _finish, _trace
    system = state._system
    xp = system.xp
    d, block = _setup(state, max_memory)
    f = system.h+system.potential(d)
    radius, history = .35, []
    for it in range(max_cycle+1):
        rot = Rotations(system, d, f)
        data, model = _curvature(rot, tolerance, block, directions=True)
        residual = float(xp.linalg.norm(f@d-d@f))
        e1, e2 = _trace(system.h, d), .5*_trace(f-system.h, d)
        e = data['electronic']
        history.append(dict(energy=e1+e2+system.nuclear, residual=residual,
                            minimum=float(e[0]) if len(e) else None, unstable=data['unstable']))
        if not data['unstable'] and residual <= conv_tol_grad:
            if float(xp.linalg.norm(d-system.occupied(f, d))) > max(1.e-7, 10*conv_tol_grad):
                raise ArithmeticError('stabilized spinor determinant has non-Aufbau occupations')
            result = state if it == 0 else _finish(system, d, system.h, f, e1, e2, False,
                                                   residual, it, it)
            return dict(state=result, history=history, curvature=data)
        if it == max_cycle or model is None:
            break
        g = model[1]
        while radius > 1.e-9:
            y = _trust(e, g, radius)
            steps = [y]
            # At a saddle the sign chosen by a tiny residual or by the
            # eigensolver is arbitrary. Reflect the lowest eigenspace
            # and evaluate both downhill predictions on the manifold.
            if data['unstable']:
                mirror = y.copy()
                mirror[e-e[0] < 1.e-13] *= -1.
                if not np.array_equal(y, mirror) and (2*g+e*mirror)@mirror < 0.:
                    steps.append(mirror)
            best = None
            changes = []
            for step in steps:
                try:
                    d1, f1 = _trial(rot, model, step, e)
                except _InnerConvergenceError:
                    # A failed inner solve cannot supply a trial energy.
                    # Try the other side or reduce the trust radius.
                    continue
                predicted = float((2*g+e*step)@step)
                actual = .5*_trace(f+f1, d1-d)
                changes.append(actual)
                # The last Newton correction may be smaller than the precision
                # of the energy difference. Then require a reduced residual.
                small = abs(predicted) < 1.e-12 and abs(actual) < 1.e-12
                if (predicted < 0. and actual < .05*predicted or
                        small and float(xp.linalg.norm(f1@d1-d1@f1)) < residual):
                    if best is None or actual < best[0]:
                        best = actual, predicted, d1, f1
            if best is not None:
                actual, predicted, d, f = best
                history[-1].update(trial_changes=sorted(changes),
                                   failed_trials=len(steps)-len(changes))
                if actual < .75*predicted:
                    radius = min(.7, 1.6*radius)
                break
            radius *= .35
        else:
            raise RuntimeError('spinor stability step failed to lower the energy')
        del model
    raise RuntimeError(f'spinor stabilization did not converge in {max_cycle} cycles')
