"""Analytic electric response for projected CISDT, CCSDT and CCSDTQ.

Use a converged ProjectedTriples or CCSDTQ instance. These are fixed-orbital
molecular properties, including amplitudes and their Lagrange multipliers.
Choose Response for spectral residues or Krylov for iterative shifted solves.
"""
from numbers import Integral, Real

import numpy as np
from pyscf import lib

from ._population import host
from .ccsdtq import CCSDTQ
from ._cc_spectrum import c6, response

__all__ = ['Response', 'Krylov', 'estimate', 'estimate_krylov', 'polarizability', 'c6']


def _method(calc, *, derivatives=False):
    if not isinstance(calc, CCSDTQ):
        raise TypeError('a ProjectedTriples or CCSDTQ calculation is required')
    method = getattr(calc, 'method', 'ccsdtq')
    if derivatives:
        from .projected_triples import _METHODS
        if method in _METHODS:
            return method
    if method not in ('cisdt', 'ccsdt', 'ccsdtq'):
        raise ValueError('supported methods are CISDT, CCSDT and CCSDTQ')
    return method


def estimate(calc):
    """Approximate additional memory for dense response in decimal MB."""
    linear = _method(calc) == 'cisdt'
    plan = calc.estimate()
    from ._projected_derivatives import length
    m, k = plan.amplitudes+1, plan.ket_size
    links = 0 if linear else length(calc._space()[0])
    # The eigensolve for pole residues is on the host, even on CUDA.
    spectral = 16.*m*m*9
    # Host setup retains the operator matrices, indices and a copy of
    # device link tables. Include space for complex factorization.
    setup = 32.*m*k+16.*links+1.e6*plan.links_mb
    work = 8.*((0 if linear else 8*m*k)+28*m*m+16*links+96*k)
    cuda = calc.device == 'cuda'
    return dict(amplitudes=m-1, ket_size=k, splits=links,
                host_mb=max(setup+(0 if cuda else work), spectral)*1.e-6,
                device_mb=work*1.e-6 if cuda else 0.)


def _budget(calc, op, memory):
    plan = estimate(calc)
    limit = calc.max_memory if memory is None else memory
    if plan['host_mb'] > limit-lib.current_memory()[0]:
        raise MemoryError(f"projected response needs about {plan['host_mb']:.1f} additional host MB")
    if op.xp is not np:
        xp = op.xp
        free = (xp.cuda.runtime.memGetInfo()[0]+xp.get_default_memory_pool().free_bytes())*9.e-7
        if plan['device_mb'] > free:
            raise MemoryError(f"projected response needs about {plan['device_mb']:.1f} device MB")
    return plan


def _relative(xp, residue, rhs):
    norm = xp.linalg.norm(rhs, axis=0)
    r = xp.linalg.norm(residue, axis=0)/xp.maximum(norm, 1.e-14)
    return float(r.max())


def _solve(xp, j, b, tol):
    try:
        x = xp.linalg.solve(j, -b)
    except np.linalg.LinAlgError as err:
        raise RuntimeError('singular projected response matrix') from err
    rel = _relative(xp, j @ x+b, b)
    if not rel <= tol:
        raise RuntimeError(f'projected response relative residual {rel:.3g} exceeds {tol:.3g}')
    return x, rel


def _ci(h, t, xp):
    """Energy and normalized residual, their Jacobian, and a Hessian action."""
    c = t.copy()
    c[0] = 1.
    f = h @ c
    j = h[:, 1:]-t[:, None]*h[0, 1:]
    j[1:] -= f[0]*xp.eye(len(t)-1)
    f[1:] -= f[0]*t[1:]

    def hessian(left):
        k = -left[1:, None]*h[0, 1:]
        return k+k.T

    return f, j, hessian


def _cc(h, t, alg):
    y, bar = alg.transformed(t, h)

    def hessian(left):
        return alg.hessian(t, y, bar, left)[1:, 1:]

    return bar[:, 0], alg.jacobian(bar)[:, 1:], hessian


class _State:
    """Validated projected state with optional AO moment operators."""

    def _prepare(self, calc, tol, ground_tol, max_memory, fields, *, derivatives=False):
        self.method = _method(calc, derivatives=derivatives)
        for val in (tol, ground_tol):
            if isinstance(val, bool) or not isinstance(val, Real) or not 0 < val < 1:
                raise ValueError('response and ground-state tolerances must be between zero and one')
        if not calc.converged:
            raise ValueError('converge the projected calculation first')
        op = calc._prepare()
        if not calc.converged or calc.amplitudes is None:
            raise ValueError('calculation changed after convergence')
        limit = calc.max_memory if max_memory is None else max_memory
        if not isinstance(limit, Real) or isinstance(limit, bool) or not 0 < limit < np.inf:
            raise ValueError('max_memory must be finite and positive in MB')
        self.tol, self.xp = tol, op.xp
        self.backend = calc.device
        self.e_tot = calc.e_tot
        ao = None
        if fields:
            mf, mol = calc.mf, calc.mf.mol
            with mol.with_common_orig((0., 0., 0.)):
                ao = mol.intor('int1e_r')
            dm = host(mf.make_rdm1())
            if dm.ndim == 3:
                dm = dm.sum(axis=0)
            self.dipole = mol.atom_charges() @ mol.atom_coords()-np.einsum('ij,xij->x', dm, ao)
        return op, calc._vector(op, calc.amplitudes), ao

    def _check(self, f, energy, ground_tol):
        self.amplitude_residual = float(self.xp.linalg.norm(f[1:]))
        if not (self.amplitude_residual <= ground_tol and abs(float(f[0])-energy) <= ground_tol):
            raise ValueError('amplitudes fail the projected ground-state check')

    def _variational(self, calc, op, t, ground_tol):
        # A real CI Hamiltonian is symmetric. In intermediate normalization
        # the exact multiplier is t/(1+t.t), with adjoint residual R/(1+t.t).
        with op.workers():
            _, f = op.evaluate(t)
        self._check(f, calc.e_corr, ground_tol)
        self.op = op
        t[0] = 1.
        scale = float(t @ t)
        self.right, self.left = t, t/scale
        self.adjoint_residual = self.amplitude_residual/scale


class _Ground(_State):
    """Ground and stationary adjoint equations, optionally with dipole response."""

    def __init__(self, calc, *, tol=1.e-9, ground_tol=1.e-7, max_memory=None, fields=False):
        from ._projected_derivatives import assemble
        op, t, ao = self._prepare(calc, tol, ground_tol, max_memory, fields)
        if not fields and self.method == 'cisdt':
            self._variational(calc, op, t, ground_tol)
            return
        self.estimate = _budget(calc, op, max_memory)
        xp = self.xp
        h, alg = assemble(calc, op, ao, linear=self.method == 'cisdt')

        def derivatives(matrix):
            if self.method == 'cisdt':
                return _ci(matrix, t, xp)
            return _cc(matrix, t, alg)

        f, j, hessian = derivatives(h[0])
        self._check(f, calc.e_corr, ground_tol)
        self.lam, self.adjoint_residual = _solve(xp, j[1:].T, j[0], tol)
        left = xp.concatenate((xp.ones(1), self.lam))
        if not fields:
            self.op = op
            self.left = left @ alg.columns(op.coefficients(-t), short=True)
            self.right = op.coefficients(t)
            return
        self.j = j[1:].copy()
        self.k = hessian(left)
        self.xi = xp.empty((len(t)-1, 3))
        self.eta = xp.empty((3, len(t)-1))
        for i, x in enumerate(h[1:]):
            u, v, _ = derivatives(x)
            self.dipole[i] -= float(left @ u)
            self.xi[:, i] = u[1:]
            self.eta[i] = left @ v


class Response(_Ground):
    """Fixed-MO projected linear response in a nondegenerate state.

    Input tolerances apply to the norm of the amplitude residual and
    to the relative residuals of each linear solve. Properties use
    atomic units. No additional SCF calculations are performed.
    """

    def __init__(self, calc, *, tol=1.e-9, ground_tol=1.e-7, max_memory=None):
        super().__init__(calc, tol=tol, ground_tol=ground_tol, max_memory=max_memory,
                         fields=True)

    def _one(self, z):
        xp = self.xp
        z = z if z.imag else z.real
        d = z*xp.eye(len(self.j))
        x, ex = _solve(xp, self.j-d, self.xi, self.tol)
        if z.real:
            y, ey = _solve(xp, self.j+d, self.xi, self.tol)
        else:
            y, ey = x.conj(), ex
        a = self.eta @ x+(self.eta @ y).T+y.T @ (self.k @ x)
        return -0.5*host(a+a.T), max(ex, ey)

    def polarizability(self, freq=0.):
        """Length-gauge tensor at omega+i*gamma (Eh), or a sequence of frequencies."""
        return response(freq, self._one, adjoint_residual=self.adjoint_residual,
                        amplitude_residual=self.amplitude_residual,
                        backend=self.backend, method=self.method,
                        definition='fixed-orbital projected linear response')

    def poles(self, *, group_tol=1.e-8, imag_tol=1.e-8, max_condition=1.e9):
        """Positive real poles and grouped dipole-residue tensors on the host.

        Return coefficients of 1/(omega_n-z). Near-degenerate roots are
        summed before computing the reported oscillator strength. Refuse
        a complex, unstable or poorly conditioned eigenbasis.
        """
        for a in (group_tol, imag_tol):
            if not isinstance(a, Real) or isinstance(a, bool) or not 0 <= a < np.inf:
                raise ValueError('spectral tolerances must be finite and nonnegative')
        if (not isinstance(max_condition, Real) or isinstance(max_condition, bool)
                or not 1 <= max_condition < np.inf):
            raise ValueError('max_condition must be at least one')
        j, k, eta, xi = map(host, (self.j, self.k, self.eta, self.xi))
        e, r = np.linalg.eig(j)
        if not np.all(np.isfinite(e)) or abs(e.imag).max() > imag_tol:
            raise ValueError('complex excitation energies in the projected Jacobian')
        if np.any(e.real <= 0.):
            raise ValueError('nonpositive excitation energy in the projected Jacobian')
        cond = np.linalg.cond(r)
        if not cond <= max_condition:
            raise ValueError(f'ill-conditioned projected eigenvectors ({cond:.3g})')
        idx = np.argsort(e.real)
        e, r = e[idx], r[:, idx]
        a = np.linalg.solve(r, xi)
        left = eta @ r-a.T @ ((r.T @ k @ r)/(e[:, None]+e[None, :]))
        dyad = left.T[:, :, None]*a[:, None, :]
        dyad = .5*(dyad+dyad.swapaxes(1, 2))
        energy, tensors, strengths, counts = [], [], [], []
        start = 0
        while start < len(e):
            end = start+1
            while end < len(e) and abs(e[end]-e[start]) <= group_tol:
                end += 1
            block = dyad[start:end]
            total = block.sum(axis=0)
            strength = (2./3.)*np.dot(e[start:end], block.trace(axis1=1, axis2=2))
            if max(abs(total.imag).max(), abs(strength.imag)) > max(imag_tol, 1.e-12):
                raise ValueError('complex pole residue, check the stability and grouping')
            tensors.append(total.real)
            energy.append(e[start:end].real.mean())
            strengths.append(strength.real)
            counts.append(end-start)
            start = end
        return dict(energy=np.array(energy), residue=np.stack(tensors),
                    oscillator_strength=np.array(strengths), multiplicity=np.array(counts),
                    eigenvector_condition=cond)


def estimate_krylov(calc, *, max_space=32, fields=True):
    """Working storage for restarted linear solves, excluding density formation."""
    from ._projected_krylov import plan
    _method(calc)
    if not isinstance(fields, bool):
        raise ValueError('fields must be boolean')
    return plan(calc, max_space, fields)


class _IterativeGround(_State):
    def __init__(self, calc, *, tol=1.e-9, ground_tol=1.e-7, max_memory=None,
                 max_space=32, max_cycle=160, fields=False, quadratic=False):
        from ._projected_krylov import Action, assemble, budget, solve
        if isinstance(max_cycle, bool) or not isinstance(max_cycle, Integral) or max_cycle < 1:
            raise ValueError('max_cycle must be a positive integer')
        op, t, ao = self._prepare(calc, tol, ground_tol, max_memory, fields)
        self.max_space, self.max_cycle = max_space, max_cycle
        linear = self.method == 'cisdt'
        self.estimate = budget(calc, self.xp, max_memory, max_space, fields, quadratic=quadratic)
        if linear and not fields:
            self._variational(calc, op, t, ground_tol)
            return
        h, moments, products = assemble(calc, op, ao, self.estimate, linear)
        a = Action(op, t, h, products)
        self._check(a.f, calc.e_corr, ground_tol)
        self.gaps = op.gap[1:]
        if linear:
            norm = float(a.c @ a.c)
            self.lam = a.c[1:]/norm
            # Normalize the CI adjoint check in exactly the same units as
            # a GMRES solve. For a loosely converged ground state, solve
            # the actual linear equation if the variational guess falls short.
            self.adjoint_residual = _relative(
                self.xp, a.jt(self.lam[:, None])[:, 0]+a.b, a.b)
            self.adjoint_iterations = 0
        if not linear or self.adjoint_residual > tol:
            x, self.adjoint_residual, self.adjoint_iterations = solve(
                self.xp, a.jt, a.b[:, None], self.gaps, [0.], tol, max_space, max_cycle)
            self.lam = x[:, 0]
        a.moments(self, moments)
        if quadratic:
            self._operators = moments
        if fields:
            self._action = a
        else:
            self.op = op


class Krylov(_IterativeGround):
    """Fixed-orbital response using independent, right-preconditioned GMRES solves.

    max_space counts Arnoldi vectors between restarts. max_cycle counts
    matrix applications in the iteration, excluding residual checks.
    The full pole decomposition requires the dense Response class.
    """

    def __init__(self, calc, *, tol=1.e-9, ground_tol=1.e-7, max_memory=None,
                 max_space=32, max_cycle=160):
        super().__init__(calc, tol=tol, ground_tol=ground_tol, max_memory=max_memory,
                         max_space=max_space, max_cycle=max_cycle, fields=True)

    def _one(self, z):
        from ._projected_krylov import apply, solve
        xp = self.xp
        z = z if z.imag else z.real
        b, shifts = self.xi, [z]*3
        if z.real:
            b = xp.concatenate((b, b), axis=1)
            shifts += [-z]*3
        xy, error, it = solve(xp, self._action.j, b, self.gaps, shifts,
                              self.tol, self.max_space, self.max_cycle)
        self.iterations[z] = it
        x = xy[:, :3]
        y = xy[:, 3:] if z.real else x.conj()
        a = self.eta @ x+(self.eta @ y).T+y.T @ apply(self._action.k, x, xp)
        return -.5*host(a+a.T), error

    def polarizability(self, freq=0.):
        """Return the dipole tensor and maximum physical relative residual."""
        self.iterations = {}
        return response(freq, self._one, adjoint_residual=self.adjoint_residual,
                        amplitude_residual=self.amplitude_residual,
                        backend=self.backend, method=self.method,
                        definition='fixed-orbital projected linear response',
                        solver='krylov', iterations=self.iterations,
                        adjoint_iterations=self.adjoint_iterations)


def polarizability(calc, freq=0., *, solver='dense', **kwargs):
    """Initialize the response problem and return the electric polarizability."""
    if solver not in ('dense', 'krylov'):
        raise ValueError("solver must be 'dense' or 'krylov'")
    cls = Krylov if solver == 'krylov' else Response
    return cls(calc, **kwargs).polarizability(freq)
