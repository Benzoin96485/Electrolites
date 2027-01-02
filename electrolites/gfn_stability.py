"""Fixed-spin-number free-energy stability of a molecular GFN solution.

The tangent basis is scaled by the square root of the noninteracting
Fermi response. In it the noninteracting curvature is the identity.
"""
from copy import copy
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh
import torch

from .gfn import _density, _fermi, _thermal
from .xtb import _KB, _integer, _positive


def _susceptibility(energy, occupation, kt):
    """Positive magnitude of the Fermi divided difference (inverse Eh)."""
    i, j = np.triu_indices(len(energy))
    gap = energy[j]-energy[i]
    # f_i - f_j = f_i (1-f_j) (1-exp(-gap/kT)). This avoids cancellation
    # in a degenerate subspace and retains the diagonal limit f(1-f)/kT.
    weight = np.divide(-np.expm1(-gap/kt), gap, out=np.full_like(gap, 1/kt), where=gap > 0)
    response = np.empty((len(energy),)*2)
    response[i, j] = response[j, i] = occupation[i]*(1-occupation[j])*weight
    return response


class _Channel:
    """Real symmetric density variations with a vanishing trace."""

    def __init__(self, model, eps, f, kt, cutoff):
        w = _susceptibility(eps, f, kt)
        i, j = np.nonzero(np.triu(w > cutoff, 1))
        self.pairs = len(i)
        self.i = torch.as_tensor(i, device=model.s.device)
        self.j = torch.as_tensor(j, device=model.s.device)
        self.scale = model.value(np.sqrt(w[i, j]/2))
        self.n = len(eps)
        # Eliminate one chemical potential for each nonempty fractional
        # subspace. A Householder reflector sends sqrt(w_ii) to axis 0.
        active = np.flatnonzero(w.diagonal() > cutoff)
        self.diag = torch.as_tensor(active, device=model.s.device)
        s = np.sqrt(w.diagonal()[active])
        h = np.eye(len(s))
        if len(s):
            u = s.copy()
            u[0] += np.linalg.norm(s)
            h -= 2*np.outer(u, u)/(u@u)
        self.diagonal = model.value(s[:, None]*h[:, 1:])
        self.size = self.pairs+self.diagonal.shape[1]
        self.w = w

    def unpack(self, x):
        """Map unit-curvature coordinates into a spin MO density."""
        a = x.new_zeros((self.n, self.n))
        v = self.scale*x[:self.pairs]
        a[self.i, self.j] = a[self.j, self.i] = v
        a[self.diag, self.diag] = self.diagonal@x[self.pairs:]
        return a

    def pack(self, a):
        """Adjoint of unpack. Only the symmetric potential contributes."""
        x = self.scale*(a[self.i, self.j]+a[self.j, self.i])
        y = self.diagonal.T@a[self.diag, self.diag]
        return torch.cat((x, y))


class _Curvature:
    def __init__(self, mf, cutoff, *, freeze_solvent=False):
        self.m = m = mf._model
        self.coeff = m.value(mf.mo_coeff)
        eps = np.broadcast_to(mf.mo_energy, mf.occupations.shape)
        self.channels = [_Channel(m, e, f, mf._kt, cutoff)
                         for e, f in zip(eps, mf.occupations)]
        self.sizes = [ch.size for ch in self.channels]
        self.n = sum(self.sizes)
        # The energy Hessian acts only through populations. Differentiate
        # the electronic functional once and reuse this tape for matvecs.
        self.density = d = mf._spin_dm.detach().requires_grad_()
        state = m.populations(d if m.polarized else d.sum(0))
        # One-body and classical terms have zero density Hessian. A
        # frozen solvent retains the equilibrium orbitals but drops
        # the reaction kernel from the response.
        energy = sum(m.corrections(state, omit_reaction=freeze_solvent).values())
        self.first, = torch.autograd.grad(energy, d, create_graph=True)

    def unpack(self, x):
        return torch.stack([ch.unpack(v) for ch, v in zip(self.channels, x.split(self.sizes))])

    def to_ao(self, a):
        return self.coeff@a@self.coeff.mT

    def pack_ao(self, a):
        b = self.coeff.mT@a@self.coeff
        return torch.cat([ch.pack(v) for ch, v in zip(self.channels, b)])

    def potential(self, change):
        """Apply the interacting AO energy Hessian to a spin density tangent."""
        hv, = torch.autograd.grad(self.first, self.density, grad_outputs=change,
                                  retain_graph=True)
        return hv

    def action(self, vector):
        x = self.m.value(np.asarray(vector).reshape(self.n))
        change = self.to_ao(self.unpack(x))
        a = x+self.pack_ao(self.potential(change))
        if not torch.isfinite(a).all():
            raise RuntimeError('nonfinite GFN curvature')
        return a.cpu().numpy()

    def eigenpairs(self, k, method, tol, max_cycle):
        k = min(k, self.n)
        if not self.n:
            return np.zeros(0), np.empty((0, 0))
        if method == 'dense' or k == self.n or (method == 'auto' and self.n <= 40):
            eye = np.eye(self.n)
            a = np.stack([self.action(row) for row in eye])
            if not np.allclose(a.T, a, rtol=1.e-9, atol=1.e-10):
                raise RuntimeError('GFN stability Hessian is not symmetric')
            w, u = np.linalg.eigh((a+a.T)/2)
            return w[:k], u[:, :k].T
        op = LinearOperator((self.n, self.n), self.action, dtype=float)
        rng = np.random.default_rng(101)
        try:
            w, v = eigsh(op, k=k, which='SA', v0=rng.standard_normal(self.n),
                         tol=tol, maxiter=max_cycle)
        except ArpackNoConvergence as exc:
            raise RuntimeError('GFN stability eigenproblem failed to converge') from exc
        order = w.argsort()
        return w[order], v[:, order].T


@dataclass(frozen=True)
class Trial:
    """An Nα,Nβ conserving trial in the valence basis, before SCF."""
    energy: float
    density: np.ndarray
    occupations: np.ndarray


@dataclass(frozen=True)
class Stability:
    """Low dimensionless curvatures, residuals and spin AO directions.

    A negative curvature below minus the requested threshold certifies
    local instability. Null modes can occur under continuous symmetry.
    """
    eigenvalues: np.ndarray
    residuals: np.ndarray
    directions: np.ndarray
    dimension: int
    threshold: float
    _fields: np.ndarray = field(repr=False)
    _mf: object = field(repr=False)
    _model: object = field(repr=False)

    @property
    def stable(self):
        return bool(np.all(self.eigenvalues >= -self.threshold))

    def trial(self, step, root=0):
        """Construct a physical trial with the selected first derivative.

        Diagonalize the perturbed effective Hamiltonian separately for
        each spin and restore the electron counts with Fermi occupations.
        The resulting density can be passed to GFN.run(dm0).
        """
        mf = self._mf
        mf._check()
        if mf._model is not self._model:
            raise RuntimeError('stale GFN stability modes, recompute after SCF')
        if not len(self.eigenvalues):
            raise ValueError('no active density directions')
        root = _integer('root', root, 0, len(self.eigenvalues)-1)
        if isinstance(step, bool) or not isinstance(step, Real) or not np.isfinite(step):
            raise ValueError('step must be a finite real number')
        eps = np.broadcast_to(mf.mo_energy, mf.occupations.shape)
        fock = np.array([np.diag(e) for e in eps])-step*self._fields[root]
        levels, u = np.linalg.eigh(fock)
        occ = np.stack([_fermi(e, n, mf._kt) for e, n in zip(levels, mf.nelec)])
        c = mf.mo_coeff@u
        dm = (c*occ[:, None, :])@c.swapaxes(1, 2)
        if not mf.spin_polarized:
            dm = dm.sum(0)
        m = mf._model
        en = float(sum(m.energy(m.value(dm)).values()))+_thermal(occ, mf._kt)
        if not np.isfinite(en):
            raise RuntimeError('nonfinite GFN trial energy')
        return Trial(en, dm, occ)


@torch.enable_grad()
def stability(mf, nroots=1, *, method='auto', tol=1.e-9, max_cycle=200,
              cutoff=1.e-12, threshold=1.e-7):
    """Probe real collinear GFN free-energy stability at fixed spin numbers.

    Returns up to nroots modes. cutoff drops Fermi response weights below
    it in inverse Hartree. threshold is the dimensionless stability test.
    """
    mf._check()
    nroots = _integer('nroots', nroots, 1)
    max_cycle = _integer('max_cycle', max_cycle, 1)
    tol = _positive('tol', tol)
    cutoff = _positive('cutoff', cutoff)
    threshold = _positive('threshold', threshold)
    if method not in ('auto', 'dense', 'iterative'):
        raise ValueError("stability method must be 'auto', 'dense' or 'iterative'")
    op = _Curvature(mf, cutoff)
    w, vec = op.eigenpairs(nroots, method, tol, max_cycle)
    residuals = np.array([np.linalg.norm(op.action(v)-e*v) for v, e in zip(vec, w)])
    if not np.isfinite(w).all() or np.any(residuals > max(1.e-10, tol*10)*(1+abs(w))):
        raise RuntimeError('inaccurate GFN stability eigenpairs')
    response = np.stack([ch.w for ch in op.channels])
    fields = np.zeros((len(w), *response.shape))
    directions = np.empty_like(fields)
    for j, mode in enumerate(vec):
        a = op.unpack(op.m.value(mode))
        directions[j] = mf._numpy(op.to_ao(a))
        np.divide(mf._numpy(a), response, out=fields[j], where=response > cutoff)
    return Stability(w, residuals, directions, op.n, threshold, fields, mf, mf._model)


@dataclass(frozen=True)
class Search:
    """One auxiliary-Hamiltonian minimization and final SCF polish."""
    source: str
    step: float
    iterations: int
    optimizer_converged: bool
    pre_scf_energy: float
    scf_energy: float | None
    residual: float


@dataclass(frozen=True)
class Minimum:
    """Solution, local curvature check and complete minimization history."""
    mf: object
    stability: Stability
    energies: tuple[float, ...]
    searches: tuple[Search, ...]


class _Functional:
    """Free energy as a function of a symmetric auxiliary Hamiltonian.

    Optimizing this parameter keeps both spin densities N-representable.
    Each spin Fermi level follows the auxiliary spectrum at every step.
    """
    def __init__(self, mf, dm0):
        self.m = m = mf._model
        self.kt = _KB*_positive('temperature', mf.temperature)
        self.nelec = mf.nelec
        val, vec = torch.linalg.eigh(m.s)
        if float(val[0]) < 1.e-8:
            raise ValueError('GFN overlap is nearly singular')
        self.x = vec*val.rsqrt()
        h = self.x.T@m.fock(mf._initial(dm0))@self.x
        self.start = mf._numpy(h)

    def __call__(self, flat):
        m = self.m
        h = m.value(flat.reshape(self.start.shape))
        eps, u = torch.linalg.eigh((h+h.mT)/2)
        levels = np.broadcast_to(eps.cpu().numpy(), (2, eps.shape[-1]))
        occ = np.stack([_fermi(e, n, self.kt) for e, n in zip(levels, self.nelec)])
        c = self.x@u
        d = _density(c, m.value(occ))
        self.dm = d if m.polarized else d.sum(0)
        energy = float(sum(m.energy(self.dm).values()))+_thermal(occ, self.kt)
        f = m.fock(m.populations(self.dm))
        delta = c.mT@f@c-torch.diag_embed(eps)
        weight = m.value(np.stack([_susceptibility(e, y, self.kt)
                                   for e, y in zip(levels, occ)]))
        # The entropy supplies -eps in delta. Subtract the spin chemical
        # potential response to enforce Tr(dP_s)=0 for every variation.
        w = weight.diagonal(dim1=-2, dim2=-1)
        dmu = (w*delta.diagonal(dim1=-2, dim2=-1)).sum(1)/w.sum(1).clamp(min=1.e-290)
        g = -weight*(delta-torch.diag_embed(dmu[:, None].expand(w.shape)))
        if not m.polarized:
            g = g.sum(0)
        g = u@g@u.mT
        if not np.isfinite(energy) or not torch.isfinite(g).all():
            raise RuntimeError('nonfinite GFN minimization objective')
        return energy, ((g+g.mT)/2).cpu().numpy().ravel()


def _polish(mf, dm0, maxiter, source, step, searches):
    trial = copy(mf)
    trial._setup()
    fn = _Functional(trial, dm0)
    result = minimize(fn, fn.start.ravel(), method='L-BFGS-B', jac=True,
                      options=dict(gtol=1.e-9, ftol=1.e-15, maxiter=maxiter, maxls=40))
    energy, _ = fn(result.x)
    # Saturated occupations may give vanishing auxiliary derivatives with
    # a nonzero SCF residual. Require the original self-consistent equations.
    try:
        trial.run(trial._numpy(fn.dm))
    except RuntimeError as exc:
        if 'SCF did not converge' not in str(exc):
            raise
        searches.append(Search(source, step, result.nit, bool(result.success), energy,
                               None, trial.residual))
        return None
    searches.append(Search(source, step, result.nit, bool(result.success), energy,
                           trial.e_tot, trial.residual))
    return trial


def minimum(mf, dm0=None, *, maxiter=120, max_follow=5, **stability_options):
    """Find a locally stable stationary state, retaining the initial object.

    Start at a converged reference when supplied, or minimize the ensemble
    energy followed by an SCF polish. For a negative mode compare the two
    signs after reoptimization. Only lower converged states are accepted.
    """
    maxiter = _integer('maxiter', maxiter, 1)
    max_follow = _integer('max_follow', max_follow, 0)
    searches = []
    if mf.converged and dm0 is None:
        mf._check()
        current = mf
    else:
        current = _polish(mf, dm0, maxiter, 'initial', 0., searches)
        if current is None:
            raise RuntimeError('GFN minimization failed the final SCF convergence check')
    energies = [current.e_tot]
    if current.resolve_degeneracy:
        trial = current._frontier_trial()
        if trial is not None:
            candidate = _polish(current, current._numpy(trial), maxiter,
                                'frontier', 0., searches)
            if candidate is None or candidate.e_tot >= current.e_tot-1.e-12:
                raise RuntimeError('finite frontier transfer lowered energy but failed SCF')
            current = candidate
            energies.append(current.e_tot)
    for iteration in range(max_follow+1):
        modes = stability(current, **stability_options)
        if modes.stable:
            return Minimum(current, modes, tuple(energies), tuple(searches))
        if iteration == max_follow:
            raise RuntimeError('negative GFN curvature remains after max_follow steps')
        best = current
        for sign in (-1., 1.):
            # A typical thermally active direction scales as 1/sqrt(kT).
            # Backtrack until the actual trial energy has decreased.
            h = sign*np.sqrt(current._kt)
            for _ in range(14):
                initial = modes.trial(h)
                if initial.energy < current.e_tot-1.e-13:
                    candidate = _polish(current, initial.density, maxiter, 'mode', h, searches)
                    if candidate is not None and candidate.e_tot < best.e_tot-1.e-13:
                        best = candidate
                    break
                h /= 2
        if best is current:
            raise RuntimeError('negative curvature detected but no lower GFN solution converged')
        current = best
        energies.append(current.e_tot)
