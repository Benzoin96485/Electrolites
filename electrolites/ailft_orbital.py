"""Spin-adapted state-averaged orbital optimization before three-shell AILFT.

The objective is a restricted CI average in an s+p+d space, in hartree.
The ligand-field fit is a separate postprocessing step. See
docs/M4_AILFT_ORBITAL.md for root selection, gradients and limitations.
"""
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from pyscf import ao2mo
from scipy.linalg import expm

from . import ailft, ailft_shells as sh, ailft_three as three, qdpt
from ._ailft_average import Average, Ensemble, LostState, _number
from ._population import host, real_array


def active_average(h1, h2, nelec, labels=three.LABELS, **options):
    """State average and spin-traced 1/2-RDM of a supplied active Hamiltonian.

    See Problem for the spins, weights, roots, limits, core_holes, gap_tol,
    min_valence, dense_limit and backend options. No inactive energy here.
    h2 in PySCF chemists' ordering. Axes in s, p, d order, as for three.fit.
    """
    ensemble = Ensemble(three.layout(labels), nelec, **options)
    return ensemble.evaluate(three._one(h1), three._two(h2))


@dataclass
class Point:
    """One orbital frame. Energies include the inactive and nuclear terms.

    For a right rotation exp(K), dE = sum_{p>q} gradient[p,q] * K[p,q]
    for allowed K in the caller's MO ordering. average is active-only.
    shell_gradient is the unrestricted 9-by-9 submatrix in s,p,d order,
    including derivatives omitted when active_rotation is disabled.
    """
    energy: float
    ecore: float
    grad_norm: float
    metal_overlap: dict
    average: Average
    gradient: np.ndarray = field(repr=False)
    shell_gradient: np.ndarray = field(repr=False)
    rotation: np.ndarray = field(repr=False)
    mo_coeff: np.ndarray = field(repr=False)


@dataclass
class Result:
    """A stationary point in the requested rotation space and optional fit."""
    point: Point
    history: tuple
    field: three.ThreeShell | None = None


@dataclass
class Curvature:
    """Derivatives along a supplied right generator in radians.

    second = fixed_ci + response. spin_response contains the latter
    contribution before multiplying by the spin weights.
    """
    energy: float
    first: float
    second: float
    fixed_ci: float
    response: float
    spin_response: dict
    gap: dict


def _eri_derivatives(g, a):
    """Project one AO/MO tensor axis at a time, carrying two derivatives.

    The next axis to transform is first, the newly projected one moves to
    the end. The original index order is restored after four projections.
    """
    terms = [g]
    for _ in range(4):
        out = [None]*3
        for i, x in enumerate(terms):
            for j in range(3-i):
                y = (a[j].T @ x.reshape(len(x), -1)).reshape((9,)+x.shape[1:])
                y = y.transpose(1, 2, 3, 0)
                if i == j == 1:
                    y *= 2  # Leibniz cross term
                if out[i+j] is None:
                    out[i+j] = y
                else:
                    out[i+j] += y
        terms = out
    return tuple(map(host, terms))


class _Integrals:
    """One dense working-MO tensor. Frozen doubly occupied MOs are folded in."""

    def __init__(self, mf, mo, frozen_core, work, nc, nelec, xp, max_memory):
        self.xp = xp
        n = self.n = len(work)
        self.nc = nc
        # Dominant dense arrays. Additional AO/DF, CI and library scratch
        # can exceed this estimate. Do not form the tensor before the check.
        required = 8.e-6*max(2*n**4, n**4+9*n**3+3*81*n*n)
        self.max_memory = _number(max_memory, 'max_memory')
        if required > self.max_memory:
            raise MemoryError(f'working MO integrals need about {required:.1f} MB, '
                              'freeze more inactive/virtual orbitals or raise max_memory')
        ne = nc+(nelec+1)//2, nc+nelec//2
        h, g, e, _ = qdpt._hamiltonian(mf, mo[:, frozen_core+work], len(frozen_core),
                                       n, ne, 'cpu', getattr(mf, 'with_df', None) is not None)
        self.constant = float(e)
        self.h = xp.asarray(h)
        self.g = xp.asarray(ao2mo.restore(1, g, n))

    def _jk(self, dm):
        n = self.n
        j = self.g.reshape(n*n, -1) @ dm.ravel()
        return j.reshape(n, n) - .5*self.xp.einsum('prqs,rs->pq', self.g, dm)

    def derivatives(self, rotation, generator):
        """Return inactive and active integral derivatives through order two."""
        xp, n, nc = self.xp, self.n, self.nc
        required = 8.e-6*(n**4+36*n**3+4*81*n*n)
        if required > self.max_memory:
            raise MemoryError(f'curvature projection needs about {required:.1f} MB')
        u, k = xp.asarray(rotation), xp.asarray(generator)
        du = u @ k
        columns = (u, du, du @ k)
        a = [c[:, nc:nc+9] for c in columns]
        h = [self.h, xp.zeros_like(self.h), xp.zeros_like(self.h)]
        core = np.array([self.constant, 0., 0.])
        if nc:
            c, dc, ddc = (b[:, :nc] for b in columns)
            d = 2*c @ c.T
            d1 = 2*(dc @ c.T+c @ dc.T)
            d2 = 2*(ddc @ c.T+2*dc @ dc.T+c @ ddc.T)
            v = self._jk(d)
            h = [self.h+v, self._jk(d1), self._jk(d2)]
            core[0] += float(xp.vdot(d, self.h+.5*v))
            core[1] = float(xp.vdot(d1, h[0]))
            core[2] = float(xp.vdot(d2, h[0])+xp.vdot(d1, h[1]))

        # d^k(A^T h_c A), reusing the product h_c A and its derivatives.
        b0 = h[0] @ a[0]
        b1 = h[0] @ a[1]+h[1] @ a[0]
        b2 = h[0] @ a[2]+2*h[1] @ a[1]+h[2] @ a[0]
        one = (a[0].T @ b0, a[0].T @ b1+a[1].T @ b0,
               a[0].T @ b2+2*a[1].T @ b1+a[2].T @ b0)
        return core, tuple(map(host, one)), _eri_derivatives(self.g, a)

    def evaluate(self, rotation, ensemble):
        """CI average and derivative with respect to local right rotations."""
        xp, n, nc = self.xp, self.n, self.nc
        active = slice(nc, nc+9)
        u = xp.asarray(rotation)
        c, a = u[:, :nc], u[:, active]
        ecore, h = self.constant, self.h
        if nc:
            dm = 2*(c @ c.T)
            vc = self._jk(dm)
            h = h+vc
            ecore += float(xp.vdot(dm, self.h+.5*vc))

        # Only three indices of the working tensor need an active projection.
        t = (a.T @ self.g.reshape(n, -1)).reshape(9, n, -1)
        t = (a.T @ t).reshape(9, 9, n, n)
        t = (t @ a).transpose(2, 3, 0, 1)
        paaa = u.T @ t.reshape(n, -1)
        avg = ensemble.evaluate(host(a.T @ h @ a), host(paaa[active].reshape((9,)*4)))
        one, two = xp.asarray(avg.dm1), xp.asarray(avg.dm2)
        f = h+self._jk(a @ one @ a.T)
        # Generalized Fock columns for the inactive, active and empty orbitals.
        gen = xp.zeros((n, n))
        if nc:
            gen[:, :nc] = 2*u.T @ f @ c
        gen[:, active] = u.T @ h @ a @ one + paaa @ two.reshape(9, -1).T
        gen = host(gen)
        grad = 2*(gen-gen.T)
        eps = host(xp.diag(u.T @ f @ u))
        occ = np.r_[np.full(nc, 2.), np.diag(avg.dm1), np.zeros(n-nc-9)]
        # A positive diagonal scale for quasi-Newton search, not a Hessian.
        diag = 2*abs((eps[:, None]-eps)*(occ[:, None]-occ))
        if avg.counts != avg.dimensions:
            # In a low-root RAS average the CI can absorb much of a
            # shell-to-shell rotation through single substitutions. The
            # unrelaxed core-valence separation can then be far too stiff.
            diag[active, active] = np.minimum(diag[active, active], .04)
        return avg, ecore, grad, np.maximum(diag, .02)



def _axes(columns, shells, nmo):
    active = []
    for shell in shells:
        c = np.asarray(columns[shell.label])
        if (c.shape != (shell.size,) or c.dtype.kind not in 'iu'
                or c.min() < 0 or c.max() >= nmo):
            raise ValueError(f'{shell.label} needs {shell.size} orbital columns')
        active.extend(map(int, c))
    return active


def _mask(ensemble, shells, nc, n, internal):
    """Identify rotations that can change the projected CI space."""
    mask = np.zeros((n, n), bool)
    mask[nc+9:, :nc] = True
    for i, s in enumerate(shells):
        si = slice(nc+s.cut.start, nc+s.cut.stop)
        mask[si, :nc] = any(x[i] < 2*s.size for x in ensemble.allowed)
        mask[nc+9:, si] = any(x[i] for x in ensemble.allowed)
        for j, t in enumerate(shells[:i]):
            sj = slice(nc+t.cut.start, nc+t.cut.stop)
            mask[si, sj] = internal and (j, i) in ensemble.coupled
    return mask | mask.T


class Problem:
    """Three-shell spin-free orbital problem starting at supplied real MOs.

    Like three.three_shell, columns maps s, p and d labels to MO indices.
    The first remaining MOs in input order form the closed inactive core.
    limits and core_holes have exactly the same meaning as in three.fit.
    frozen is a sequence of original column indices, including any active
    columns to fix. active_rotation=False omits direct shell-to-shell steps.

    spins are S values. weights give total weight per spin in that order,
    by default equal. Within a spin, average equally over all multiplets
    (roots='all') or over the lowest k (roots={S: k, ...}). 'valence' takes
    k from the minimal d shell and checks the minimum squared singular value
    of the projection onto filled s and p against min_valence. A finite
    gap greater than gap_tol (Eh) is required if a spin sector is truncated.

    max_memory in MB checks the estimated dense working integral arrays.
    dense_limit bounds determinants per block for an explicit CI or fit.
    """

    def __init__(self, mf, mo_coeff, columns, nelec, *, atom=0, spins=None, weights=None,
                 limits=None, core_holes=None, roots='all', gap_tol=1.e-7, min_valence=.5,
                 dense_limit=2000, backend='cpu', frozen=(), active_rotation=True,
                 min_overlap=.5, max_memory=2000):
        mol = mf.mol
        sh._check(mf, atom, backend, None, None, None)
        if (hasattr(mol, 'lattice_vectors') or mol.has_ecp()
                or getattr(mf, 'with_x2c', None) is not None
                or getattr(mf, 'with_solvent', None) is not None):
            raise NotImplementedError('use an all-electron nonrelativistic molecule in vacuum')
        if not isinstance(columns, dict):
            raise ValueError('columns must map shell labels to MO column indices')
        if not isinstance(active_rotation, bool):
            raise ValueError('active_rotation must be a boolean')
        self.min_overlap = _number(min_overlap, 'min_overlap')
        if self.min_overlap > 1.:
            raise ValueError('min_overlap must be at most 1')
        self.mf, self.atom, self.nelec = mf, atom, nelec
        self.shells = three.layout(columns)
        mo = real_array(np, host(mo_coeff), 'mo_coeff')
        if mo.ndim != 2 or mo.shape[0] != mol.nao:
            raise ValueError('mo_coeff must be a real matrix with one row per AO')
        nmo = mo.shape[1]
        active = _axes(columns, self.shells, nmo)
        self.columns = {s.label: active[s.cut] for s in self.shells}
        if limits is not None and not isinstance(limits, dict):
            limits = tuple(limits)
        self.ensemble = Ensemble(self.shells, nelec, spins=spins, weights=weights,
                                 limits=limits, core_holes=core_holes, roots=roots,
                                 gap_tol=gap_tol, min_valence=min_valence,
                                 dense_limit=dense_limit, backend=backend)
        self.mo, ncore = sh._orbitals(mol, mo, nelec, active)
        if not np.allclose(mo.T @ mol.intor_symmetric('int1e_ovlp') @ mo,
                           np.eye(nmo), rtol=0., atol=1.e-8):
            raise ValueError('all supplied MOs must be S-orthonormal')
        self._overlap(mo)
        remaining = [i for i in range(nmo) if i not in active]
        self.core = remaining[:ncore]
        frozen = np.asarray(frozen)
        if frozen.ndim != 1 or (frozen.size and (
                frozen.dtype.kind not in 'iu' or frozen.min() < 0 or frozen.max() >= nmo
                or len(np.unique(frozen)) != len(frozen))):
            raise ValueError('frozen must list distinct MO column indices')
        self.frozen = tuple(map(int, frozen))
        fixed = [i for i in self.core if i in self.frozen]
        core = [i for i in self.core if i not in self.frozen]
        virt = [i for i in remaining[ncore:] if i not in self.frozen]
        work = core+active+virt
        self._ix = np.ix_(work, work)
        self._unit = np.eye(nmo)
        self._mask = mask = np.zeros((nmo, nmo), bool)
        mask[self._ix] = _mask(self.ensemble, self.shells, len(core), len(work), active_rotation)
        mask[frozen.astype(int), :] = mask[:, frozen.astype(int)] = False
        self._pairs = np.nonzero(np.tril(mask, -1))
        self.pairs = tuple(zip(*[v.tolist() for v in self._pairs]))
        self._ints = _Integrals(mf, mo, fixed, work, len(core), nelec, self.ensemble.xp, max_memory)
        self._fit = dict(atom=atom, spins=self.ensemble.spins, limits=limits,
                         core_holes=core_holes, backend=backend,
                         min_overlap=min_overlap, dense_limit=dense_limit)

    def _overlap(self, mo):
        overlaps = {}
        for s in self.shells:
            _, sv = ailft.shell_orbitals(self.mf.mol, mo[:, self.columns[s.label]],
                                        self.atom, s.ell)
            if sv[-1] < self.min_overlap:
                raise LostState(f'{s.label} metal overlap {sv[-1]:.6g} is below '
                                f'{self.min_overlap:g}')
            overlaps[s.label] = sv
        return overlaps

    def _at(self, rotation):
        mo = self.mo @ rotation
        overlaps = self._overlap(mo)
        avg, ecore, raw, scale = self._ints.evaluate(rotation[self._ix], self.ensemble)
        gradient, diag = np.zeros_like(rotation), np.zeros_like(rotation)
        gradient[self._ix] = raw
        diag[self._ix] = scale
        active = slice(self._ints.nc, self._ints.nc+9)
        shell_gradient = raw[active, active].copy()
        gradient[~self._mask] = 0.
        norm = np.linalg.norm(gradient[self._pairs])
        return Point(ecore+avg.energy, ecore, float(norm), overlaps, avg,
                     gradient, shell_gradient, rotation, mo), diag[self._pairs]

    def _rotation(self, rotation):
        if rotation is None:
            rotation = self._unit.copy()
        else:
            rotation = real_array(np, host(rotation), 'rotation').copy()
            if (rotation.shape != self._unit.shape
                    or not np.allclose(rotation.T @ rotation, self._unit, atol=1.e-10, rtol=0)):
                raise ValueError('rotation must be an orthogonal MO matrix')
            if not np.allclose(rotation[:, self.frozen], self._unit[:, self.frozen],
                               atol=1.e-12, rtol=0):
                raise ValueError('rotation must leave frozen columns fixed')
        return rotation

    def evaluate(self, rotation=None):
        """Energy and projected analytic gradient at an orthogonal MO rotation.

        The input matrix acts from the right in original column order and
        leaves frozen columns fixed. In-shell gauge changes are allowed here.
        """
        return self._at(self._rotation(rotation))[0]

    def curvature(self, generator, rotation=None):
        """Analytic derivatives of E(rotation @ exp(t * generator)) at t=0.

        The real skew generator acts in original MO column order. Its scale
        is preserved. Frozen columns must be untouched. Even if direct
        inter-shell optimization was suppressed, such a direction can be
        tested explicitly. Only the CI subspace responds to this imposed
        rotation. Other orbital directions are not reoptimized.
        """
        u = self._rotation(rotation)
        k = real_array(np, host(generator), 'generator')
        self._overlap(self.mo @ u)
        return self._curvature(k, u, {})

    def _curvature(self, k, u, frame):
        if k.shape != self._unit.shape or not np.allclose(k, -k.T, atol=1.e-12, rtol=0.):
            raise ValueError('generator must be a skew-symmetric MO matrix')
        if not np.allclose(k[:, self.frozen], 0., atol=1.e-12, rtol=0.):
            raise ValueError('generator must leave frozen columns fixed')
        core, one, two = self._ints.derivatives(u[self._ix], k[self._ix])
        fixed, spin, gap = self.ensemble.derivatives(one, two, frame)
        response = sum(w*spin[s] for s, w in self.ensemble.weights.items())
        energy, slope, second = map(float, fixed+core)
        return Curvature(energy, slope, second+response, second, response, spin, gap)

    def projected_hessian(self, generators, rotation=None):
        """Analytic local exponential-coordinate Hessian in a small subspace.

        Use orthonormal generators in the lower-triangle metric. Polarization
        requires k(k+1)/2 curvature evaluations for k directions.
        """
        ks = real_array(np, host(generators), 'generators')
        if ks.ndim != 3 or ks.shape[1:] != self._unit.shape or not len(ks):
            raise ValueError('give a nonempty stack of MO generators')
        gram = .5*np.einsum('aij,bij->ab', ks, ks)
        if not np.allclose(gram, np.eye(len(ks)), atol=1.e-10, rtol=0.):
            raise ValueError('generators must be orthonormal')
        u = self._rotation(rotation)
        self._overlap(self.mo @ u)
        frame = {}  # one CI eigensolve per spin for this projection only
        result = np.diag([self._curvature(k, u, frame).second for k in ks])
        for i, j in zip(*np.tril_indices(len(ks), -1)):
            mixed = self._curvature(ks[i]+ks[j], u, frame).second
            result[i, j] = result[j, i] = .5*(mixed-result[i, i]-result[j, j])
        return result


    def optimize(self, *, max_cycle=200, conv_tol_grad=1.e-6, max_step=.15, fit=True):
        """Minimize by local quasi-Newton updates, then optionally refit all roots.

        History rows give the energy and independent gradient 2-norm at the
        starting and each accepted frame. max_step bounds the 2-norm of the
        independent angles (radians). Failure to converge raises RuntimeError.
        """
        if (not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool)
                or max_cycle < 0):
            raise ValueError('max_cycle must be a nonnegative integer')
        tol = _number(conv_tol_grad, 'conv_tol_grad')
        radius = _number(max_step, 'max_step')
        history, memory = [], []
        point, scale = self._at(self._unit.copy())
        for cycle in range(max_cycle+1):
            history.append((point.energy, point.grad_norm))
            if point.grad_norm <= tol:
                result = None
                if fit:
                    result = three.three_shell(self.mf, point.mo_coeff, self.columns,
                                               self.nelec, **self._fit)
                return Result(point, tuple(history), result)
            if cycle == max_cycle:
                break
            g = point.gradient[self._pairs]
            step = _direction(g, scale, memory)
            if g @ step >= 0.:
                memory.clear()
                step = -g/scale
            step *= min(1., radius/np.linalg.norm(step))
            trial, new_scale, step = self._search(point, step)
            y = trial.gradient[self._pairs]-g
            dot = float(step @ y)
            if dot > 1.e-10*np.linalg.norm(step)*np.linalg.norm(y):
                memory.append((step, y, 1./dot))
                memory = memory[-50:]
            point, scale = trial, new_scale
        raise RuntimeError(f'after {max_cycle} orbital steps projected gradient norm '
                           f'{point.grad_norm:.6g} exceeds {tol:g} Eh/rad')

    def _search(self, point, direction):
        k = np.zeros_like(self._unit)
        k[self._pairs] = direction
        k -= k.T
        slope = point.gradient[self._pairs] @ direction
        slack = 16*np.finfo(float).eps*max(1., abs(point.energy))
        lost = None
        for backtrack in range(20):
            a = .5**backtrack
            try:
                trial, scale = self._at(point.rotation @ expm(a*k))
            except LostState as cause:
                lost = cause
                continue
            delta = trial.energy-point.energy
            if (delta <= 1.e-4*a*slope or
                    (delta <= slack and -a*slope <= slack and trial.grad_norm < point.grad_norm)):
                return trial, scale, a*direction
        raise RuntimeError('orbital line search failed to retain the subspace and '
                           'decrease the energy') from lost


def _direction(g, scale, memory):
    """Limited-memory inverse BFGS in the current local MO coordinates."""
    q = g.copy()
    alphas = []
    for s, y, rho in reversed(memory):
        alpha = rho*(s @ q)
        q -= alpha*y
        alphas.append(alpha)
    q /= scale
    for (s, y, rho), alpha in zip(memory, reversed(alphas)):
        q += s*(alpha-rho*(y @ q))
    return -q
