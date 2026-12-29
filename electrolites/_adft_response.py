"""Adiabatic X-alpha excitation matrices and numerical nuclear Hessian."""
import numpy as np
from pyscf import gto, lib

from ._adft import CX


def excitations(mf, tda, frozen):
    """Keep PySCF's iterative solvers and transition-property conventions."""
    from pyscf import tdscf
    if not mf.converged:
        raise ValueError('ADFT: converge the SCF before computing excitations')
    mod = tdscf.rhf if mf._fac == 2 else tdscf.uhf
    td = (mod.TDA if tda else mod.TDHF)(mf)
    td.frozen = frozen
    td._adft_tda = tda
    return lib.set_class(td, (_TD, type(td)))


def _matrix(block):
    if not isinstance(block, tuple):
        n = int(np.prod(block.shape[:2]))
        return block.reshape(n, n)
    aa, ab, bb = block
    n, m = (int(np.prod(x.shape[:2])) for x in (aa, bb))
    cross = ab.reshape(n, m)
    return np.block([[aa.reshape(n, n), cross], [cross.T, bb.reshape(m, m)]])


def _channels(td):
    """Expose one alpha channel for RHF amplitudes or two channels for UHF."""
    mf = td._scf
    c, e, occ = map(np.asarray, (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    if np.iscomplexobj(c) or not np.all((occ == 0) | (occ == mf._fac)):
        raise NotImplementedError('ADFT: real, integer-occupation SCF orbitals required')
    mask = np.asarray(td.get_frozen_mask())
    if mf._fac == 2:
        c, e, occ, mask = c[None], e[None], occ[None], mask[None]
    return c, e, occ > 0, mask


def _matrices(td):
    """Conservative allocation check for small dense excitation problems."""
    if not td._scf.converged:
        raise ValueError('ADFT: SCF convergence required for the response')
    if td.wfnsym is not None:
        raise NotImplementedError('ADFT: dense response with symmetry selection')
    _, _, occ, mask = _channels(td)
    n = sum(int((o & f).sum()) * int((~o & f).sum()) for o, f in zip(occ, mask))
    if not n:
        raise ValueError('ADFT: empty occupied-virtual space')
    if 12*8*n**2 > 1e6*td.max_memory:
        raise MemoryError(f'ADFT: dense response workspace exceeds max_memory ({n} pairs)')
    return tuple(map(_matrix, td.get_ab()))


def _spectrum(td, a, b):
    """Squared-frequency equation for a real local kernel with A-B diagonal."""
    gap = np.diag(a-b)
    if np.min(gap) <= 0:
        raise ValueError('ADFT: nonpositive occupied-virtual gap')
    if td._adft_tda:
        e, u = np.linalg.eigh(a)
    else:
        root = np.sqrt(gap)
        e, u = np.linalg.eigh(root[:, None]*(a+b)*root)
    if e[0] <= 0:
        raise ValueError('ADFT: unstable excitation problem')
    if td._adft_tda:
        return e, u/np.sqrt(td._scf._fac), np.zeros_like(u)
    e = np.sqrt(e)
    ratio = root[:, None] / np.sqrt(e)
    u = u / (2*np.sqrt(td._scf._fac))
    return e, u*(ratio+1/ratio), u*(ratio-1/ratio)


class _TD:
    solver_used = retry_residual = initial_converged = None

    def kernel(self, x0=None, nstates=None, *, retry=True):
        """Use one extra trial root if the default iterative search stalls.

        A caller-supplied guess or symmetry target disables the retry. Keep
        the original results on failure, including their convergence flags.
        """
        _, _, occ, mask = _channels(self)
        if len(mask) == 2 and mask[0].sum() != mask[1].sum():
            # PySCF's iterative unpacker uses the alpha MO count for beta.
            raise NotImplementedError('ADFT: use dense_kernel for unequal spin window sizes')
        self.solver_used, self.retry_residual = 'iterative', None
        result = super().kernel(x0=x0, nstates=nstates)
        self.initial_converged = np.array(self.converged, copy=True)
        n = self.nstates
        if (not retry or x0 is not None or self.wfnsym is not None
                or self.max_cycle <= 1 or (len(self.e) == n and np.all(self.converged))):
            return result
        size = sum((o & m).sum() * (~o & m).sum() for o, m in zip(occ, mask))
        if n >= size:
            return result

        lib.logger.info(self, 'ADFT: retrying with %d trial roots', n+1)
        trial = self.copy()
        trial.chkfile = None
        try:
            super(_TD, trial).kernel(nstates=n+1)
        except np.linalg.LinAlgError:
            lib.logger.warn(self, 'ADFT: enlarged iterative search failed')
            return result
        if (len(trial.e) != n+1 or len(trial.xy) != n+1
                or len(trial.converged) != n+1 or not np.all(trial.converged)
                or not np.all(np.diff(trial.e) >= 0) or not np.all(trial.e > 0)):
            return result
        self.retry_residual = trial._residual()
        if not self.retry_residual <= self.conv_tol:
            return result

        self.solver_used = 'iterative_extra_root'
        self.e, self.xy = trial.e[:n].copy(), trial.xy[:n]
        self.converged = np.array(trial.converged[:n], copy=True)
        if self.chkfile:
            lib.chkfile.save(self.chkfile, 'tddft/e', self.e)
            lib.chkfile.save(self.chkfile, 'tddft/xy', self.xy)
        self._finalize()
        return self.e, self.xy

    def _residual(self):
        """Independent AO residual and metric check of normalized X, Y."""
        def flatten(v):
            if self._scf._fac == 2:
                return v.ravel()
            return np.concatenate([s.ravel() for s in v])

        x = np.array([flatten(u) for u, _ in self.xy])
        y = (np.zeros_like(x) if self._adft_tda else
             np.array([flatten(v) for _, v in self.xy]))
        metric = self._scf._fac * (x @ x.T - y @ y.T)
        if not np.allclose(metric, np.eye(len(x)), atol=max(1e-10, self.conv_tol), rtol=0):
            return np.inf
        vectors = x if self._adft_tda else np.hstack((x, y))
        vind = self.gen_vind(self._scf)[0]
        residuals = []
        for first, last in lib.prange(0, len(x), 4):
            block = vectors[first:last]
            delta = vind(block) - self.e[first:last, None] * block
            residuals.extend(np.linalg.norm(delta, axis=1))
        return float(np.sqrt(self._scf._fac) * np.max(residuals))

    def dense_kernel(self, nstates=None):
        """Solve the complete small TDA or TDDFT problem and keep the lowest roots.

        Uses PySCF's X, Y conventions. This explicit alternative to kernel()
        refuses a nonpositive spectrum and never filters out unstable roots.
        """
        n = self.nstates if nstates is None else nstates
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError('ADFT: nstates must be a positive integer')
        _, _, occ, mask = _channels(self)
        shapes = [((o & f).sum(), (~o & f).sum()) for o, f in zip(occ, mask)]
        cuts = np.cumsum([i*a for i, a in shapes])[:-1]
        e, x, y = _spectrum(self, *_matrices(self))
        if n > len(e):
            raise ValueError(f'ADFT: requested {n} states for {len(e)} pairs')

        def unpack(v):
            parts = tuple(t.reshape(shape) for t, shape in zip(np.split(v, cuts), shapes))
            return parts[0] if self._scf._fac == 2 else parts

        self.solver_used = 'dense'
        self.initial_converged = self.retry_residual = None
        self.nstates, self.e = n, e[:n].copy()
        self.xy = [(unpack(x[:, i].copy()), unpack(y[:, i].copy())) for i in range(n)]
        self.converged = np.ones(n, dtype=bool)
        return self.e, self.xy

    def get_ab(self, mf=None, frozen=None):
        """Explicit A, B for small-system checks and transition analyses.

        Unlike the iterative solver's AO response, this path transforms the
        auxiliary integrals to ia directly. A = gap + B for this local kernel.
        """
        if mf is not None and mf is not self._scf:
            raise ValueError('ADFT: use the reference associated with this TD object')
        mf = self._scf
        td = self if frozen is None else self.copy().set(frozen=frozen)
        restricted = mf._fac == 2
        c, e, occ, mask = _channels(td)
        fit = mf.fit
        o = fit.o.reshape(-1, mf.mol.nao, mf.mol.nao)
        j, x, gap = [], [], []
        for i, f in enumerate(mf.exchange_fit()):
            io, iv = occ[i] & mask[i], ~occ[i] & mask[i]
            co, cv = c[i][:, io], c[i][:, iv]
            gap.append(e[i][iv][None, :] - e[i][io][:, None])
            raw = fit.jfit.raw(co, cv)
            j.append(fit.jfit.fit(raw)[0].reshape(-1, fit.jmol.nao))
            q = (co.T @ o @ cv).reshape(fit.amol.nao, -1).T
            x.append(CX*(q @ f.response(q).T))
        pairs = [(0, 0)] if restricted else [(0, 0), (0, 1), (1, 1)]
        aa, bb = [], []
        for i, k in pairs:
            b = mf._fac * (j[i] @ j[k].T)
            if restricted and not self.singlet:
                b.fill(0.)
            if i == k:
                b += x[i]
            a = b.copy()
            if i == k:
                a += np.diag(gap[i].ravel())
            shape = (*gap[i].shape, *gap[k].shape)
            aa.append(a.reshape(shape))
            bb.append(b.reshape(shape))
        return (aa[0], bb[0]) if restricted else (tuple(aa), tuple(bb))

    def nuc_grad_method(self):
        from ._adft_tdgrad import ExcitedGradient
        return ExcitedGradient(self)

    Gradients = nuc_grad_method

    def to_gpu(self):
        raise NotImplementedError('ADFT: TD conversion to GPU4PySCF')


class NumericalHessian(lib.StreamObject):
    """Central differences of reconverged analytic gradients, in Eh/Bohr².

    Preserve the parent SCF object and use its density as the initial guess
    at every point. A discontinuous occupied subspace invalidates this test.
    """
    _keys = {'base', 'step', 'order', 'de', 'max_asymmetry', 'min_overlap'}

    def __init__(self, mf, step=.002, order=4):
        self.base = mf
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.step, self.order = step, order
        self.de = self.max_asymmetry = self.min_overlap = None

    def kernel(self):
        mf = self.base
        if not mf.converged:
            raise ValueError('ADFT: converge the SCF before computing a Hessian')
        if self.order not in (2, 4) or not 0 < self.step < np.inf:
            raise ValueError('ADFT: positive finite step and order 2 or 4 required')
        mol = mf.mol
        xyz, dm = mol.atom_coords(), mf.make_rdm1()
        n = mol.natm
        second = np.empty((n, 3, n, 3))
        self.min_overlap = 1.

        def occupied(ref):
            c, occ = np.asarray(ref.mo_coeff), np.asarray(ref.mo_occ)
            if ref._fac == 2:
                return [c[:, occ > 0]]
            return [v[:, o > 0] for v, o in zip(c, occ) if np.any(o > 0)]
        initial = occupied(mf)

        def gradient(i, a, step):
            pos = xyz.copy()
            pos[i, a] += step
            moved = mol.set_geom_(pos, unit='Bohr', inplace=False)
            trial = mf.copy().reset(moved)
            trial.chkfile = None
            trial.conv_tol = min(mf.conv_tol, 1e-12)
            trial.conv_tol_grad = min(mf.conv_tol_grad or np.inf, 5e-10)
            trial.kernel(dm0=dm)
            if not trial.converged:
                raise RuntimeError(f'ADFT: displaced SCF failed at {i}, {a}, {step}')
            s = gto.intor_cross('int1e_ovlp', mol, moved)
            for p, q in zip(initial, occupied(trial)):
                singular = np.linalg.svd(p.T @ s @ q, compute_uv=False)
                self.min_overlap = min(self.min_overlap, float(singular.min()))
            if self.min_overlap < .5:
                raise RuntimeError('ADFT: displaced occupied subspace changed discontinuously')
            return trial.Gradients().kernel()

        h = self.step
        for i, a in np.ndindex(n, 3):
            d = (gradient(i, a, h) - gradient(i, a, -h))/(2*h)
            if self.order == 4:
                d = (4*d-(gradient(i, a, 2*h) - gradient(i, a, -2*h))/(4*h))/3
            second[i, a] = d
        ht = second.transpose(2, 3, 0, 1)
        self.max_asymmetry = float(abs(second-ht).max())
        self.de = (.5*(second+ht)).transpose(0, 2, 1, 3)
        return self.de
