"""Native iterative CCSDTQ for real molecular RHF, UHF and high-spin ROHF.

    from electrolites.ccsdtq import CCSDTQ
    calc = CCSDTQ(mf, frozen=1)
    print(calc.estimate())
    calc.run()
    if calc.converged:
        print(calc.e_tot, calc.residual_norm)

See docs/M5_CCSDTQ.md for amplitude conventions, resources and checks.
"""

from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, df, lib
from pyscf.lib import logger

from ._ccsdtq_solve import solve
from ._population import array_module, host
from .cc_triples import _check_reference, _three_index

__all__ = ['CCSDTQ']


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))


def _reference_kind(mf):
    if not mf.istype('ROHF'):
        gpu, restricted = _check_reference(mf)
        return gpu, 'RHF' if restricted else 'UHF'
    if (
        getattr(mf, 'xc', None) is not None
        or hasattr(mf.mol, 'lattice_vectors')
        or getattr(mf, 'with_solvent', None) is not None
    ):
        raise ValueError('a molecular Hartree-Fock reference in vacuum is required')
    if not mf.converged:
        raise ValueError('converge the ROHF reference first')
    occ = host(mf.mo_occ)
    if (
        mf.mol.spin <= 0
        or np.iscomplexobj(host(mf.mo_coeff))
        or occ.ndim != 1
        or not np.isin(occ, [0, 1, 2]).all()
        or (occ == 1).sum() != mf.mol.spin
        or occ.sum() != mf.mol.nelectron
    ):
        raise ValueError('real high-spin ROHF orbitals are required')
    return array_module(mf.mo_coeff) is not np, 'ROHF'


def _active(occ, frozen, restricted):
    """Validate both PySCF-style masks before building any integral arrays."""
    if frozen is None:
        frozen = 0
    if _integer(frozen):
        if frozen < 0 or any(frozen > np.count_nonzero(o) for o in occ):
            raise ValueError('frozen core count exceeds occupied orbitals or is negative')
        lists = [np.flatnonzero(o)[:frozen] for o in occ]
    elif isinstance(frozen, (tuple, list)) or isinstance(frozen, np.ndarray) and frozen.ndim:
        pair = (
            not restricted
            and len(frozen) == 2
            and all(isinstance(x, (tuple, list, np.ndarray)) for x in frozen)
        )
        lists = frozen if pair else [frozen] * len(occ)
    else:
        raise ValueError('frozen must be a core count or orbital index lists')
    out = []
    for o, excluded in zip(occ, lists):
        if any(not _integer(i) or not 0 <= i < len(o) for i in excluded):
            raise ValueError('invalid frozen orbital index')
        if len(set(excluded)) != len(excluded):
            raise ValueError('duplicate frozen orbital index')
        keep = np.ones(len(o), dtype=bool)
        keep[list(excluded)] = False
        if not keep.any():
            raise ValueError('retain at least one active orbital in each spin')
        out.append(np.r_[np.flatnonzero(keep & (o > 0)), np.flatnonzero(keep & (o == 0))])
    return tuple(out)


def _integrals(mf, coeff, auxbasis, max_memory, coupling):
    """Real chemists' integrals in the active orbitals of each spin."""
    blocks = ((0, 0),) if len(coeff) == 1 else ((0, 0), (0, 1), (1, 1))
    if auxbasis is None:
        eri = getattr(mf, '_eri', None)
        ao = mf.mol if eri is None else host(eri)

        def transform(i, j):
            p, q = coeff[i], coeff[j]
            return ao2mo.general(ao, (p, p, q, q), compact=False, max_memory=max_memory)
    else:
        factors = _three_index(mf, coeff, auxbasis, np, None, max_memory)

        def transform(i, j):
            a, b = factors[i], factors[j]
            return a.reshape(-1, a.shape[2]) @ b.reshape(-1, b.shape[2]).T

    out = []
    for i, j in blocks:
        n, m = coeff[i].shape[1], coeff[j].shape[1]
        v = np.ascontiguousarray(transform(i, j), dtype=np.float64).reshape(n, n, m, m)
        if not np.isfinite(v).all():
            raise ValueError('nonfinite transformed integrals')
        if coupling != 1:
            v *= coupling
        out.append(v)
    return out * 3 if len(out) == 1 else out


class CCSDTQ:
    """Single-reference coupled cluster with connected singles through quadruples.

    mf          Converged molecular RHF, UHF or high-spin ROHF.
    frozen      Count of lowest core pairs, a list of excluded MO indices,
                or two such lists for UHF. Virtual indices are allowed.
                ROHF uses a common integer number of frozen core orbitals.
    auxbasis    None uses conventional ERIs. 'auto' uses PySCF's MP2 fit.
                A named fitting basis or a PySCF basis dictionary also works.
                The HF Fock operator and reference energy stay fixed.
    device      'auto' follows mf. 'cpu' and 'cuda' select the CC iteration.
    coupling    Scale the fluctuation potential at fixed Fock matrix.
                The physical Hamiltonian uses 1.

    The packed real amplitudes are the determinant coefficients of T|0>.
    Inspect them by spin and rank with block() and strings(). Convergence
    requires both the energy change and the Euclidean norm of all residuals.
    A positive newton_after switches from DIIS after that many updates.
    Set it to zero for Newton throughout, or to None to disable the switch.
    """

    _order = 4
    conv_tol = 1e-11
    conv_tol_residual = 1e-9
    max_cycle = 80
    diis_space = 8
    damping = 1.0
    level_shift = 0.0
    newton_after = 25
    newton_space = 12

    def __init__(self, mf, frozen=None, auxbasis=None, *, device='auto', coupling=1.0):
        gpu, self.reference = _reference_kind(mf)
        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError("device must be 'auto', 'cpu' or 'cuda'")
        self.mf, self.restricted = mf, self.reference == 'RHF'
        self.device = ('cuda' if gpu else 'cpu') if device == 'auto' else device
        self.frozen, self.auxbasis = frozen, auxbasis
        self.coupling = coupling
        self.max_memory, self.verbose = mf.max_memory, mf.verbose
        self.stdout = mf.stdout
        self._op = None
        self.active_indices = None
        self._clear()

    @property
    def _label(self):
        return 'CCSDTQ'

    def _clear(self):
        self.converged = False
        self.e_corr = self.amplitudes = self.residual_norm = None
        self.history = ()

    @property
    def cycles(self):
        return len(self.history)

    @property
    def e_tot(self):
        return None if self.e_corr is None else self.e_hf + self.e_corr

    def _settings(self):
        if self.device not in ('cpu', 'cuda'):
            raise ValueError("device must be 'cpu' or 'cuda'")
        for name in (
            'conv_tol',
            'conv_tol_residual',
            'max_memory',
            'damping',
            'level_shift',
            'coupling',
        ):
            x = getattr(self, name)
            if (
                not isinstance(x, Real)
                or isinstance(x, bool)
                or not np.isfinite(x)
                or x < 0
                or (x == 0 and name not in ('level_shift', 'coupling'))
            ):
                raise ValueError(f'invalid {name}')
        if self.damping > 1:
            raise ValueError('damping must lie in (0,1]')
        for name, limit in (
            ('max_cycle', 1),
            ('diis_space', 0),
            ('newton_after', 0),
            ('newton_space', 1),
        ):
            x = getattr(self, name)
            if name == 'newton_after' and x is None:
                continue
            if not _integer(x) or x < limit:
                raise ValueError(f'invalid {name}')

    def _space(self):
        # Enabling features must also work without the optional JIT package.
        try:
            import numba  # noqa: F401
        except ImportError as exc:
            raise ImportError(f'{self._label} needs numba. Install electrolites[selected-ci].') from exc
        from ._ccsdtq_space import Layout
        self._settings()
        mf = self.mf
        occ = host(mf.mo_occ)
        if self.restricted:
            occ = (occ,)
        frozen = self.frozen
        if self.reference == 'ROHF':
            if frozen is not None:
                if not _integer(frozen) or not 0 <= frozen <= (occ == 2).sum():
                    raise ValueError('use a count of doubly occupied frozen orbitals for ROHF')
                frozen = np.flatnonzero(occ == 2)[:frozen]
            occ = (occ > 0, occ == 2)
        idx = _active(occ, frozen, self.restricted)
        no = [np.count_nonzero(o[i]) for o, i in zip(occ, idx)]
        nmo = list(map(len, idx))
        copies = 2 if self.restricted else 1
        return Layout(no * copies, nmo * copies, self._order), idx

    def estimate(self):
        """Predict dimensions and additional array storage before transformation."""
        layout, _ = self._space()
        aux = self.auxbasis
        if aux == 'auto':
            aux = df.make_auxbasis(self.mf.mol, mp2fit=True)
        naux = None if aux is None else df.make_auxmol(self.mf.mol, aux).nao
        space = min(self.newton_space, layout.rows - 1) if self.newton_after is not None else 0
        diis = min(self.diis_space, self.max_cycle, layout.rows)
        return layout.estimate(
            self.mf.mol.nao, naux, diis, space, self.device == 'cuda', self.restricted
        )

    def _backend(self, resident=False):
        plan = self.estimate()
        free = max(0.0, self.max_memory - lib.current_memory()[0])
        need = max(0.0, plan.host_mb - (plan.links_mb if resident else 0))
        if need > free:
            raise MemoryError(
                f'{self._label} requires about {need:.1f} MB of additional host '
                f'arrays, {free:.1f} MB available under max_memory'
            )
        if self.device == 'cpu':
            return np
        import cupy as cp

        pool = cp.get_default_memory_pool()
        free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit() - pool.used_bytes())
        need = plan.device_mb - (plan.links_mb if resident else 0)
        if need > 0.9e-6 * free:
            raise MemoryError(
                f'{self._label} requires about {need:.1f} MB of CUDA arrays, '
                f'{free*1e-6:.1f} MB available'
            )
        return cp

    def _configuration(self):
        return self.device, repr(self.frozen), repr(self.auxbasis), self.coupling

    def _budget(self):
        return (
            self.diis_space,
            self.newton_after is not None,
            self.newton_space,
            self.max_cycle,
            self.max_memory,
        )

    def _reference(self):
        mf = self.mf
        return (host(mf.mo_coeff), host(mf.mo_occ), host(mf.mo_energy), mf.mol.atom_coords())

    def _projection(self, layout, fock, eri, xp):
        from ._ccsdtq_ops import Projection
        return Projection(layout, fock, eri, xp)

    def build(self):
        """Build the active integrals on the host and prepare the selected backend."""
        self._clear()
        self._op = None
        mf = self.mf
        if _reference_kind(mf)[1] != self.reference:
            raise ValueError('keep the HF reference type fixed')
        layout, idx = self._space()
        xp = self._backend()
        c = host(mf.mo_coeff)
        rohf = self.reference == 'ROHF'
        if rohf:
            # The high-spin determinant is stationary for common spatial
            # rotations. Individual spin F_ov blocks generally survive.
            from .rohf_cis import _spin_focks

            fmo, _, _ = _spin_focks(
                mf, array_module(mf.mo_coeff), mf.mo_coeff, host(mf.mo_occ), 1e-6
            )
            f = host(fmo)
            c = [c, c]
        else:
            f = host(mf.get_fock(dm=mf.make_rdm1()))
        s = host(mf.get_ovlp())
        if self.restricted:
            c, f = [c], [f]
        coeff, fock = [], []
        for x, h, i, o in zip(c, f, idx, layout.nocc):
            mo = np.ascontiguousarray(x[:, i])
            if not np.allclose(mo.T @ s @ mo, np.eye(len(i)), atol=1e-8, rtol=0):
                raise ValueError('the active orbitals must be orthonormal')
            block = h[np.ix_(i, i)] if rohf else mo.T @ h @ mo
            if (
                np.iscomplexobj(block)
                or not np.isfinite(block).all()
                or (not rohf and not np.allclose(block[:o, o:], 0.0, rtol=0, atol=1e-6))
                or not np.allclose(block, block.T, rtol=0, atol=1e-9)
            ):
                raise ValueError('use real orbitals of a tightly converged HF calculation')
            if 0 < o < len(i):
                gap = np.linalg.eigvalsh(block[o:, o:])[0] - np.linalg.eigvalsh(block[:o, :o])[-1]
                if gap < 1e-6:
                    raise ValueError(f'{self._label} requires a positive occupied-virtual gap')
            coeff.append(mo)
            fock.append(0.5 * (block + block.T))
        eri = _integrals(mf, coeff, self.auxbasis, self.max_memory, self.coupling)
        if self.restricted:
            fock *= 2
            idx *= 2
        self.active_indices = idx
        self.e_hf = float(mf.e_tot)
        if not np.isfinite(self.e_hf):
            raise ValueError('nonfinite HF energy')
        self._op = self._projection(layout, fock, eri, xp)
        self._built = self._configuration()
        self._resources = self._budget()
        self._orbitals = tuple(np.array(x, copy=True) for x in self._reference())
        return self

    def _prepare(self):
        self._settings()
        if (
            self._op is None
            or self._built != self._configuration()
            or self.e_hf != self.mf.e_tot
            or not self.mf.converged
            or any(not np.array_equal(x, y) for x, y in zip(self._orbitals, self._reference()))
        ):
            self.build()
        elif self._resources != self._budget():
            self._backend(resident=True)
            self._resources = self._budget()
        return self._op

    def _vector(self, op, amplitudes):
        vec = op.xp.zeros(op.layout.rows)
        if amplitudes is not None:
            a = op.xp.asarray(amplitudes)
            if (
                a.dtype.kind not in 'fiu'
                or a.shape != vec[1:].shape
                or not bool(op.xp.isfinite(a).all())
            ):
                raise ValueError(f'expected {len(vec)-1} finite real packed amplitudes')
            vec[1:] = a
        return vec

    def kernel(self, initial=None):
        """Return the correlation energy and packed amplitudes of the final iterate."""
        self._clear()
        op = self._prepare()
        t = self._vector(op, initial)
        with op.workers():
            self.converged, self.history, t = solve(self, op, t)
        self.amplitudes = host(t[1:])
        self.e_corr = self.history[-1].e_corr
        self.residual_norm = self.history[-1].residual_norm
        if not self.converged:
            logger.warn(self, '%s did not converge, |R| = %.4e', self._label, self.residual_norm)
        return self.e_corr, self.amplitudes

    def run(self, initial=None):
        """Run kernel(initial) and return this object."""
        self.kernel(initial)
        return self

    def residual(self, amplitudes=None):
        """Return the correlation energy and the unpreconditioned residual."""
        op = self._prepare()
        t = self._vector(op, self.amplitudes if amplitudes is None else amplitudes)
        with op.workers():
            _, f = op.evaluate(t)
        return float(f[0]), host(f[1:])

    def jacobian_action(self, vector, amplitudes=None):
        """Apply the analytic derivative of (E_corr, residual) to a packed direction."""
        if vector is None:
            raise ValueError('supply a packed direction')
        op = self._prepare()
        t = self._vector(op, self.amplitudes if amplitudes is None else amplitudes)
        x = self._vector(op, vector)
        with op.workers():
            c, f = op.evaluate(t)
            df = op.derivative(c, f, x)
        return float(df[0]), host(df[1:])

    def block(self, alpha, beta):
        """View one (alpha excitation rank, beta excitation rank) amplitude block."""
        if not _integer(alpha) or not _integer(beta):
            raise ValueError('the excitation ranks must be integers')
        if self.amplitudes is None:
            raise RuntimeError(f'run {self._label} first')
        for b in self._op.layout.blocks[1:]:
            if b.rank <= self._order and (alpha, beta) == (b.alpha, b.beta):
                return self.amplitudes[b.start - 1 : b.stop - 1].reshape(-1, b.width)
        raise ValueError('no such excitation block')

    def strings(self, spin, rank):
        """Return occupied-orbital masks indexing a spin dimension of block()."""
        if not _integer(spin) or spin not in (0, 1) or not _integer(rank) or not 0 <= rank <= self._order:
            raise ValueError(f'select alpha (0) or beta (1) and a rank from 0 to {self._order}')
        op = self._prepare()
        i, j = op.layout.ptr[spin][rank : rank + 2]
        return op.strings[spin][i:j].copy()
