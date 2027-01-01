"""Host R/U-ADC(2) EE and EA equations, last-axis ovvv and CVS-EE projections."""
from numbers import Integral
from types import FunctionType, SimpleNamespace
import warnings

import numpy as np
from pyscf import lib


def _bound(fn, eris):
    """Handle the ambiguous packed-ovvv case of PySCF 2.13 locally.

    When nocc == nvir*(nvir+1)/2, unpack_eri_1 takes its first-axis
    branch even though these blocks pack the last axis. Bind a last-axis
    unpacker locally to the EE/EA action or amplitude equation.
    """
    packed = [getattr(eris, key, None) for key in ('ovvv', 'OVVV', 'ovVV', 'OVvv')]
    ambiguous = any(x is not None and len(x.shape) == 3 and x.shape[0] == x.shape[2]
                    for x in packed)
    ladder = fn.__globals__.get('contract_ladder_antisym')
    if not ambiguous and ladder is None:
        return fn

    def unpack(x, n):
        if x.shape[-1] != n*(n+1)//2:
            raise ValueError('unexpected ADC virtual pair layout')
        return lib.unpack_tril(np.asarray(x).reshape(-1, x.shape[2])).reshape(*x.shape[:2], n, n)

    def antisymmetric_ladder(myadc, t_amp, vvvv_d, pack=True):
        # Out-of-core PySCF reshapes to (-1, n_pair). One virtual
        # orbital has no like-spin pairs, so the entire term is zero.
        if t_amp.shape[2:] == (1, 1):
            return (np.empty((*t_amp.shape[:2], 0), dtype=t_amp.dtype)
                    if pack else np.zeros_like(t_amp))
        return ladder(myadc, t_amp, vvvv_d, pack=pack)

    namespace = fn.__globals__.copy()
    if ladder is not None:
        namespace['contract_ladder_antisym'] = antisymmetric_ladder
    for name in ('radc_ao2mo', 'uadc_ao2mo'):
        if ambiguous and name in namespace:
            namespace[name] = SimpleNamespace(**{**vars(namespace[name]), 'unpack_eri_1': unpack})
    return FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)


def matvec(es, imds, eris):
    return _bound(es.matvec.__func__, eris)(es, imds, eris)


def amplitudes(adc, eris):
    from pyscf.adc.uadc_amplitudes import compute_amplitudes
    return _bound(compute_amplitudes, eris)(adc, eris)


def projector(occ, vir, core, include_double_core):
    """Full EE row indices, retaining all particles for each allowed hole set."""
    i, j = occ
    u, v = vir
    offsets = np.cumsum((0, i*u, j*v, i*(i-1)//2 * (u*(u-1)//2), i*j*u*v))
    a, b = core
    va, vb = vir
    select = np.logical_or if include_double_core else np.logical_xor

    def same(mask):
        i, j = np.tril_indices(len(mask), -1)
        return select(mask[i], mask[j])

    def expand(start, keep, size):
        holes = np.flatnonzero(keep)
        return (start + holes[:, None] * size + np.arange(size)).ravel()

    return (expand(offsets[0], a, va), expand(offsets[1], b, vb),
            expand(offsets[2], same(a), va*(va-1)//2),
            expand(offsets[3], select(a[:, None], b[None, :]), va*vb),
            expand(offsets[4], same(b), vb*(vb-1)//2))


def single_weights(self):
    """Squared 1h1p coefficients per selected hole and root in each spin channel."""
    if self.U is None:
        raise RuntimeError('run the CVSEE kernel first')
    return tuple((self.U[rows].reshape(-1, n, len(self.E))**2).sum(axis=1)
                 for rows, n in zip(self._indices[:2], self._nvir))


class _Window:
    """Guarded neutral UHF CVS solver shared by the host and device backends."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._window_masks = tuple(m.copy() for m in self.get_frozen_mask())

    def kernel(self, nroots=1, guess=None, eris=None):
        from .adc_ee import _window

        if (self.ncvs is not None or any(not np.array_equal(a, b) for a, b in
                zip(self.get_frozen_mask(), self._window_masks, strict=True))):
            raise ValueError('construct a fresh solver to change a CVS or frozen selection')
        if (self.method != 'adc(2)' or self.method_type != 'ee' or guess is not None
                or not self.compute_properties or self.approx_trans_moments):
            raise NotImplementedError('use full-moment CVS-EE-UADC(2) without a restart')
        if (isinstance(nroots, bool) or not isinstance(nroots, Integral)
                or not 1 <= nroots <= self.dimension):
            raise ValueError(f'nroots must be between 1 and {self.dimension}')
        if (getattr(self, 'device', None) != 'gpu' and eris is None and self.with_df is None
                and getattr(self._scf, 'with_df', None)):
            eris = self.transform_integrals()
        result = super().kernel(nroots=int(nroots), eris=eris)
        self.spin_channels = self._adc_es.spin_channels
        _window(self, nroots, nroots, (nroots,), None)
        return result

    def _projected_pairs(self, es, eris, nroots, sigma, diag, xp):
        from . import _adc_symmetric
        from ._population import host

        sizes = tuple(map(len, self._indices))
        ns = sum(sizes[:2])
        rows = xp.asarray(self.configuration_indices)

        def action(vector):
            full = xp.zeros_like(diag)
            full[rows] = vector
            return sigma(full)[rows]

        count = min(nroots+2, len(rows))
        e, u, conv, res = _adc_symmetric.solve_block(
            es, action, diag[rows], count, None, sizes, xp=xp, nsingles=ns,
            cis=(eris, rows[:ns], False, nroots))
        _adc_symmetric.check_block('CVS-EE-UADC', e, u, conv, res, es.tol_residual, xp)
        es.guard_energies, es.guard_residuals, es.guard_converged = (
            host(x[nroots:]) for x in (e, res, conv))
        es.cvs_core_orbitals = self.core_orbitals
        es.cvs_group_tol = 1.e-8
        es.next_energy = float(e[nroots]) if count > nroots else np.inf
        es.truncated_multiplet = es.next_energy-float(e[nroots-1]) <= es.cvs_group_tol
        if es.truncated_multiplet:
            warnings.warn('nroots cuts a degenerate CVS group. Increase nroots.',
                          RuntimeWarning, stacklevel=3)
        full = xp.zeros((len(diag), nroots), dtype=u.dtype)
        full[rows] = u[:nroots].T
        return e[:nroots], full, conv[:nroots], res[:nroots], ('spin-conserving',)*nroots


def masked_amplitudes(dev, eris, core_masks, compute, xp):
    """MP amplitudes with selected holes excluded, in full active coordinates."""
    # For canonical ADC(2), the only first-order amplitudes are
    # doubles. Remove both occupied endpoints of their driving ERIs
    # before the second-order contractions, on private copies only.
    a, b = (xp.asarray(np.flatnonzero(m)) for m in core_masks)
    pairs = ((a, a), (a, b), (b, b))
    # PySCF 2.13 stores host ERIs as attributes of a lambda. copy()
    # returns that same function and would mask the secular ERIs too.
    ground = SimpleNamespace(**vars(eris))
    for name, (i, j) in zip(('ovvo', 'ovVO', 'OVVO'), pairs):
        block = xp.asarray(getattr(eris, name)[:]).copy()
        block[i] = 0.
        block[..., j] = 0.
        setattr(ground, name, block)
    t1, t2, ladder = compute(dev, ground)

    # Intermediates now contain valence-only first-order doubles.
    # Zero external core rows generated by the remaining unmasked
    # interactions. These amplitudes enter the transition operators.
    if not dev.approx_trans_moments:
        # CPU DF/out-of-core doubles can live in HDF5. Only basic
        # slices support scalar broadcasting there.
        def clear(block, rows, axis):
            if xp is np:
                for i in rows:
                    block[(slice(None),)*axis+(i,)] = 0.
            else:
                block[(slice(None),)*axis+(rows,)] = 0.

        for block, i in zip(t1[0], (a, b)):
            clear(block, i, 0)
        # Charged ADC(2) uses only first-order doubles. Its PySCF
        # placeholder for t2[1] is (None,).
        if dev.method_type == 'ee':
            for block, (i, j) in zip(t2[1], pairs, strict=True):
                clear(block, i, 0)
                clear(block, j, 1)
    return t1, t2, ladder
