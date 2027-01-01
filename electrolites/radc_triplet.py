"""Spin-adapted M_S=0 triplet EE-ADC(2) on a closed-shell RHF determinant.

The one- and two-hole ISR basis contains spins 0, 1 and 2. Rotation by
pi about y has eigenvalues (-1)**S at M_S=0. Its negative eigenspace
therefore contains just the triplets. Retain full spin-orbital vectors
for transitions, densities and derivatives after the projected solve.
"""
from numbers import Integral, Real
import warnings

import numpy as np
from pyscf import lib, scf
from pyscf.adc import uadc, uadc_ee

from . import _adc_symmetric, _uadc_ee


def _dimensions(no, nv, ncore=None, include_double_core=False):
    """Singles, same-spin double pairs and mixed-spin odd orbits."""
    if ncore is None:
        singles, distinct, same = no, no*(no-1)//2, no
    else:
        singles = ncore
        distinct = singles*(no-singles)
        same = singles if include_double_core else 0
        distinct += same*(same-1)//2
    pairs = nv*(nv-1)//2
    return singles*nv, distinct*pairs, distinct*nv**2+same*pairs


class _Space:
    """Pair distinct coordinates interchanged by alpha/beta exchange.

    UADC order is single alpha, single beta, aa, ab, bb. The ab block
    uses (i,j,a,b) and the partner of (i,j,a,b) is (j,i,b,a). The two
    fermionic transpositions cancel. Fixed points are spin even.
    """
    def __init__(self, no, nv, xp=np, *, holes=None, include_double_core=False):
        ncore = None if holes is None else int(np.count_nonzero(holes))
        self.blocks = ns, nl, _ = _dimensions(no, nv, ncore, include_double_core)
        self.size = sum(self.blocks)
        n, like, _ = _dimensions(no, nv)
        self.full = 2*(n+like) + n*n
        dtype = np.int32 if self.full <= np.iinfo(np.int32).max else np.int64
        plus = np.empty(self.size, dtype=dtype)
        minus = np.empty_like(plus)
        stop = ns + nl
        if holes is None:
            plus[:ns] = np.arange(n, dtype=dtype)
            plus[ns:stop] = 2*n + np.arange(like, dtype=dtype)
        else:
            # CVS commutes with spin exchange for identical spatial
            # selections. Keep full UADC indices on both sides of Q.
            keep = np.logical_or if include_double_core else np.logical_xor
            i, j = np.tril_indices(no, -1)
            pairs = np.flatnonzero(keep(holes[i], holes[j]))
            v = nv*(nv-1)//2
            plus[:ns] = (np.flatnonzero(holes)[:, None]*nv + np.arange(nv)).ravel()
            plus[ns:stop] = 2*n + (pairs[:, None]*v + np.arange(v)).ravel()
        minus[:ns] = plus[:ns] + n
        minus[ns:stop] = plus[ns:stop] + like + n*n
        ab = np.arange(nv**2, dtype=dtype)
        ba = ab.reshape(nv, nv).T.ravel()
        triangle = ab[ab > ba]
        for i in range(no):
            for j in range(i+1):
                if holes is not None and not keep(holes[i], holes[j]):
                    continue
                k = ab if i > j else triangle
                end = stop + len(k)
                plus[stop:end] = 2*n + like + (i*no+j)*nv**2 + k
                minus[stop:end] = 2*n + like + (j*no+i)*nv**2 + ba[k]
                stop = end
        self.plus, self.minus = xp.asarray(plus), xp.asarray(minus)
        self.xp = xp

    def expand(self, x):
        y = self.xp.zeros(self.full)
        t = x * np.sqrt(.5)
        y[self.plus], y[self.minus] = t, -t
        return y

    def reduce(self, x):
        return (x[self.plus] - x[self.minus]) * np.sqrt(.5)

    def diagonal(self, d, imds):
        # The two singles of an orbit couple. In the diagonal DD block
        # at second order no correction for the partner is needed.
        out = .5 * (d[self.plus] + d[self.minus])
        ns = self.blocks[0]
        out[:ns] -= imds[2].diagonal()[self.plus[:ns]]
        return out


def _space_for(adc, xp):
    """Odd isometry Q from reduced coordinates to the full UADC EE basis."""
    masks = getattr(adc, '_core_masks', (None, None))
    if not np.array_equal(masks[0], masks[1]):
        raise ValueError('triplet CVS requires identical alpha and beta core holes')
    return _Space(adc._nocc[0], adc._nvir[0], xp, holes=masks[0],
                  include_double_core=getattr(adc, 'include_double_core', False))


def _check_vectors(adc, xp, vectors):
    """Verify membership even at a crossing with an even-spin root."""
    space = _space_for(adc, xp)
    for u in vectors.T:
        if not float(xp.linalg.norm(u-space.expand(space.reduce(u)))) < 1.e-8:
            raise ValueError('root outside the selected triplet space')


def _eigenpairs(adc, es, mod, eris, nroots, xp):
    es._adc_solver = getattr(adc, '_adc_solver', None)
    space = _space_for(adc, xp)
    if not 1 <= nroots <= space.size:
        raise ValueError(f'nroots must be between 1 and {space.size}')
    imds = mod.get_imds(es, eris)
    diag = mod.get_diag(es, imds, eris)
    apply = (_uadc_ee.matvec(es, imds, eris) if xp is np else mod.matvec(es, imds, eris))
    if diag.shape != (space.full,) or not bool(xp.isfinite(diag).all()):
        raise ValueError('expected a finite closed-shell UADC diagonal')

    def reduced(x):
        return space.reduce(apply(space.expand(x)))

    count = min(space.size, nroots+1)
    w, y, conv, residual = _adc_symmetric.solve_block(
        es, reduced, space.diagonal(diag, imds), count, None, space.blocks,
        xp=xp, nsingles=space.blocks[0],
        cis=(eris, space.plus[:space.blocks[0]], True, nroots))
    _adc_symmetric.check_block('triplet', w, y, conv, residual, es.tol_residual, xp)
    # Test the spin-unprojected equation as well. For CVS keep the
    # entire selected configuration space, including spin-even rows.
    x = xp.stack([space.expand(v) for v in y])
    keep = slice(None)
    if hasattr(adc, 'core_orbitals'):
        keep = xp.asarray(adc.configuration_indices)
        es.cvs_core_orbitals = adc.core_orbitals
    full_residual = xp.stack([xp.linalg.norm((apply(v.copy())-e*v)[keep]) for e, v in zip(w, x)])
    _adc_symmetric.check_block('full triplet', w, x, conv, full_residual, es.tol_residual, xp)
    es.triplet_dimension = space.size
    es.next_energy = float(w[nroots]) if count > nroots else np.inf
    es.truncated_multiplet = es.next_energy - float(w[nroots-1]) <= 1.e-8
    if es.truncated_multiplet:
        warnings.warn('requested triplet window cuts a degenerate group. Increase nroots '
                      'before comparing transition vectors or densities', RuntimeWarning,
                      stacklevel=3)
    return w[:nroots], x[:nroots].T, conv[:nroots], full_residual[:nroots], ('triplet',)*nroots


class _Triplet:
    """Keep the same spin sector and window diagnostics on repeat solves."""
    _keys = {'triplet_dimension', 'truncated_multiplet', 'next_energy',
             'spin_channels', 'conv', 'residual'}

    def _secular(self, es, mod, eris, nroots, guess, projection):
        import cupy as cp
        return _eigenpairs(self, es, mod, eris, nroots, cp)

    def kernel(self, nroots=1, guess=None, eris=None):
        if (self.method != 'adc(2)' or self.method_type != 'ee' or
                self.ncvs is not None or guess is not None):
            raise NotImplementedError('use a triplet EE-ADC(2) solve without a restart')
        ncore = len(self.core_orbitals[0]) if hasattr(self, 'core_orbitals') else None
        dim = sum(_dimensions(self._nocc[0], self._nvir[0], ncore,
                              getattr(self, 'include_double_core', False)))
        if not _integer(nroots) or not 1 <= nroots <= dim:
            raise ValueError(f'nroots must be between 1 and {dim}')
        result = super().kernel(int(nroots), eris=eris)
        self.triplet_dimension = self._adc_es.triplet_dimension
        self.next_energy = self._adc_es.next_energy
        self.truncated_multiplet = self._adc_es.truncated_multiplet
        return result


class _TripletCPU(_Triplet, uadc.UADC):
    compute_amplitudes = _uadc_ee.amplitudes

    def ee_adc(self, nroots=1, guess=None, eris=None):
        if guess is not None:
            raise NotImplementedError('use a triplet EE solve without a restart')
        es = uadc_ee.UADCEE(self)
        es.E, es.U, es.conv, es.residual, es.spin_channels = _eigenpairs(
            self, es, uadc_ee, eris, nroots, np)
        es.P, es.X = es.get_properties(nroots) if self.compute_properties else (None, None)
        self.E, self.U, self.P, self.X = es.E, es.U, es.P, es.X
        self.conv, self.residual, self.spin_channels = es.conv, es.residual, es.spin_channels
        return es.E, es.U, es.P, es.X, es


class _CoreCPU(_TripletCPU):
    """Selected-hole neutral triplets in PySCF's full active EE basis."""
    single_weights = _uadc_ee.single_weights

    def __init__(self, uhf, frozen, core, correlate_core, include_double_core):
        super().__init__(uhf, frozen=frozen)
        self._core = (core, core)
        self._correlate_core = correlate_core
        self._include_double_core = include_double_core
        selected = np.zeros(len(self.mo_occ[0]), dtype=bool)
        selected[list(core)] = True
        self._core_masks = tuple(selected[m][:n] for m, n in
                                 zip(self.get_frozen_mask(), self._nocc, strict=True))
        self._indices = _uadc_ee.projector(self._nocc, self._nvir, self._core_masks,
                                           include_double_core)

    @property
    def core_orbitals(self):
        return self._core

    @property
    def correlate_core(self):
        return self._correlate_core

    @property
    def include_double_core(self):
        return self._include_double_core

    @property
    def configuration_indices(self):
        return np.concatenate(self._indices)

    def _projection(self):
        return self._indices

    def compute_amplitudes(self, eris):
        if self.correlate_core:
            return super().compute_amplitudes(eris)
        return _uadc_ee.masked_amplitudes(self, eris, self._core_masks, _uadc_ee.amplitudes, np)


def _integer(k):
    return isinstance(k, Integral) and not isinstance(k, (bool, np.bool_))


def _active(mf, frozen):
    if not isinstance(mf, scf.hf.RHF) or mf.istype('KohnShamDFT') or mf.istype('ROHF'):
        raise TypeError('use a closed-shell RHF reference')
    if hasattr(mf.mol, 'lattice_vectors') or mf.mol.spin != 0:
        raise NotImplementedError('use molecular spin-zero RHF')
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('triplet ADC requires a gas-phase RHF reference')
    if not mf.converged:
        raise RuntimeError('converge the RHF reference first')
    occ = np.asarray(mf.mo_occ)
    n = mf.mol.nelectron//2
    if (occ.ndim != 1 or len(occ) <= n or n < 1 or not np.all(occ[:n] == 2)
            or not np.all(occ[n:] == 0)):
        raise ValueError('expected occupied RHF orbitals followed by virtuals')
    c, e = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    if (c.shape != (mf.mol.nao, len(occ)) or e.shape != occ.shape
            or c.dtype.kind != 'f' or e.dtype.kind != 'f'
            or not np.isfinite(c).all() or not np.isfinite(e).all()
            or not np.allclose(c.T @ mf.get_ovlp() @ c, np.eye(len(occ)), atol=1.e-7, rtol=0.)):
        raise ValueError('expected real orthonormal orbitals and finite energies')
    if frozen is None:
        frozen = 0
    if _integer(frozen):
        if not 0 <= frozen < n:
            raise ValueError('frozen must leave an occupied orbital')
        indices = list(range(frozen))
    elif (isinstance(frozen, (list, tuple, np.ndarray)) and np.ndim(frozen) == 1
          and all(_integer(i) and 0 <= i < len(occ) for i in frozen)
          and len(set(frozen)) == len(frozen)):
        indices = list(map(int, frozen))
    else:
        raise ValueError('frozen must be a core count or unique spatial MO indices')
    mask = np.ones(len(occ), dtype=bool)
    mask[indices] = False
    no, nv = int(mask[:n].sum()), int(mask[n:].sum())
    if no == 0 or nv == 0:
        raise ValueError('frozen must leave an occupied and a virtual orbital')
    if e[:n][mask[:n]].max() >= e[n:][mask[n:]].min():
        raise ValueError('expected a positive active orbital gap')
    return no, nv, [indices, indices.copy()] if indices else None


def _core(occupied, frozen, ncvs, core_orbitals, correlate_core, include_double_core):
    if core_orbitals is None and ncvs is None:
        if correlate_core or include_double_core:
            raise ValueError('select core_orbitals or ncvs for CVS options')
        return None
    if ncvs is not None:
        if core_orbitals is not None or not _integer(ncvs) or not 1 <= ncvs <= occupied:
            raise ValueError('ncvs requires a positive occupied count and no core_orbitals')
        core_orbitals = tuple(range(ncvs))
    if (not isinstance(core_orbitals, (tuple, list, np.ndarray)) or np.ndim(core_orbitals) != 1
            or not len(core_orbitals)
            or not all(_integer(i) and 0 <= i < occupied for i in core_orbitals)
            or len(set(core_orbitals)) != len(core_orbitals)):
        raise ValueError('core_orbitals requires distinct occupied spatial MO indices')
    if frozen and set(core_orbitals).intersection(frozen[0]):
        raise ValueError('a selected core orbital cannot be frozen')
    return tuple(sorted(map(int, core_orbitals)))


def _new(uhf, frozen, gpu, compute_properties, core, correlate_core, include_double_core):
    if gpu:
        from .uadc_gpu import UADC
        if core is None:
            cls = UADC
            adc = cls(uhf, frozen=frozen, method_type='ee', compute_properties=compute_properties)
        else:
            from .uadc_xas import CVSEE
            cls = CVSEE
            adc = cls(uhf, frozen=frozen, core_orbitals=(core, core),
                      correlate_core=correlate_core, include_double_core=include_double_core,
                      compute_properties=compute_properties)
        # Keep CuPy imports local to the selected CUDA backend.
        lib.set_class(adc, (_Triplet, cls), 'TripletGPU' if core is None else 'TripletCVSGPU')
    else:
        adc = (_TripletCPU(uhf, frozen=frozen) if core is None else
               _CoreCPU(uhf, frozen, core, correlate_core, include_double_core))
        adc.method_type = 'ee'
        adc.compute_properties = compute_properties
    return adc


def solve(mf, nroots=1, *, frozen=None, gpu=False, tol_residual=1.e-8,
          max_cycle=100, max_space=48, compute_properties=True, auxbasis=None,
          ncvs=None, core_orbitals=None, correlate_core=False, include_double_core=False):
    """Return a completed spin-projected UADC(2) solver.

    Use canonical real RHF orbitals. A core count or a 0-based spatial
    frozen list applies identically to both spins. Request the fitted
    correlation integrals with auxbasis. A GPU solve uses the existing
    UADC device integral, amplitude and property equations. E and U
    contain the lowest triplet gaps in Eh and full column vectors.
    X holds two opposite spin transition blocks, P the spin-summed
    electric oscillator strengths. Each multiplet occurs just once.
    next_energy is the first unreturned triplet gap (infinity if all
    triplets were requested). A split spatial degeneracy emits a warning.

    Select neutral CVS triplets with ncvs (a prefix count) or core_orbitals
    (original occupied spatial MO numbers). The same holes are selected
    in both spin channels. By default exclude selected holes from MP
    correlation and keep exactly one selected hole in the excited basis.
    correlate_core and include_double_core independently relax these
    choices. For a matched valence-to-core transition, freeze the selected
    core in a valence triplet solve and call adc_ops.core_states on it.
    """
    if not all(isinstance(x, (bool, np.bool_)) for x in
               (compute_properties, gpu, correlate_core, include_double_core)):
        raise TypeError('gpu, compute_properties and CVS flags must be booleans')
    if getattr(mf, 'device', None) == 'gpu':
        mf = mf.to_cpu()
    no, nv, frozen = _active(mf, frozen)
    occupied = mf.mol.nelectron//2
    core = _core(occupied, frozen, ncvs, core_orbitals, correlate_core, include_double_core)
    dim = sum(_dimensions(no, nv, None if core is None else len(core), include_double_core))
    if not _integer(nroots) or not 1 <= nroots <= dim:
        raise ValueError(f'nroots must be between 1 and {dim}')
    if not all(_integer(i) and i > 0 for i in (max_cycle, max_space)):
        raise ValueError('max_cycle and max_space must be positive integers')
    if (not isinstance(tol_residual, Real) or isinstance(tol_residual, (bool, np.bool_))
            or not np.isfinite(tol_residual) or tol_residual <= 0.):
        raise ValueError('tol_residual must be positive and finite')
    adc = _new(mf.to_uhf(), frozen, gpu, compute_properties, core, correlate_core, include_double_core)
    if auxbasis is not None:
        adc.density_fit(auxbasis=auxbasis)
    adc.max_cycle, adc.max_space = max_cycle, max_space
    adc.tol_residual = float(tol_residual)
    adc.conv_tol = min(1.e-10, adc.tol_residual)
    adc.kernel(nroots=int(nroots))
    return adc
