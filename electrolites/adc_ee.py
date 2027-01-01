"""EE-ADC(2) with physical trial spaces and independent rank checks.

See docs/M3_ADC_EE.md for the spin convention and cost of window checks.
See docs/M3_ADC_CVS_SOC.md for matched restricted CVS spectra.
"""
import warnings
from numbers import Integral, Real
from types import MethodType

import numpy as np
from pyscf import scf
from pyscf.adc import radc, radc_ee, uadc, uadc_ee

from . import _adc_symmetric, _uadc_ee, _uadc_space, radc_count, radc_triplet, uadc_count
from ._adc_davidson import Davidson
from ._adc_lanczos import Lanczos
from ._adc_rootwise import Rootwise
from ._adc_solve import _Amplitudes, _run
from ._population import host
from ._radc_space import _Core, _Space

__all__ = ['solve', 'Davidson', 'Lanczos', 'Rootwise']


def _frozen(spec, nocc, nmo):
    """Resolve one spin or spatial selection in the original MO numbering."""
    if spec is None:
        return ()
    if isinstance(spec, Integral) and not isinstance(spec, bool):
        if not 0 <= spec < nocc:
            raise ValueError('frozen core count must leave an occupied orbital')
        return tuple(range(spec))
    if (not isinstance(spec, (tuple, list, np.ndarray)) or np.ndim(spec) != 1
            or any(isinstance(i, bool) or not isinstance(i, Integral)
                   or not 0 <= i < nmo for i in spec) or len(set(spec)) != len(spec)):
        raise ValueError('use distinct frozen orbital indices in the original MO range')
    if len([i for i in spec if i < nocc]) >= nocc or len([i for i in spec if i >= nocc]) >= nmo-nocc:
        raise ValueError('leave occupied and virtual orbitals active')
    return tuple(sorted(map(int, spec)))


class _EE(_Amplitudes):
    """PySCF amplitudes, sigma and full moments in a physical EE space."""
    def ee_adc(self, nroots, guess, eris):
        es = self.excited(self)
        es._adc_solver = getattr(self, '_adc_solver', None)
        es.matvec = MethodType(_uadc_ee._bound(es.matvec.__func__, eris), es)
        if isinstance(self, _Core):
            es._cvs_space = self._space
            es.cvs_core_orbitals = self.core_orbitals
        if isinstance(self, _CoreUADC):
            sigma, diag = es.gen_matvec(eris=eris)
            es.E, es.U, es.conv, es.residual, es.spin_channels = self._projected_pairs(
                es, eris, nroots, sigma, diag, np)
        else:
            _eigenpairs(es, nroots, eris, isinstance(self, uadc.UADC))
        if isinstance(self, _Core):
            es.cvs_group_tol = 1.e-8
            es.next_energy = float(es.guard_energies[0]) if len(es.guard_energies) else np.inf
            es.truncated_multiplet = es.next_energy-es.E[-1] <= es.cvs_group_tol
            if es.truncated_multiplet:
                warnings.warn('nroots cuts a degenerate CVS group. Increase nroots.',
                              RuntimeWarning, stacklevel=3)
        es.P, es.X = es.get_properties(nroots)
        return es.E, es.U, es.P, es.X, es


class _RADC(_EE, radc.RADC):
    excited = radc_ee.RADCEE


class _CoreRADC(_Core, _RADC):
    """Full active-space RHF vectors and both second-order MP amplitudes."""
    _kind = 'ee'

    def __init__(self, mf, frozen, core_orbitals, correlate_core, include_double_core):
        super().__init__(mf, frozen=frozen)
        self.method_type = 'ee'
        self._frozen = self.frozen
        self._select_core(None, core_orbitals, correlate_core, include_double_core)

    def kernel(self, nroots=1, guess=None, eris=None):
        if self.ncvs != self._selector or not np.array_equal(self.frozen, self._frozen):
            raise ValueError('construct a fresh solver to change a CVS or frozen selection')
        if (self.method != 'adc(2)' or self.method_type != 'ee' or guess is not None
                or not self.compute_properties or self.approx_trans_moments):
            raise NotImplementedError('use full-moment CVS-EE-ADC(2) without a restart')
        if (isinstance(nroots, bool) or not isinstance(nroots, Integral)
                or not 1 <= nroots <= self.dimension):
            raise ValueError(f'nroots must be between 1 and {self.dimension}')
        if eris is None and self.with_df is None and getattr(self._scf, 'with_df', None):
            # _run bound the conventional transform on the initial solve.
            # PySCF would otherwise inherit the SCF fit on a direct rerun.
            eris = self.transform_integrals()
        result = super().kernel(nroots=nroots, eris=eris)
        # PySCF only replaces _adc_es. Publish its current columns and
        # invalidate any earlier rank audit even on a direct kernel rerun.
        _window(self, nroots, nroots, (nroots,), None)
        return result

    def single_weights(self):
        """Weights by selected spatial hole, summed over virtual orbitals."""
        single = self.U[self._space.singles].reshape(len(self._holes), self._nvir, -1)
        return (single**2).sum(axis=1)


class _UADC(_EE, uadc.UADC):
    excited = uadc_ee.UADCEE


class _CoreUADC(_uadc_ee._Window, _uadc_space._Core, _UADC):
    """Neutral UHF CVS in the full spin-conserving PySCF EE layout."""
    single_weights = _uadc_ee.single_weights

    def __init__(self, mf, frozen, core_orbitals, correlate_core, include_double_core):
        super().__init__(mf, frozen=frozen)
        self.method_type = 'ee'
        self._select_core(None, core_orbitals, correlate_core, include_double_core)
        self._indices = _uadc_ee.projector(self._nocc, self._nvir, self._core_masks,
                                           include_double_core)

    def _projection(self):
        return self._indices

    def compute_amplitudes(self, eris):
        if self.correlate_core:
            return super().compute_amplitudes(eris)
        return _uadc_ee.masked_amplitudes(self, eris, self._core_masks, _uadc_ee.amplitudes, np)


def _eigenpairs(es, nroots, eris, uhf):
    sigma, diag = es.gen_matvec(eris=eris)
    occ, vir = es._nocc, es._nvir
    ns = int(np.dot(occ, vir))
    if uhf:
        i, j = occ
        a, b = vir
        blocks = (i*a, j*b, i*(i-1)*a*(a-1)//4, i*j*a*b, j*(j-1)*b*(b-1)//4)
        action = sigma
    else:
        space = getattr(es, '_cvs_space', None) or _Space.valence('ee', occ, vir)
        ns = len(space.singles)
        diag = np.concatenate((diag[space.singles], diag[space.first]))
        blocks = (ns, len(space.first))

        def action(v):
            return space.reduce(sigma(space.expand(v)))

    if nroots > len(diag):
        raise ValueError(f'nroots exceeds the physical EE dimension {len(diag)}')
    count = min(nroots+2, len(diag))
    e, v, conv, res = _adc_symmetric.solve_block(
        es, action, diag, count, None, blocks, xp=np, nsingles=ns,
        cis=(eris, None if uhf else space.singles, False, nroots))
    _adc_symmetric.check_block('EE', e, v, conv, res, es.tol_residual, np)
    es.guard_energies, es.guard_residuals, es.guard_converged = (
        x[nroots:] for x in (e, res, conv))
    es.conv, es.residual = conv[:nroots], res[:nroots]
    es.E = e[:nroots]
    es.U = v[:nroots].T if uhf else np.column_stack([space.expand(x) for x in v[:nroots]])


def _solve(mf, uhf, frozen, nroots, backend, auxbasis, root_tol, controls=None):
    if backend == 'cpu':
        adc = (_UADC if uhf else _RADC)(mf, frozen=frozen)
    else:
        from . import adc_gpu, uadc_gpu
        adc = (uadc_gpu.UADC if uhf else adc_gpu.RADC)(mf, frozen=frozen)
    adc.method_type = 'ee'
    adc._adc_solver = controls
    return _run(adc, nroots, backend, auxbasis, root_tol)


def _projected(mf, frozen, gpu, triplet, core, correlate_core, include_double_core):
    if triplet:
        return radc_triplet._new(mf.to_uhf(), frozen, gpu, True, core,
                                  correlate_core, include_double_core)
    if isinstance(mf, scf.uhf.UHF):
        if gpu:
            from .uadc_xas import _WindowCVSEE as CVSEE
        else:
            CVSEE = _CoreUADC
    elif gpu:
        from .radc_cvs import CVSEE
    else:
        CVSEE = _CoreRADC
    return CVSEE(mf, frozen=frozen, core_orbitals=core, correlate_core=correlate_core,
                 include_double_core=include_double_core)


def _reference(mf, uhf, frozen, triplet):
    if (not isinstance(mf, (scf.hf.RHF, scf.uhf.UHF)) or mf.istype('KohnShamDFT')
            or mf.istype('ROHF') or hasattr(mf.mol, 'lattice_vectors')
            or mf.mol.omega or getattr(mf, 'with_solvent', None) is not None):
        raise NotImplementedError('use real gas-phase molecular RHF or UHF')
    if not mf.converged:
        raise RuntimeError('converge the HF reference first')
    if (uhf and triplet) or (not uhf and mf.mol.spin):
        raise ValueError('spin projection requires closed-shell RHF')
    if uhf:
        if frozen is None or isinstance(frozen, Integral):
            frozen = (frozen, frozen)
        if not isinstance(frozen, (tuple, list)) or len(frozen) != 2:
            raise ValueError('use a core count or pair of UHF frozen selections')
        blocks = zip(mf.mo_occ, mf.mo_coeff, mf.mo_energy, mf.nelec, frozen, strict=True)
    else:
        blocks = [(mf.mo_occ, mf.mo_coeff, mf.mo_energy, mf.mol.nelec[0], frozen)]
    masks, occupied, virtual = [], [], []
    overlap = mf.get_ovlp()
    for occ, c, e, n, spec in blocks:
        if (not 0 < n < len(occ) or not np.all(occ[:n] == (1 if uhf else 2))
                or not np.all(occ[n:] == 0)):
            raise ValueError('require occupied followed by virtual orbitals in each spin')
        if (c.shape != (mf.mol.nao, len(occ)) or e.shape != occ.shape
                or c.dtype.kind != 'f' or e.dtype.kind != 'f'
                or not np.isfinite(c).all() or not np.isfinite(e).all()
                or not np.allclose(c.T @ overlap @ c, np.eye(len(occ)), atol=1.e-7, rtol=0.)):
            raise ValueError('use real orthonormal orbitals with finite energies')
        indices = _frozen(spec, n, len(occ))
        active = np.ones(len(occ), dtype=bool)
        active[list(indices)] = False
        if e[:n][active[:n]].max() >= e[n:][active[n:]].min():
            raise ValueError('require a positive active orbital gap')
        masks.append(indices)
        occupied.append(int(active[:n].sum()))
        virtual.append(int(active[n:].sum()))
    # A converged flag survives manual rotations or editing of orbitals.
    # The denominators and the singles block both require canonical MOs.
    fock = np.asarray(mf.get_fock())
    c = np.asarray(mf.mo_coeff)
    eps = np.asarray(mf.mo_energy)
    fmo = c.swapaxes(-1, -2) @ fock @ c
    defect = fmo - eps[..., None, :] * np.eye(eps.shape[-1])
    if not np.max(np.abs(defect)) < 1.e-5:
        raise ValueError('require canonical HF orbitals with consistent energies')
    if uhf:
        i, j = occupied
        a, b = virtual
        dim = i*a + j*b + i*(i-1)*a*(a-1)//4 + i*j*a*b + j*(j-1)*b*(b-1)//4
        return tuple(masks), dim
    if triplet:
        dim = sum(radc_triplet._dimensions(occupied[0], virtual[0]))
        return (masks[0], masks[0]) if masks[0] else None, dim
    n = occupied[0]*virtual[0]
    return masks[0] or None, n+n*(n+1)//2


def _window(adc, size, requested, attempts, report):
    """Publish the same accepted prefix for spectroscopy, derivatives and host users."""
    es = adc._adc_es
    if size < len(es.E):
        if hasattr(es, 'next_energy'):
            adc.next_energy = es.next_energy = float(es.E[size])
            adc.truncated_multiplet = es.truncated_multiplet = False
        for name, extra in (('guard_energies', es.E), ('guard_converged', es.conv),
                            ('guard_residuals', es.residual)):
            if hasattr(es, name):
                setattr(es, name, np.r_[host(extra[size:]), getattr(es, name)])
        es.E, es.U, es.P = es.E[:size], es.U[:, :size], es.P[:size]
        es.X = (tuple(x[:size] for x in es.X) if isinstance(es.X, (tuple, list))
                else es.X[:size])
        es.conv, es.residual = es.conv[:size], es.residual[:size]
        if hasattr(es, 'spin_channels'):
            adc.spin_channels = es.spin_channels = es.spin_channels[:size]
        if hasattr(es, 'transition_dipole'):
            es.transition_dipole = es.transition_dipole[:size]
    if hasattr(es, 'cvs_core_orbitals'):
        adc.next_energy = es.next_energy
        adc.truncated_multiplet = es.truncated_multiplet
    if getattr(adc, 'device', None) == 'gpu' and isinstance(adc._scf, scf.uhf.UHF):
        # The UADC GPU driver already publishes host copies. Keep the
        # transfer cost independent of whether the window was enlarged.
        adc.E, adc.U, adc.P = adc.E[:size], adc.U[:, :size], adc.P[:size]
        adc.X = tuple(x[:size] for x in adc.X)
        adc.conv, adc.residual = adc.conv[:size], adc.residual[:size]
    else:
        adc.E, adc.U, adc.P = host(es.E), host(es.U), host(es.P)
        adc.X = (tuple(host(x) for x in es.X) if isinstance(es.X, (tuple, list)) else host(es.X))
        adc.conv, adc.residual = host(es.conv), host(es.residual)
    adc.requested_nroots = requested
    adc.window_sizes = tuple(attempts)
    adc.rank_check = report
    return adc


def _positive(value, name):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not np.isfinite(value) or value <= 0.):
        raise ValueError(f'{name} must be positive and finite')
    return float(value)


def _controls(solver, *, neutral=False):
    if neutral:
        if isinstance(solver, Davidson):
            return solver
        if isinstance(solver, str) and solver == 'davidson':
            return Davidson()
    if isinstance(solver, (Lanczos, Rootwise)):
        controls = solver
    elif isinstance(solver, str) and solver == 'auto':
        controls = None
    elif isinstance(solver, str) and solver in ('lanczos', 'rootwise'):
        controls = Lanczos() if solver == 'lanczos' else Rootwise()
    else:
        options = ", 'davidson' or Davidson" if neutral else ""
        raise ValueError("solver must be 'auto', 'lanczos', 'rootwise', Lanczos, Rootwise"+options)
    return controls


def solve(mf, nroots=1, *, frozen=None, auxbasis=None, gpu=False, triplet=False,
          verify_count=True, max_roots=None, tol_residual=1.e-9, margin=1.e-6,
          ncvs=None, core_orbitals=None, correlate_core=False, include_double_core=False,
          solver='auto'):
    """Return a completed physical EE-ADC(2) solver with full moments.

    Use real canonical RHF (singlets, or triplets with triplet=True) or
    UHF (spin-conserving). Frozen selections are a core count, spatial
    indices for RHF, or a pair of index lists for UHF. auxbasis chooses
    the ADC fit independently of any SCF fit.

    Select neutral CVS states via ncvs (first occupied orbitals in
    each spin) or core_orbitals (original zero-based spatial indices
    for RHF, one nonempty list per spin for UHF).
    By default exclude the selected holes from MP
    correlation and keep exactly one selected hole in each excitation.
    correlate_core and include_double_core relax these two choices
    independently. Without a selection the solve is valence.

    By default, compare ranks on both sides of each group within nroots.
    On a missing root or incomplete final group expand the root window
    up to max_roots (default min(dimension, max(2*nroots, nroots+8))).
    Return the lowest nroots and all further members of their last group.
    Two energies belong to the same group if their ±margin intervals in
    Eh overlap, including chains of such overlaps. The check is independent
    of the eigensolver. With verify_count=False return exactly nroots
    without counting, grouping or retrying.

    solver='auto' uses the standard dense or Davidson path.
    solver='davidson' uses simultaneous CIS-guided Davidson. Pass a
    Davidson instance to control the initial singles, update diagonal,
    convergence test, subspace limits and restarts. davidson_history
    records all attempts, including the guard roots. Select
    solver='lanczos' for thick-restart block Lanczos, or supply a Lanczos
    instance for custom space, block, iteration and memory limits. The
    result records one lanczos_history entry per attempted window.
    solver='rootwise' locks successive roots using Davidson. Use
    Rootwise(method='lanczos') for a block Lanczos search per root.
    The result records rootwise_history including all guard roots.

    E (in Eh), U (column vectors), P (length oscillator strengths), X
    (MO transition blocks), conv and residual are host arrays. The solver
    retains the working state for adc_ops, tracking and derivatives.
    window_sizes records the attempted counts. rank_check is the accepted
    audit or None if disabled. These diagnostics refer to this solve only.
    """
    if not all(isinstance(x, (bool, np.bool_)) for x in
               (gpu, triplet, verify_count, correlate_core, include_double_core)):
        raise TypeError('gpu, triplet, verify_count and CVS flags must be booleans')
    controls = _controls(solver, neutral=True)
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    if auxbasis is not None and (not isinstance(auxbasis, (str, dict, list, tuple))
                                 or not auxbasis):
        raise ValueError('use a nonempty ADC auxiliary basis specification')
    tol_residual = _positive(tol_residual, 'tol_residual')
    margin = _positive(margin, 'margin')
    if verify_count and margin <= max(tol_residual, 1.e-9):
        raise ValueError('margin must exceed tol_residual and the 1.e-9 count clearance')
    uhf = isinstance(mf, scf.uhf.UHF)
    frozen, dimension = _reference(mf, uhf, frozen, triplet)
    occ = mf.mol.nelec[0]
    excluded = frozen if uhf or triplet else (frozen or (),)
    if uhf and (ncvs is not None or core_orbitals is not None):
        core = _uadc_space._active_core(mf, frozen, ncvs, core_orbitals)
        no = [n-sum(i < n for i in f) for n, f in zip(mf.nelec, frozen, strict=True)]
        a, b = (len(m)-n-len(f) for m, n, f in zip(mf.mo_occ, no, frozen, strict=True))
        c, d = map(len, core)
        aa, ab, bb = _uadc_space._hole_pairs(no, core, include_double_core)
        dimension = c*a+d*b + aa*a*(a-1)//2 + ab*a*b + bb*b*(b-1)//2
    else:
        core = radc_triplet._core(occ, excluded, ncvs, core_orbitals,
                                  correlate_core, include_double_core)
    if core and not uhf:
        indices = excluded[0] if excluded else ()
        no = occ - sum(i < occ for i in indices)
        nv = len(mf.mo_occ)-no-len(indices)
        if triplet:
            dimension = sum(radc_triplet._dimensions(no, nv, len(core), include_double_core))
        else:
            # One selected and one spectator hole, plus the symmetric
            # square of the selected singles when two holes are allowed.
            ns = len(core)*nv
            dimension = ns*(1+(no-len(core))*nv) + (ns*(ns+1)//2 if include_double_core else 0)
    if (not isinstance(nroots, Integral) or isinstance(nroots, bool)
            or not 1 <= nroots <= dimension):
        raise ValueError(f'nroots must be between 1 and {dimension}')
    nroots = int(nroots)
    if max_roots is None:
        max_roots = max(2*nroots, nroots+8)
    if (not isinstance(max_roots, Integral) or isinstance(max_roots, bool)
            or max_roots < nroots):
        raise ValueError('max_roots must be an integer at least nroots')
    limit = min(dimension, int(max_roots))
    backend = 'gpu' if gpu else 'cpu'
    counter = uadc_count if uhf or triplet else radc_count
    attempts, history = [], []
    k = nroots
    while True:
        attempts.append(k)
        if triplet or core:
            adc = _projected(mf, frozen, gpu, triplet, core, correlate_core, include_double_core)
            adc._adc_solver = controls
            with warnings.catch_warnings():
                if verify_count:
                    warnings.filterwarnings('ignore', 'requested triplet window cuts a degenerate',
                                            RuntimeWarning)
                    warnings.filterwarnings('ignore', 'nroots cuts a degenerate CVS', RuntimeWarning)
                adc = _run(adc, k, backend, auxbasis, tol_residual)
        else:
            adc = _solve(mf, uhf, frozen, k, backend, auxbasis, tol_residual, controls)
        es = adc._adc_es
        if isinstance(controls, Davidson):
            history.append(dict(es.davidson_info))
            adc.davidson_history = tuple(history)
        elif isinstance(controls, Rootwise):
            history.append(dict(es.rootwise_info))
            adc.rootwise_history = tuple(history)
        elif isinstance(controls, Lanczos):
            history.append(dict(es.lanczos_info))
            adc.lanczos_history = tuple(history)
        if (not host(es.conv).all() or not np.all(host(es.residual) < tol_residual)
                or not np.isfinite(host(es.P)).all()):
            raise RuntimeError('invalid transition strengths or unconverged EE roots')
        if not verify_count:
            return _window(adc, k, nroots, attempts, None)
        report = counter.audit(adc, nroots=nroots, margin=margin)
        if report['complete']:
            return _window(adc, len(report['order']), nroots, attempts, report)
        if k >= limit:
            raise RuntimeError(f'ADC spectral ranks disagree at max_roots={limit}. '
                               f"Expected {report['expected'].tolist()}, "
                               f"observed {report['observed'].tolist()}")
        # Include the missing multiplicity and grow geometrically if
        # the previous Krylov space missed progress on a lower group.
        k = min(limit, max(k + max(1, k//2), int(report['observed'][-1, 1])))
        del es, adc
