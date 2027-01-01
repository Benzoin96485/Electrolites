"""Complete low-energy IP/EA-ADC(2) windows and spin-resolved Dyson moments.

See docs/M3_ADC_CHARGED.md for energy signs and spin conventions.
"""
from dataclasses import dataclass
from numbers import Integral
import warnings

import numpy as np
from pyscf import scf

from . import adc_ee, radc_count, radc_triplet, uadc_count
from ._adc_ion_solve import _solve
from ._adc_lanczos import Lanczos
from ._adc_rootwise import Rootwise
from ._population import host
from ._uadc_space import _core_indices

__all__ = ['solve', 'PoleGroup', 'Lanczos', 'Rootwise']


@dataclass(frozen=True)
class PoleGroup:
    """A complete energy group with spin-resolved AO Dyson coefficients.

    dyson[spin, ao, column] has two separate partner rows for an RHF
    spatial doublet. For UHF only the removed/added spin is occupied
    for a given column. strengths has shape (2, number of columns).
    """

    indices: tuple
    energies: np.ndarray
    channels: tuple
    dyson: np.ndarray
    strengths: np.ndarray

    @property
    def pole_strength(self):
        """Sum over all roots and both spin channels."""
        return float(self.strengths.sum())

    @property
    def first_moment(self):
        """Spin-summed first energy moment in hartree."""
        return float(np.sum(self.strengths*self.energies))

    @property
    def centroid(self):
        """Strength-weighted position in hartree. A zero-weight group has none."""
        return self.first_moment/self.pole_strength if self.pole_strength else None

    def density(self, order=0):
        """Return the zeroth or first AO spectral moment, shape (2, nao, nao).

        Contract each spin block with the AO overlap to obtain the spin
        contribution to pole_strength or first_moment.
        """
        if isinstance(order, bool) or not isinstance(order, Integral) or order not in (0, 1):
            raise ValueError('use spectral moment order 0 or 1')
        dx = self.dyson*self.energies if order else self.dyson
        return dx @ self.dyson.swapaxes(1, 2)


def _selection(mf, uhf, frozen, sector, ncvs, core, correlate, both):
    if ncvs is None and core is None:
        if not (correlate and both):
            raise ValueError('specify ncvs or core_orbitals to change the CVS model')
        return None
    if sector != 'ip':
        raise ValueError('core holes require the ip sector')
    if uhf:
        masks = tuple(~np.isin(np.arange(len(occ)), frozen[s])
                      for s, occ in enumerate(mf.mo_occ))
        return _core_indices(ncvs, core, mf.mo_occ, masks)
    return radc_triplet._core(mf.mol.nelec[0], (frozen or (),), ncvs, core, correlate, both)


def _dimensions(mf, uhf, frozen, sector, core=None, both=True):
    """Active occupied, active virtual and retained physical charged dimensions."""
    masks = frozen if uhf else (frozen or (),)
    occupations = mf.mo_occ if uhf else (mf.mo_occ,)
    occupied, virtual = [], []
    for mask, occ in zip(masks, occupations, strict=True):
        n = int(np.count_nonzero(occ))
        active = n-sum(i < n for i in mask)
        occupied.append(active)
        virtual.append(len(occ)-len(mask)-active)
    main, other = (occupied, virtual) if sector == 'ip' else (virtual, occupied)
    if uhf:
        i, j = main
        a, b = other
        c, d = map(len, core) if core else (i, j)
        aa, bb, ab = c*(i-c), d*(j-d), c*(j-d)+d*(i-c)
        if both:
            aa += c*(c-1)//2
            bb += d*(d-1)//2
            ab += c*d
        dim = c+d+aa*a+bb*b+ab*(a+b)
    else:
        c = len(core) if core else main[0]
        pairs = 2*c*(main[0]-c) + (c*c if both else 0)
        dim = c+pairs*other[0]
    return tuple(occupied), tuple(virtual), dim


def _audit(adc, uhf, requested, margin, dimension):
    """Validate both cumulative counts for the entire union and each spin."""
    counter = uadc_count if uhf else radc_count
    report = radc_count._audit(adc, counter.below, margin, {}, nroots=requested,
                               outer_dimension=dimension)
    if uhf:
        labels = np.array(adc._adc_es.spin_channels)[report['order']]
        if not np.isin(labels, ['alpha', 'beta']).all():
            raise RuntimeError('missing UHF pole spin')
        expected, observed = {}, {}
        for spin in ('alpha', 'beta'):
            cumulative = np.r_[0, np.cumsum(labels == spin)]
            expected[spin] = cumulative[report['expected']]
            observed[spin] = report['counts'][spin].reshape(-1, 2)
            report['matches'] &= np.all(expected[spin] == observed[spin], axis=1)
        report.update(spin_expected=expected, spin_observed=observed,
                      complete=report['complete'] and bool(report['matches'].all()))
    if 'edge_count' in report and not report['observed'][-1, 1] <= report['edge_count'] <= dimension:
        raise RuntimeError('inconsistent outer spectral count')
    return report


def _gram(adc, uhf):
    """Check the metric independently of the published Dyson strengths."""
    u = adc.U
    if uhf:
        return u.T @ u
    n, m = adc._nocc, adc._nvir
    if adc.method_type == 'ea':
        n, m = m, n
    d = u[n:].reshape(m, n, n, u.shape[1])
    exchange = np.einsum('aijp,ajiq->pq', d, d)
    return u[:n].T @ u[:n]+2.*(u[n:].T @ u[n:])-exchange


def _moments(adc, uhf, ranges):
    if not np.allclose(_gram(adc, uhf), np.eye(len(adc.E)), atol=1.e-8, rtol=0.):
        raise RuntimeError('charged eigenvectors are not orthonormal in the physical metric')
    if uhf:
        adc.dyson = np.stack([host(c) @ x for c, x in zip(adc.mo_coeff, adc.X, strict=True)])
        for s, label in enumerate(('alpha', 'beta')):
            off = np.array(adc.spin_channels) != label
            if not np.linalg.norm(adc.X[s][:, off]) < 1.e-9:
                raise RuntimeError('Dyson orbital disagrees with spin channel')
    else:
        dyson = host(adc.mo_coeff) @ adc.X
        adc.dyson = np.stack((dyson, dyson))
    metric = adc._scf.get_ovlp()
    strengths = np.sum(adc.dyson*(metric @ adc.dyson), axis=1)
    if (not np.isfinite(strengths).all() or np.any(strengths < -1.e-12)
            or not np.allclose(adc.P, strengths.sum(axis=0), atol=1.e-8, rtol=0.)):
        raise RuntimeError('invalid AO Dyson norms or pole strengths')
    adc.pole_groups = tuple(
        PoleGroup(tuple(range(i, j)), adc.E[i:j], adc.spin_channels[i:j],
                  adc.dyson[:, :, i:j], strengths[:, i:j]) for i, j in ranges)


def _window(adc, uhf, requested, attempts, report):
    """Keep the exact same columns in the parent and excited-state solver."""
    es = adc._adc_es
    n = len(report['order'])
    if not np.array_equal(report['order'], np.arange(n)):
        raise RuntimeError('unexpected ordering of charged eigenpairs')
    if n < len(es.E):
        if hasattr(es, 'next_energy'):
            es.next_energy = float(es.E[n])
            adc.truncated_multiplet = es.truncated_multiplet = False
        if hasattr(es, 'guard_energies'):
            for name, extra in (('guard_energies', es.E), ('guard_converged', es.conv),
                                ('guard_residuals', es.residual)):
                setattr(es, name, np.r_[host(extra[n:]), getattr(es, name)])
        es.E, es.U, es.P = es.E[:n], es.U[:, :n], es.P[:n]
        es.X = tuple(x[:, :n] for x in es.X) if uhf else es.X[:, :n]
        es.conv, es.residual = es.conv[:n], es.residual[:n]
    if uhf:
        adc.spin_channels = es.spin_channels = es.spin_channels[:n]
    else:
        adc.spin_channels = ('both',)*n
    if uhf and getattr(adc, 'device', None) == 'gpu':
        # The UADC device solver has already supplied these host copies.
        adc.E, adc.U, adc.P = adc.E[:n], adc.U[:, :n], adc.P[:n]
        adc.X = tuple(x[:, :n] for x in adc.X)
        adc.conv, adc.residual = adc.conv[:n], adc.residual[:n]
    else:
        adc.E, adc.U, adc.P = host(es.E), host(es.U), host(es.P)
        adc.X = tuple(host(x) for x in es.X) if uhf else host(es.X)
        adc.conv, adc.residual = host(es.conv), host(es.residual)
    adc.requested_nroots = requested
    adc.window_sizes = tuple(attempts)
    adc.rank_check = report
    _moments(adc, uhf, report['observed'])
    return adc


def solve(mf, sector, nroots=1, *, frozen=None, auxbasis=None, gpu=False, max_roots=None,
          tol_residual=1.e-9, margin=1.e-6, solver='auto',
          ncvs=None, core_orbitals=None, correlate_core=True, include_double_core=True):
    """Return the completed physical IP- or EA-ADC(2) parent.

    sector is 'ip' for removal or 'ea' for addition. Both energies are
    final minus initial in hartree. Positive EA-sector energies correspond
    to an energy cost for addition. The reference is real molecular RHF
    or UHF. Frozen indices refer to original MOs, with one list per spin
    for UHF. The correlation fit is independent of the HF J/K fit.

    For IP, select the first ncvs occupied orbitals or use core_orbitals
    with original spatial RHF indices or a pair of UHF index lists.
    The CVS default correlates the selected orbitals in the MP ground
    state and keeps at least one selected hole. Set correlate_core=False
    to mask those holes in the MP amplitudes or include_double_core=False
    to keep exactly one selected hole in the ionized space.

    Each group joins overlapping ±margin intervals. A Schur count checks
    both edges and, for UHF, the alpha and beta ranks separately. A missing
    state or incomplete last group expands the window up to max_roots,
    default min(dimension, max(2*nroots, nroots+8)). The result includes
    all additional members of the group containing the last requested root.
    E, U, P, X, conv and residual are host arrays. The columns of X are
    the active MO Dyson orbitals, one array per spin on UHF. dyson has
    shape (2, nao, nroot). Use pole_groups for complete spectral moments.

    solver accepts 'auto', 'lanczos', 'rootwise' and the corresponding
    Lanczos and Rootwise controls. Each solver history entry has a 'both'
    record for the restricted doublet or 'alpha' and 'beta' records for
    UHF. Use a new solve for another window or reference.
    """
    if not isinstance(sector, str) or sector not in ('ip', 'ea'):
        raise ValueError("sector must be 'ip' or 'ea'")
    if not all(isinstance(flag, (bool, np.bool_))
               for flag in (gpu, correlate_core, include_double_core)):
        raise TypeError('gpu and CVS flags must be boolean')
    controls = adc_ee._controls(solver)
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    if auxbasis is not None and (not isinstance(auxbasis, (str, dict, list, tuple))
                                 or not auxbasis):
        raise ValueError('use a nonempty ADC auxiliary basis specification')
    tol_residual = adc_ee._positive(tol_residual, 'tol_residual')
    margin = adc_ee._positive(margin, 'margin')
    if margin <= max(tol_residual, 1.e-9):
        raise ValueError('margin must exceed tol_residual and the 1.e-9 count clearance')
    uhf = isinstance(mf, scf.uhf.UHF)
    frozen, _ = adc_ee._reference(mf, uhf, frozen, False)
    core = _selection(mf, uhf, frozen, sector, ncvs, core_orbitals,
                      correlate_core, include_double_core)
    _, _, dimension = _dimensions(mf, uhf, frozen, sector, core, include_double_core)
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
    attempts, history = [], []
    k = nroots
    while True:
        attempts.append(k)
        with warnings.catch_warnings():
            if core:
                # A truncated intermediate request will be enlarged by the audit.
                warnings.filterwarnings('ignore', 'nroots cuts a degenerate CVS group')
            adc = _solve(mf, uhf, sector, core, frozen, k, backend, auxbasis, tol_residual,
                         controls, correlate_core=correlate_core,
                         include_double_core=include_double_core)
        if core and adc.dimension != dimension:
            raise RuntimeError('inconsistent projected IP dimension')
        es = adc._adc_es
        if controls is not None:
            channels = ('alpha', 'beta') if uhf else ('both',)
            history.append(dict(zip(channels, es._block_history, strict=True)))
            if isinstance(controls, Rootwise):
                adc.rootwise_history = tuple(history)
            else:
                adc.lanczos_history = tuple(history)
        if (not host(es.conv).all() or not np.all(host(es.residual) < tol_residual)
                or not np.isfinite(host(es.P)).all()):
            raise RuntimeError('invalid pole strengths or unconverged charged roots')
        report = _audit(adc, uhf, nroots, margin, dimension)
        if report['complete']:
            return _window(adc, uhf, nroots, attempts, report)
        if k >= limit:
            message = (f"Expected {report['expected'].tolist()}, "
                       f"observed {report['observed'].tolist()}")
            if 'edge_count' in report:
                message += f", outer count {report['edge_count']}"
            if uhf:
                message += (f", spin ranks {report['spin_expected']} versus "
                            f"{report['spin_observed']}")
            raise RuntimeError(f'Charged ADC spectral ranks disagree at max_roots={limit}. '+message)
        k = min(limit, max(k+max(1, k//2), int(report['observed'][-1, 1]),
                           report.get('edge_count', 0)))
        del es, adc
