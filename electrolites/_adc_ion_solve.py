"""Physical charged ADC(2) eigenpairs shared by spectra and ion surfaces."""
from types import MethodType

import numpy as np
from pyscf.adc import radc, radc_ea, radc_ip, uadc, uadc_ea, uadc_ip

from . import _adc_symmetric as symmetric, _uadc_ee, _uadc_space
from ._adc_solve import _Amplitudes, _run
from ._adc_spectrum import _RestrictedIP, _UnrestrictedIP
from ._radc_space import _Core, _Space


def _block(es, action, diagonal, sizes, nroots):
    count = min(nroots+2, len(diagonal))
    e, u, conv, res = symmetric.solve_block(
        es, action, diagonal, count, None, sizes, xp=np, nsingles=sizes[0])
    if (not np.isfinite(e).all() or not np.isfinite(u).all()
            or not conv.all() or not np.all(res < es.tol_residual)):
        raise RuntimeError('unconverged or nonfinite charged ADC root window')
    if hasattr(es, '_cvs_space'):
        # Match the spatial GPU CVS solver's last-multiplet check.
        es.cvs_group_tol = 1.e-8
        es.next_energy = float(e[nroots]) if len(e) > nroots else np.inf
        es.truncated_multiplet = es.next_energy-e[nroots-1] <= es.cvs_group_tol
    if not isinstance(es, (uadc_ip.UADCIP, uadc_ea.UADCEA)):
        es.guard_energies, es.guard_converged, es.guard_residuals = (
            values[nroots:] for values in (e, conv, res))
    return e[:nroots], u[:nroots], conv[:nroots], res[:nroots]


def _restricted(es, sigma, diag, nroots):
    """Convert the restricted doublet norm to orthonormal coordinates."""
    o, v = es._nocc, es._nvir
    if hasattr(es, '_cvs_space'):
        space = es._cvs_space
    else:
        space = _Space.valence(es.method_type, o, v)

    def action(x):
        return space.reduce(sigma(space.expand(x)))

    sizes = (len(space.singles), len(space.first))
    diagonal = np.r_[diag[space.singles], diag[space.first]]
    es.E, u, es.conv, es.residual = _block(es, action, diagonal, sizes, nroots)
    es.U = np.column_stack([space.expand(x) for x in u])


def _unrestricted(es, sigma, diag, nroots, projection=None):
    """Solve each spin separately, merge and select the lowest union."""
    blocks = _uadc_space._blocks(es.method_type, es._nocc, es._nvir)
    if sum(blocks) != len(diag):
        raise ValueError('inconsistent charged UADC spin dimensions')
    if projection is None:
        edges = np.cumsum((0, *blocks))
        projection = tuple(np.arange(i, j) for i, j in zip(edges[:-1], edges[1:]))
    results, channels = [], []
    for label, channel in (('alpha', (0, 2, 3)), ('beta', (1, 4, 5))):
        rows = np.concatenate([projection[i] for i in channel])

        def action(v):
            full = np.zeros_like(diag)
            full[rows] = v
            return sigma(full)[rows]

        sizes = tuple(len(projection[i]) for i in channel)
        e, u, conv, residual = _block(es, action, diag[rows], sizes, nroots)
        y = np.zeros((len(e), len(diag)))
        y[:, rows] = u
        results.append((e, y, conv, residual))
        channels.extend([label]*len(e))
    e, u, conv, residual = (np.concatenate(z) for z in zip(*results))
    order = np.argsort(e, kind='stable')[:nroots]
    es.E, es.U = e[order], u[order].T
    es.conv, es.residual = conv[order], residual[order]
    es.spin_channels = tuple(channels[i] for i in order)


class _Charged(_Amplitudes):
    def _charged(self, nroots, guess, eris):
        es = self.sectors[self.method_type](self)
        es._adc_solver = getattr(self, '_adc_solver', None)
        if self.method_type == 'ea':
            es.matvec = MethodType(_uadc_ee._bound(es.matvec.__func__, eris), es)
        sigma, diag = es.gen_matvec(eris=eris)
        if nroots > len(diag):
            raise ValueError(f'nroots exceeds the charged ADC dimension {len(diag)}')
        if isinstance(self, (_CoreRADC, _CoreUADC)):
            es.cvs_core_orbitals = self.core_orbitals
        if isinstance(self, uadc.UADC):
            _unrestricted(es, sigma, diag, nroots, getattr(self, '_indices', None))
        else:
            if isinstance(self, _CoreRADC):
                es._cvs_space = self._space
            _restricted(es, sigma, diag, nroots)
        es.P, es.X = es.get_properties(nroots)
        return es.E, es.U, es.P, es.X, es

    ip_adc = ea_adc = ip_cvs_adc = _charged


class _RADC(_Charged, radc.RADC):
    sectors = {'ip': radc_ip.RADCIP, 'ea': radc_ea.RADCEA}


class _UADC(_Charged, uadc.UADC):
    sectors = {'ip': uadc_ip.UADCIP, 'ea': uadc_ea.UADCEA}


class _CoreRADC(_RestrictedIP, _Core, _RADC):
    """Project the full IP matrix in the spatial doublet metric."""
    _kind = 'ip'

    def __init__(self, mf, *, frozen, core_orbitals, correlate_core, include_double_core):
        super().__init__(mf, frozen=frozen)
        self.method_type = 'ip'
        self._select_core(None, core_orbitals, correlate_core, include_double_core)


class _CoreUADC(_UnrestrictedIP, _uadc_space._Core, _UADC):
    """Preserve the two spin spaces and all external Dyson orbitals."""
    def __init__(self, mf, *, frozen, core_orbitals, correlate_core, include_double_core):
        super().__init__(mf, frozen=frozen)
        self.method_type = 'ip'
        self._select_core(None, core_orbitals, correlate_core, include_double_core)
        self._indices = _uadc_space._projector(self._nocc, self._nvir, self._core_masks,
                                                include_double_core)

    def _projection(self):
        return self._indices

    def compute_amplitudes(self, eris):
        if self.correlate_core:
            return super().compute_amplitudes(eris)
        return _uadc_ee.masked_amplitudes(self, eris, self._core_masks, _uadc_ee.amplitudes, np)


def _projected(mf, uhf, frozen, core, correlate_core, include_double_core, gpu):
    if gpu:
        from . import radc_cvs, uadc_cvs
        cls = (uadc_cvs if uhf else radc_cvs).CVSIP
    else:
        cls = _CoreUADC if uhf else _CoreRADC
    return cls(mf, frozen=frozen, core_orbitals=core, correlate_core=correlate_core,
               include_double_core=include_double_core)


def _solve(mf, uhf, sector, core, frozen, nroots, backend, auxbasis, root_tol, controls=None,
           *, correlate_core=True, include_double_core=True):
    if core:
        if sector != 'ip':
            raise ValueError('core holes require the ip sector')
        adc = _projected(mf, uhf, frozen, core, correlate_core, include_double_core,
                         backend == 'gpu')
        if nroots > adc.dimension:
            raise ValueError(f'nroots exceeds the CVS-IP dimension {adc.dimension}')
    elif backend == 'cpu':
        adc = (_UADC if uhf else _RADC)(mf, frozen=frozen)
        adc.method_type = sector
    else:
        from . import adc_gpu, uadc_gpu
        adc = (uadc_gpu.UADC if uhf else adc_gpu.RADC)(mf, frozen=frozen, method_type=sector)
    adc._adc_solver = controls
    return _run(adc, nroots, backend, auxbasis, root_tol)
