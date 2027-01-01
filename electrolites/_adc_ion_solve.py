"""Physical charged ADC(2) eigenpairs shared by spectra and ion surfaces."""
from types import MethodType

import numpy as np
from pyscf.adc import radc, radc_ea, radc_ip, radc_ip_cvs, uadc, uadc_ea, uadc_ip, uadc_ip_cvs

from . import _adc_symmetric as symmetric, _uadc_ee
from ._adc_solve import _Amplitudes, _run
from ._radc_space import _Space


def _block(es, action, diagonal, sizes, nroots):
    count = min(nroots+2, len(diagonal))
    e, u, conv, res = symmetric.solve_block(
        es, action, diagonal, count, None, sizes, xp=np, nsingles=sizes[0])
    if (not np.isfinite(e).all() or not np.isfinite(u).all()
            or not conv.all() or not np.all(res < es.tol_residual)):
        raise RuntimeError('unconverged or nonfinite charged ADC root window')
    if isinstance(es, radc_ip_cvs.RADCIPCVS):
        # Match the spatial GPU CVS solver's last-multiplet check.
        es.cvs_group_tol = 1.e-8
        es.truncated_multiplet = len(e) > nroots and e[nroots]-e[nroots-1] <= es.cvs_group_tol
    if not isinstance(es, (uadc_ip.UADCIP, uadc_ea.UADCEA, uadc_ip_cvs.UADCIPCVS)):
        es.guard_energies, es.guard_converged, es.guard_residuals = (
            values[nroots:] for values in (e, conv, res))
    return e[:nroots], u[:nroots], conv[:nroots], res[:nroots]


def _restricted(es, sigma, diag, nroots):
    """Convert the restricted doublet norm to orthonormal coordinates."""
    o, v = es._nocc, es._nvir
    if isinstance(es, radc_ip_cvs.RADCIPCVS):
        # Native IP-CVS puts all cc, cv and vc pairs in separate blocks.
        # Order these in the nested (a, i, j) order of the spatial metric.
        c = es.ncvs
        space = _Space('ip', np.arange(o) < c, v, True)
        index = np.arange(v*o*o).reshape(v, o, o)
        native = np.r_[index[:, :c, :c].ravel(), index[:, :c, c:].ravel(), index[:, c:, :c].ravel()]
        space.first = c + np.argsort(native)
        space.full = space.size
    else:
        space = _Space.valence(es.method_type, o, v)

    def action(x):
        return space.reduce(sigma(space.expand(x)))

    sizes = (len(space.singles), len(space.first))
    diagonal = np.r_[diag[space.singles], diag[space.first]]
    es.E, u, es.conv, es.residual = _block(es, action, diagonal, sizes, nroots)
    es.U = np.column_stack([space.expand(x) for x in u])


def _channels(es):
    """Lengths of the two main and four satellite blocks in PySCF order."""
    (i, j), (a, b) = es._nocc, es._nvir
    if es.method_type == 'ea':
        (i, j), (a, b) = (a, b), (i, j)
    m, n = (es.ncvs, es.ncvs) if isinstance(es, uadc_ip_cvs.UADCIPCVS) else (i, j)
    mixed = i*j-(i-m)*(j-n)
    return m, n, m*(2*i-m-1)//2*a, mixed*b, mixed*a, n*(2*j-n-1)//2*b


def _unrestricted(es, sigma, diag, nroots):
    """Solve each spin separately, merge and select the lowest union."""
    blocks = _channels(es)
    if sum(blocks) != len(diag):
        raise ValueError('inconsistent charged UADC spin dimensions')
    edges = np.cumsum((0, *blocks))
    results, channels = [], []
    for label, channel in (('alpha', (0, 2, 3)), ('beta', (1, 4, 5))):
        rows = np.concatenate([np.arange(edges[i], edges[i+1]) for i in channel])

        def action(v):
            full = np.zeros_like(diag)
            full[rows] = v
            return sigma(full)[rows]

        sizes = tuple(blocks[i] for i in channel)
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
        es = self.sectors['cvs-ip' if self.ncvs else self.method_type](self)
        es._adc_solver = getattr(self, '_adc_solver', None)
        if self.method_type == 'ea':
            es.matvec = MethodType(_uadc_ee._bound(es.matvec.__func__, eris), es)
        sigma, diag = es.gen_matvec(eris=eris)
        if nroots > len(diag):
            raise ValueError(f'nroots exceeds the charged ADC dimension {len(diag)}')
        solve = _unrestricted if isinstance(self, uadc.UADC) else _restricted
        solve(es, sigma, diag, nroots)
        es.P, es.X = es.get_properties(nroots)
        return es.E, es.U, es.P, es.X, es

    ip_adc = ea_adc = ip_cvs_adc = _charged


class _RADC(_Charged, radc.RADC):
    sectors = {'ip': radc_ip.RADCIP, 'ea': radc_ea.RADCEA, 'cvs-ip': radc_ip_cvs.RADCIPCVS}


class _UADC(_Charged, uadc.UADC):
    sectors = {'ip': uadc_ip.UADCIP, 'ea': uadc_ea.UADCEA, 'cvs-ip': uadc_ip_cvs.UADCIPCVS}


def _solve(mf, uhf, sector, core, frozen, nroots, backend, auxbasis, root_tol, controls=None):
    if backend == 'cpu':
        adc = (_UADC if uhf else _RADC)(mf, frozen=frozen)
        adc.method_type = sector
        if core:
            adc.ncvs = len(core[0] if uhf else core)
    elif core:
        from . import radc_cvs, uadc_cvs
        adc = (uadc_cvs if uhf else radc_cvs).CVSIP(mf, core_orbitals=core, frozen=frozen)
    else:
        from . import adc_gpu, uadc_gpu
        adc = (uadc_gpu.UADC if uhf else adc_gpu.RADC)(mf, frozen=frozen, method_type=sector)
    adc._adc_solver = controls
    return _run(adc, nroots, backend, auxbasis, root_tol)
