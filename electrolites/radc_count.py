"""Count restricted ADC(2) eigenvalues by shifted Schur complements."""
from copy import copy
from numbers import Integral, Real

import numpy as np
from pyscf import lib
from pyscf.adc import radc

from ._population import array_module, host

__all__ = ['below', 'audit']


def _ovvv(es, eris, i, xp):
    n = es._nvir
    if eris.ovvv is None:
        if xp is np:
            from pyscf.adc import dfadc
        else:
            from . import _adc_df as dfadc
        return dfadc.get_ovvv_df(es, eris.Lov, eris.Lvv, i, 1).reshape(n, n, n)
    v = eris.ovvv[i]
    if v.shape == (n, n, n):
        return v
    if xp is np and v.shape == (n, n*(n+1)//2):
        return lib.unpack_tril(v)
    raise ValueError('unsupported ADC ovvv block')


def _coupling(ovoo, vi, vj, i, j, lo, hi, xp):
    """Rows (ij,ab) of the singlet doubles to singles coupling, before G."""
    no, nv = ovoo.shape[:2]
    c = xp.zeros((hi-lo, nv, no, nv))
    c[:, :, i] += vj[:, :, lo:hi].transpose(2, 0, 1)
    c[:, :, j] += vi[lo:hi].transpose(0, 2, 1)
    a, b = xp.arange(lo, hi), xp.arange(nv)
    c[a-lo, :, :, a] -= ovoo[j, :, i]
    c[:, b, :, b] -= ovoo[i, lo:hi, j]
    return c


def _blocks(es, eris, size, xp):
    """Yield C, G C, D and the multiplicity filter for each doubles tile."""
    no, nv = es._nocc, es._nvir
    eps = xp.asarray(es.mo_energy)
    eo, ev = eps[:no], eps[no:]
    kind = es.method_type
    if kind == 'ip':
        for a in range(nv):
            # The entire PySCF IP action carries a minus sign.
            c = -eris.ovoo[:, a, :, :]
            yield c, 2*c-c.swapaxes(0, 1), ev[a]-eo[:, None]-eo, None
        return
    for i in range(no):
        vi = _ovvv(es, eris, i, xp)
        if kind == 'ea':
            c = vi.transpose(2, 0, 1)
            yield c, 2*c-c.swapaxes(0, 1), ev[:, None]+ev-eo[i], None
            continue
        for j in range(i+1):
            vj = vi if i == j else _ovvv(es, eris, j, xp)
            for lo, hi in lib.prange(0, nv, size):
                c = _coupling(eris.ovoo, vi, vj, i, j, lo, hi, xp)
                d = ev[lo:hi, None]+ev-eo[i]-eo[j]
                # Joint exchange (ijab) <-> (jiba) leaves C invariant.
                # For i>j include both orders with G=I-Pab/2. For i=j
                # C is symmetric in a,b. Count only one of each ab,ba pair.
                if i == j:
                    unique = xp.arange(lo, hi)[:, None] >= xp.arange(nv)
                    yield c, .5*c, d, unique
                else:
                    exchange = _coupling(eris.ovoo, vj, vi, j, i, lo, hi, xp)
                    yield c, 2*c-exchange, d, None


def _inertia(es, eris, imds, thresholds, tolerance, block_size):
    sign = -1. if es.method_type == 'ip' else 1.
    blocks = _blocks(es, eris, block_size, array_module(imds))
    return _sweep(sign*imds, blocks, thresholds, tolerance)


def _sweep(singles, blocks, thresholds, tolerance):
    """Shifted inertia in an orthogonal singles basis, with streamed C and GC."""
    xp = array_module(singles)
    n = len(singles)
    shifts = xp.asarray(thresholds)
    matrices = singles[None, :, :]-shifts[:, None, None]*xp.eye(n)
    gaps = xp.full(len(shifts), xp.inf)
    inertia = xp.zeros(len(shifts), dtype=xp.int64)
    for c, gc, d, unique in blocks:
        c = c.reshape(d.size, n)
        gc = gc.reshape(d.size, n)
        for k, shift in enumerate(thresholds):
            denom = d-shift
            gaps[k] = xp.minimum(gaps[k], abs(denom).min())
            negative = denom < 0
            inertia[k] += (negative if unique is None else negative & unique).sum()
            # Avoid division by zero. Any shift near a pole is rejected below.
            safe = xp.where(abs(denom) <= tolerance, 1., denom).reshape(-1, 1)
            matrices[k] -= c.T @ (gc/safe)
    if not bool(xp.all(gaps > tolerance)):
        raise ValueError('move the threshold away from a doubles pole')
    reduced = []
    for matrix in matrices:
        scale = max(1., float(abs(matrix).max()))
        if not float(abs(matrix-matrix.T).max()) < 1.e-8*scale:
            raise ArithmeticError('nonfinite or asymmetric ADC Schur complement')
        reduced.append(xp.linalg.eigvalsh(.5*(matrix+matrix.T)))
    reduced = host(xp.stack(reduced))
    clearance = abs(reduced).min(axis=1)
    if not np.isfinite(reduced).all() or np.any(clearance <= tolerance):
        raise ValueError('move the threshold away from an ADC root')
    poles = host(inertia)
    return dict(count=poles+(reduced < 0).sum(axis=1), poles_below=poles, pole_gap=host(gaps),
                schur_gap=clearance, threshold=thresholds.copy(),
                backend='cpu' if xp is np else 'gpu')


def below(adc, thresholds, *, tolerance=1.e-9, block_size=16, max_memory=None):
    """Count physical valence ADC(2) roots below each real energy in Eh.

    Pass a completed PySCF RADC or Electrolites GPU RADC solver. The
    count is independent of the computed Ritz vectors and eigenvalues.
    The restrictions and cost are detailed in docs/M1_RADC_LOWEST.md.
    The input thresholds may lie between doubles poles. A threshold too
    close to a pole or a singular Schur complement raises ValueError.
    """
    if not isinstance(adc, radc.RADC):
        raise TypeError('expected the restricted ADC parent solver')
    es = getattr(adc, '_adc_es', None)
    if es is None or es is adc or not adc._scf.converged:
        raise RuntimeError('run SCF and the restricted ADC kernel first')
    kind = es.method_type
    if (str(es.method).lower() != 'adc(2)' or kind not in ('ip', 'ea', 'ee')
            or getattr(es, 'ncvs', None) or hasattr(es, 'cvs_core_orbitals')
            or str(adc.method).lower() != 'adc(2)' or str(adc.method_type).lower() != kind):
        raise NotImplementedError('requires unprojected RHF valence ADC(2)')
    if (not adc._scf.istype('RHF') or adc._scf.istype('KohnShamDFT')
            or adc._scf.istype('ROHF') or adc.mol.spin or adc.mol.omega
            or hasattr(adc.mol, 'lattice_vectors') or not np.isrealobj(adc.mo_coeff)
            or not np.isrealobj(adc.mo_energy)):
        raise NotImplementedError('requires a real molecular closed-shell RHF reference')
    if (es._scf is not adc._scf or es.with_df is not adc.with_df or es.t2 is not adc.t2
            or not np.array_equal(host(es.mo_energy), host(adc.mo_energy))
            or not np.array_equal(host(es.mo_coeff), host(adc.mo_coeff))
            or not np.array_equal(es.frozen, adc.frozen)):
        raise ValueError('reference, fit or active space changed after the ADC calculation')
    cuts = np.atleast_1d(host(thresholds))
    if (cuts.ndim != 1 or not len(cuts) or cuts.dtype.kind not in 'iuf'
            or not np.isfinite(cuts).all()):
        raise ValueError('provide one or more finite real energy thresholds')
    if max_memory is None:
        max_memory = adc.max_memory
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or any(not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x) or x <= 0
                   for x in (tolerance, max_memory))):
        raise ValueError('use a positive block size, clearance and memory budget')
    o, v = es._nocc, es._nvir
    n = dict(ip=o, ea=v, ee=o*v)[kind]
    tile = dict(ip=o**3, ea=v**3, ee=min(v, block_size)*v*n)[kind]
    mb = 8.e-6*((len(cuts)+9)*n*n + 6*tile + (0 if kind == 'ip' else 2*v**3))
    if mb > max_memory:
        raise MemoryError(f'ADC count workspace {mb:.1f} MB exceeds max_memory')
    xp = array_module(es.t2[0])
    if xp is np:
        # A new integral transformation need not construct the four-virtual
        # ladder that a full optical property calculation might have used.
        parent = copy(adc)
        parent.compute_properties = False
        parent.approx_trans_moments = True
        eris = parent.transform_integrals()
    else:
        from .adc_gpu import RADC
        if not isinstance(adc, RADC):
            raise NotImplementedError('requires a native RADC solver')
        if es.t2[0].device.id != xp.cuda.runtime.getDevice():
            raise ValueError('activate the GPU holding the ADC amplitudes')
        pool = xp.get_default_memory_pool()
        available = xp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit()-pool.used_bytes())
        if 1.e6*mb > available:
            raise MemoryError(f'ADC count workspace {mb:.1f} MB exceeds available device memory')
        eris = adc.transform_integrals() if adc.with_df is not None else adc._conventional(False)
    imds = es.get_imds(eris)
    result = _inertia(es, eris, imds, cuts.astype(float), tolerance, int(block_size))
    result.update(method_type=kind, workspace_mb=mb)
    return result

def _audit(adc, counter, margin, options):
    """Bracket each resolved group and compare both cumulative counts."""
    if (not isinstance(margin, Real) or isinstance(margin, bool)
            or not np.isfinite(margin) or margin <= 0.):
        raise ValueError('require a positive finite margin in hartree')
    es = getattr(adc, '_adc_es', None)
    e = host(getattr(es, 'E', None))
    if e.ndim != 1 or not len(e) or e.dtype.kind not in 'iuf' or not np.isfinite(e).all():
        raise ValueError('require a completed ADC spectrum of finite real energies')
    order = np.argsort(e, kind='stable')
    e = e[order]
    starts = np.r_[0, np.flatnonzero(np.diff(e) > 2*margin)+1]
    stops = np.r_[starts[1:], len(e)]
    bounds = np.column_stack((e[starts]-margin, e[stops-1]+margin))
    info = counter(adc, bounds.ravel(), **options)
    observed = info['count'].reshape(-1, 2)
    expected = np.column_stack((starts, stops))
    matches = (expected == observed).all(axis=1)
    return dict(complete=bool(matches.all()), order=order, bounds=bounds, matches=matches,
                expected=expected, observed=observed, counts=info)


def audit(adc, *, margin=1.e-6, **kwargs):
    """Compare ranks on both sides of every resolved physical RHF ADC(2) group.

    Combine overlapping ±margin intervals in Eh. A match counts states
    in each interval and all lower gaps. Check eigenvector residuals
    separately. Other keywords pass through to below().
    """
    return _audit(adc, below, margin, kwargs)
