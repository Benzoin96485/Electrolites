"""Physical level counts for spin-resolved ADC(2) via Schur inertia.

Only the singles block and a tile of the first-order coupling are
needed. The count does not use the energies, vectors or initial
subspace of the diagonalizer. A spin-adapted triplet counts once.
"""
from copy import copy
from numbers import Integral, Real

import numpy as np
from pyscf import lib, scf
from pyscf.adc import uadc, uadc_ea, uadc_ee, uadc_ip, uadc_ip_cvs

from . import _uadc_response as spin, radc_count
from ._population import host

__all__ = ['below', 'audit']


def _ovoo(eris, s, u):
    """Chemists' (j b | i k), first pair in s, second in u."""
    return getattr(eris, ('ov', 'OV')[s]+('oo', 'OO')[u])


def _ovvv(es, eris, s, u, j, xp):
    """Return (j b | a c) for one occupied orbital, including unlike spins."""
    block = getattr(eris, ('ov', 'OV')[s]+('vv', 'VV')[u])
    m, n = es._nvir[s], es._nvir[u]
    if block is None:
        if xp is np:
            from pyscf.adc import dfadc
        else:
            from . import _adc_df as dfadc
        ov, vv = getattr(eris, ('Lov', 'LOV')[s]), getattr(eris, ('Lvv', 'LVV')[u])
        return dfadc.get_ovvv_spin_df(es, ov, vv, j, 1).reshape(m, n, n)
    x = block[j]
    if x.shape == (m, n, n):
        return x
    if xp is np and x.shape == (m, n*(n+1)//2):
        return lib.unpack_tril(x)
    raise ValueError('unexpected UADC packed virtual integrals')


def _charged(es, eris, u, occupied, virtual, core, xp, both=True):
    """One spin sector u. Antisymmetrize once and keep one of each like pair."""
    ip = es.method_type == 'ip'
    pair, other = (occupied, virtual) if ip else (virtual, occupied)
    active = slice(None) if core is None else xp.asarray(np.flatnonzero(core[u]))
    for s in (u, 1-u):
        m, n = len(pair[s]), len(pair[u])
        if s == u:
            j, k = np.tril_indices(m, -1)
        else:
            j, k = np.unravel_index(np.arange(m*n), (m, n))
        if core is not None:
            selected = core[s][j].astype(int) + core[u][k]
            allowed = selected > 0 if both else selected == 1
            j, k = j[allowed], k[allowed]
        if not len(j):
            continue
        j, k = xp.asarray(j), xp.asarray(k)
        for a in range(len(other[s])):
            if ip:
                full = -_ovoo(eris, s, u)[:, a]
            else:
                full = _ovvv(es, eris, s, u, a, xp)
            c = full[j, k]
            if s == u:
                c -= full[k, j]
            c = c[:, active]
            d = pair[s][j] + pair[u][k] - other[s][a]
            yield c, c, -d if ip else d, None


def _term(c, sign, rows, i, a, b, pos, select, vj, oj):
    """Scatter one leg of C(ijab,kc) into selected singles (k,c).

    The other leg follows from joint hole and particle interchange.
    Each row has just one (a,b) so advanced-index writes never collide.
    """
    if pos >= 0:
        c[:, pos, :] += sign*vj[b, a, :]
    c[rows, :, a] -= sign*oj[b, i][:, select]


def _neutral(es, eris, occupied, virtual, core, both, triplet, size, xp, *, valence=False):
    """Expose the same spin-orbital rows to the inertia count and resolvent."""
    args = (es, eris, occupied, virtual, core, both, triplet, size, xp)
    for c, d, _ in _neutral_rows(*args, valence=valence):
        yield c, c, d, None


def _neutral_rows(es, eris, occupied, virtual, core, both, triplet, size, xp, *, valence=False):
    """Stream orthonormal EE rows. Retain selected core holes for CVS.

    For valence propagation in the same reference allow only holes
    outside the supplied core mask in both singles and doubles.
    For spin odd, retain the alpha-alpha row of each like-spin orbit
    and one of (ijab, jiba) in the mixed block. Taking the difference
    of the two singles legs then accounts for both sqrt(2) factors.
    """
    o, v = es._nocc, es._nvir
    keep = [np.arange(n) if core is None else np.flatnonzero(core[s] != valence)
            for s, n in enumerate(o)]
    slot = [np.full(n, -1, dtype=int) for n in o]
    for pos, ids in zip(slot, keep):
        pos[ids] = np.arange(len(ids))
    width = [len(ids)*n for ids, n in zip(keep, v)]
    n = width[0] if triplet else sum(width)
    ids = [xp.asarray(k) for k in keep]

    def singles(c, s):
        start = 0 if triplet or s == 0 else width[0]
        return c[:, start:start+width[s]].reshape(len(c), len(ids[s]), v[s])

    for s, u in ((0, 0), (0, 1), (1, 1)):
        like = s == u
        if triplet and s == 1:
            continue
        for i in range(o[s]):
            vi = oi = None
            for j in range(o[u]):
                if (like and i <= j) or (triplet and i < j):
                    continue
                if core is not None:
                    count = int(core[s][i]) + int(core[u][j])
                    if valence and count:
                        continue
                    if not valence and (count == 0 or (count == 2 and not both)):
                        continue
                if vi is None:
                    vi = _ovvv(es, eris, s, u, i, xp)
                    oi = _ovoo(eris, s, u)[i]
                vj = _ovvv(es, eris, u, s, j, xp)
                oj = _ovoo(eris, u, s)[j]
                lower = like or (triplet and i == j)
                for lo, hi in lib.prange(0, v[s], size):
                    a = np.repeat(np.arange(lo, hi), v[u])
                    b = np.tile(np.arange(v[u]), hi-lo)
                    if lower:
                        mask = a > b
                        a, b = a[mask], b[mask]
                    if not len(a):
                        continue
                    a, b = xp.asarray(a), xp.asarray(b)
                    rows = xp.arange(len(a))
                    c = xp.zeros((len(a), n))
                    left, right = singles(c, s), singles(c, u)
                    _term(left, 1, rows, i, a, b, slot[s][i], ids[s], vj, oj)
                    sign = -1 if triplet and not like else 1
                    _term(right, sign, rows, j, b, a, slot[u][j], ids[u], vi, oi)
                    if like:
                        _term(left, -1, rows, i, b, a, slot[s][i], ids[s], vj, oj)
                        _term(right, -1, rows, j, a, b, slot[u][j], ids[u], vi, oi)
                    d = virtual[s][a]+virtual[u][b]-occupied[s][i]-occupied[u][j]
                    yield c, d, (s, u, i, j, a, b)


def _singles(imds, vir, core, triplet, xp):
    a, b, ab = imds
    if triplet:
        m = .5*(a+b-ab-ab.T)
    else:
        m = xp.concatenate((xp.concatenate((a, ab), axis=1),
                            xp.concatenate((ab.T, b), axis=1)))
    if core is not None:
        mask = [np.repeat(c, v) for c, v in zip(core, vir)]
        idx = xp.asarray(np.flatnonzero(mask[0] if triplet else np.concatenate(mask)))
        m = m[idx[:, None], idx]
    return m


def _core(adc, es):
    if isinstance(es, uadc_ip_cvs.UADCIPCVS):
        if es.ncvs != adc.ncvs or not 0 < es.ncvs <= min(es._nocc):
            raise ValueError('invalid IP-CVS core selection')
        return tuple(np.arange(n) < es.ncvs for n in es._nocc)
    core = getattr(adc, '_core_masks', None)
    if core is None:
        if adc.ncvs is not None:
            raise ValueError('CVS selection changed after the solve')
        return None
    if (es.method_type == 'ea' or len(core) != 2
            or any(x.shape != (n,) or x.dtype != bool or not x.any()
                   for x, n in zip(core, es._nocc))):
        raise ValueError('invalid UADC core masks')
    for c, m, indices in zip(core, adc.get_frozen_mask(), adc.core_orbitals):
        if set(np.flatnonzero(m)[:len(c)][c]) != set(indices):
            raise ValueError('core orbitals changed after the solve')
    return core


def _parent(adc):
    if isinstance(adc, uadc.UADC):
        xp = np
        modules = dict(ip=uadc_ip, ea=uadc_ea, ee=uadc_ee)
    elif getattr(adc, 'device', None) == 'gpu':
        import cupy as xp
        from .uadc_gpu import UADC, _equations
        if not isinstance(adc, UADC):
            raise TypeError('expected a parent UADC solver')
        modules = _equations()[1]
    else:
        raise TypeError('expected a parent UADC solver')
    es = getattr(adc, '_adc_es', None)
    if es is None or es is adc or not adc._scf.converged:
        raise RuntimeError('run the UHF and UADC kernels first')
    kind = es.method_type
    if (str(adc.method).lower() != 'adc(2)' or es.method != 'adc(2)'
            or kind not in modules or str(adc.method_type).lower() != kind):
        raise NotImplementedError('requires a completed EE, IP or EA UADC(2) solve')
    mf = adc._scf
    if (not isinstance(mf, scf.uhf.UHF) or mf.istype('KohnShamDFT') or mf.mol.omega
            or hasattr(mf.mol, 'lattice_vectors') or min(*es._nocc, *es._nvir) <= 0):
        raise NotImplementedError('use molecular UHF with both occupied and virtual spins')
    if (mf is not es._scf or adc.mol is not mf.mol or adc.with_df is not es.with_df
            or adc.t2 is not es.t2):
        raise ValueError('reference, fit or amplitudes changed after the UADC calculation')
    if xp is not np and es.mo_coeff[0].device.id != xp.cuda.runtime.getDevice():
        raise ValueError('activate the GPU holding the UADC amplitudes')
    for s, m in enumerate(adc.get_frozen_mask()):
        c, e = mf.mo_coeff[s], mf.mo_energy[s]
        active = (es.mo_energy_a, es.mo_energy_b)[s]
        if (not np.isrealobj(c) or not np.isrealobj(e) or not np.isfinite(c).all()
                or not np.isfinite(e).all() or not np.array_equal(host(es.mo_coeff[s]), c[:, m])
                or not np.array_equal(host(active), e[m])
                or not np.array_equal(es.mo_occ[s], mf.mo_occ[s])):
            raise ValueError('require unchanged real UHF orbitals, occupations and frozen space')
    return es, modules[kind], xp


def _integrals(adc, es, core, xp):
    if xp is np:
        parent = copy(adc)
        parent.compute_properties, parent.approx_trans_moments = False, True
        eris = parent.transform_integrals()
    else:
        from .uadc_gpu import _eris
        model = copy(es)
        model.approx_trans_moments = True
        eris = _eris(model)
    excluded = ((), ())
    if core is not None and not getattr(adc, 'correlate_core', True):
        excluded = tuple(np.flatnonzero(m) for m in core)
    t, g, _ = spin.amplitudes(eris, (es.mo_energy_a, es.mo_energy_b), es._nocc, excluded, xp)
    for key, a in zip(spin._PAIRS, es.t2[0], strict=True):
        if not bool(xp.allclose(t[key], xp.asarray(a[:]), rtol=1.e-9, atol=1.e-9)):
            raise ValueError('inconsistent ADC amplitudes, core selection or integral fit')
    return eris


def _workspace(es, ncuts, size, max_memory, xp):
    no, nv = max(es._nocc), max(es._nvir)
    kind = es.method_type
    n = {'ee': sum(i*a for i, a in zip(es._nocc, es._nvir)), 'ip': no, 'ea': nv}[kind]
    tile = {'ee': min(size, nv)*nv, 'ip': no**2, 'ea': nv**2}[kind]
    mb = 8.e-6*((ncuts+10)*n*n + tile*(3*n+12) + (0 if kind == 'ip' else 4*nv**3))
    if mb > max_memory:
        raise MemoryError(f'UADC count workspace {mb:.1f} MB exceeds max_memory')
    if xp is not np:
        pool = xp.get_default_memory_pool()
        available = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit()-pool.used_bytes())
        if mb*1.e6 > available:
            raise MemoryError(f'UADC count workspace {mb:.1f} MB exceeds available device memory')
    return mb


def below(adc, thresholds, *, tolerance=1.e-9, block_size=16, max_memory=None):
    """Count spin-orbital ADC(2) roots strictly below each threshold in Eh.

    Pass the parent CPU or GPU solver after running its kernel. IP and
    EA return a total count and separate counts by spin. Neutral UADC
    counts all spin-conserving roots. A radc_triplet solve counts only
    spin-one roots. Core selection and the ground-state fit must be
    unchanged. No Ritz vectors or transition properties are needed.

    The extra memory budget is in MB and applies to the Schur step,
    in addition to the ordinary UADC integrals and intermediates.
    Avoid cuts within tolerance of a doubles pole or a singular Schur
    complement. A Schur gap is not an energy error estimate.
    """
    from ._adc_core_valence import _Projected
    if isinstance(adc, _Projected):
        adc = adc._count_parent()
    es, module, xp = _parent(adc)
    cuts = np.atleast_1d(host(thresholds))
    if (cuts.ndim != 1 or not len(cuts) or cuts.dtype.kind not in 'iuf'
            or not np.isfinite(cuts).all()):
        raise ValueError('provide finite real energy thresholds')
    cuts = cuts.astype(float)
    if max_memory is None:
        max_memory = getattr(adc, 'max_memory', adc.mol.max_memory)
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or any(not isinstance(q, Real) or isinstance(q, bool) or not np.isfinite(q) or q <= 0
                   for q in (tolerance, max_memory))):
        raise ValueError('use positive tolerance, block size and memory budget')
    block_size = int(block_size)
    mb = _workspace(es, len(cuts), block_size, max_memory, xp)
    core = _core(adc, es)
    triplet = hasattr(es, 'triplet_dimension')
    if triplet and (es.method_type != 'ee' or es._nocc[0] != es._nocc[1]
                    or es._nvir[0] != es._nvir[1]
                    or not bool(xp.array_equal(es.mo_coeff[0], es.mo_coeff[1]))
                    or not bool(xp.array_equal(es.mo_energy_a, es.mo_energy_b))
                    or (core is not None and not np.array_equal(*core))):
        raise ValueError('expected paired spatial orbitals and core masks for a triplet')
    eris = _integrals(adc, es, core, xp)
    energies = (es.mo_energy_a, es.mo_energy_b)
    occupied = [e[:i] for e, i in zip(energies, es._nocc)]
    virtual = [e[i:] for e, i in zip(energies, es._nocc)]
    imds = module.get_imds(es, eris)
    if es.method_type == 'ee':
        both = getattr(adc, 'include_double_core', True)
        m = _singles(imds, es._nvir, core, triplet, xp)
        blocks = _neutral(es, eris, occupied, virtual, core, both, triplet, block_size, xp)
        result = radc_count._sweep(m, blocks, cuts, tolerance)
    else:
        sectors = []
        for u, m in enumerate(imds):
            if core is not None:
                idx = xp.asarray(np.flatnonzero(core[u]))
                m = m[idx[:, None], idx]
            if es.method_type == 'ip':
                m = -m
            blocks = _charged(es, eris, u, occupied, virtual, core, xp,
                              getattr(adc, 'include_double_core', True))
            sectors.append(radc_count._sweep(m, blocks, cuts, tolerance))
        a, b = sectors
        result = dict(a, alpha=a['count'], beta=b['count'])
        for k in ('count', 'poles_below'):
            result[k] = a[k] + b[k]
        for k in ('pole_gap', 'schur_gap'):
            result[k] = np.minimum(a[k], b[k])
    result.update(method_type=es.method_type, triplet=triplet, cvs=core is not None,
                  workspace_mb=mb)
    return result


def audit(adc, *, margin=1.e-6, nroots=None, **kwargs):
    """Compare both ranks of each resolved UADC(2) group against the spectrum.

    Intersecting ±margin intervals (hartree) are grouped. The returned
    'expected' ranks follow the reported energies, 'observed' comes
    solely from Schur inertia. Array order is ascending energy. Check
    residuals independently. With nroots, audit only the lowest nroots
    energies and further members of their last group. Other keywords
    pass through to below().
    """
    return radc_count._audit(adc, below, margin, kwargs, nroots)
