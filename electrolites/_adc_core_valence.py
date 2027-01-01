"""Strict ADC(2) in disjoint neutral CVS and frozen-core valence spaces.

The two eigensystems share one ground-state wavefunction. No core-hole
configuration occurs in a valence vector. The ISR property operator acts
in the union of the two spaces. See docs/M3_ADC_CORE_VALENCE.md.
"""
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from numbers import Integral

import numpy as np
from pyscf import lib
from pyscf.adc import radc, radc_ao2mo, radc_ee, uadc, uadc_ao2mo, uadc_ee

from . import _adc_esa, _adc_symmetric, _uadc_ee, uadc_population
from ._population import host
from ._radc_space import _Space


def _tuple(value, restricted):
    return (value,) if restricted else tuple(value)


def _unpack(values, restricted):
    return values[0] if restricted else tuple(values)


@dataclass(frozen=True)
class _Channel:
    indices: tuple
    active: np.ndarray  # boolean in the original HF basis, including selected cores
    holes: np.ndarray   # boolean in the common active occupied space
    nv: int

    @property
    def frozen(self):
        return tuple(np.flatnonzero(~self.active).tolist())


def _channels(valence, core_orbitals, restricted):
    """Select original occupied MO numbers, never renumbered active holes."""
    if not hasattr(valence, 'get_frozen_mask'):
        raise TypeError('pass the parent valence EE-ADC(2) solver')
    try:
        groups = tuple(tuple(g) for g in _tuple(core_orbitals, restricted))
    except TypeError as exc:
        raise ValueError('use occupied core index sequences for each spin') from exc
    if len(groups) != (1 if restricted else 2):
        raise ValueError('use occupied core index sequences for each spin')
    channels = []
    masks = _tuple(valence.get_frozen_mask(), restricted)
    occupations = _tuple(valence.mo_occ, restricted)
    for group, mask, no, occ in zip(groups, masks, valence.mol.nelec[:len(groups)],
                                    occupations, strict=True):
        expected = (np.arange(len(mask)) < no)*(2 if restricted else 1)
        if not np.array_equal(host(occ), expected):
            raise ValueError('expected occupied HF orbitals first in each spin channel')
        if (not group or any(isinstance(i, bool) or not isinstance(i, Integral)
                             or not 0 <= i < no for i in group) or len(set(group)) != len(group)):
            raise ValueError('use distinct zero-based occupied core indices for each spin')
        active = np.array(host(mask), dtype=bool)
        if np.any(active[list(group)]):
            raise ValueError('freeze every selected core in the valence ADC solve')
        active[list(group)] = True
        holes = ~host(mask)[:no][active[:no]]
        channels.append(_Channel(tuple(sorted(map(int, group))), active, holes, int(active[no:].sum())))
    return channels


def _blocks(channels, phases=None):
    """Count selected holes and factor the signs for each full EE row block.

    Restricted doubles retain both simultaneous-pair partners. UHF same
    spins use strictly lower triangles for occupied and virtual pairs.
    Sign vectors refer to valence orbitals only, in their original order.
    """
    holes = tuple(c.holes.astype(np.int8) for c in channels)
    if phases is None:
        # No phase work is needed when constructing the CPU projector.
        phases = [(np.ones(1), np.ones(c.nv)) for c in channels]
    for h, (i, a) in zip(holes, phases, strict=True):
        yield h, i, a
    restricted = len(channels) == 1
    for p, q in ([(0, 0)] if restricted else [(0, 0), (0, 1), (1, 1)]):
        def pair(x, y, op):
            if p == q and not restricted:
                i, j = np.tril_indices(len(x), -1)
                return op(x[i], y[j])
            return op(x[:, None], y).ravel()

        yield (pair(holes[p], holes[q], np.add),
               pair(phases[p][0], phases[q][0], np.multiply),
               pair(phases[p][1], phases[q][1], np.multiply))


def _pad(amplitudes, channels, phases, xp):
    """Embed MP2 singles and MP1 doubles, keeping all selected core rows zero."""
    restricted = len(channels) == 1
    occ = [xp.asarray(np.flatnonzero(~c.holes)) for c in channels]
    no = [len(c.holes) for c in channels]
    s, t = [], []
    for n, h, (i, a), x in zip(no, occ, phases, _tuple(amplitudes[0], restricted), strict=True):
        y = xp.zeros((n, len(a)))
        y[h] = xp.asarray(x)*xp.asarray(i[:, None]*a)
        s.append(y)
    pairs = [(0, 0)] if restricted else [(0, 0), (0, 1), (1, 1)]
    for (p, q), x in zip(pairs, _tuple(amplitudes[1], restricted), strict=True):
        i, a = phases[p]
        j, b = phases[q]
        y = xp.zeros((no[p], no[q], len(a), len(b)))
        y[occ[p][:, None], occ[q]] = (xp.asarray(x)*xp.asarray(i[:, None]*j)[:, :, None, None]
                                      * xp.asarray(a[:, None]*b))
        t.append(y)
    return _unpack(s, restricted), _unpack(t, restricted)


def _unrestricted(channels, both):
    core = tuple(c.holes for c in channels)
    parts = _uadc_ee.projector(tuple(map(len, core)), tuple(c.nv for c in channels), core, both)
    rows = np.concatenate(parts)
    start = sum(len(count)*len(particles) for count, _, particles in _blocks(channels))

    def expand(vector):
        x = np.zeros(start)
        x[rows] = vector
        return x

    return rows, expand, lambda x: x[rows], tuple(map(len, parts))


def _projection(channels, both):
    """Indices, isometries and spin/rank block sizes in the orthonormal space."""
    if len(channels) == 1:
        c = channels[0]
        space = _Space('ee', c.holes, c.nv, both)
        rows = np.r_[space.singles, space.first]
        return rows, space.expand, space.reduce, (len(space.singles), len(space.first))
    return _unrestricted(channels, both)


def _audited_window(parent, sigma, diagonal, blocks, nsingles, nroots):
    """Certify the requested roots and their nearest neighbour by Schur inertia."""
    from . import radc_count, uadc_count

    es = parent._adc_es
    counter = radc_count if isinstance(parent, radc.RADC) else uadc_count
    dimension = len(diagonal)
    needed = min(dimension, nroots+1)
    size = min(dimension, nroots+2)
    limit = min(dimension, max(2*needed, needed+8))
    attempts = []
    while True:
        attempts.append(size)
        e, v, conv, estimate = _adc_symmetric.solve_block(
            es, sigma, diagonal, size, None, blocks, xp=np, nsingles=nsingles)
        if (e.shape != (size,) or v.shape != (size, dimension) or np.any(np.diff(e) < 0.)
                or conv.shape != e.shape or estimate.shape != e.shape or not conv.all()
                or not np.isfinite(e).all() or not np.isfinite(v).all()
                or not np.all((0. <= estimate) & (estimate < es.tol_residual))):
            raise RuntimeError('invalid or unconverged CPU CVS-EE window')
        # Work in physical coordinates. Reapply the original projected
        # action independently of any reconstructed matrix or Ritz images.
        gram = float(np.max(abs(v @ v.T-np.eye(size))))
        residual = np.array([np.linalg.norm(sigma(x.copy())-w*x)
                             for w, x in zip(e, v, strict=True)])
        if not gram < 1.e-8 or not np.max(residual) < es.tol_residual:
            raise RuntimeError('invalid CPU CVS-EE eigenvectors or projected residuals')
        es.E = e
        # A gap of 1e-8 Eh is the mixed-state grouping threshold. Move
        # both cuts outwards if one falls on a pole. Never lower the
        # clearance requirement or ignore a failed count.
        for margin in (5.e-9, 7.5e-9, 1.e-8):
            try:
                report = radc_count._audit(parent, counter.below, margin, dict(tolerance=1.e-10),
                                           nroots=needed, outer_dimension=dimension)
            except ValueError as exc:
                if margin == 1.e-8 or not str(exc).startswith('move the threshold'):
                    raise
            else:
                report['margin'] = margin
                break
        if report['complete']:
            return e, v, residual, gram, report, tuple(attempts)
        # If the *only* discrepancy is a group cut off by the trial
        # window, allow the count to determine its size. A 1s guard can
        # already be 24-fold degenerate in Ne/6-31G. A missed lower
        # level must not promote the retry limit in the same way.
        left, right = map(int, report['observed'][-1])
        if (len(report['order']) == size and report['matches'][:-1].all()
                and left == report['expected'][-1, 0] and right > size):
            limit = min(dimension, max(limit, right))
        if size == limit:
            raise RuntimeError(f'CPU CVS-EE ranks disagree after {size} roots. '
                               f"Expected {report['expected'].tolist()}, "
                               f"observed {report['observed'].tolist()}")
        size = min(limit, max(size+max(1, size//2), right,
                              report.get('edge_count', 0)))


def _project(es, eris, channels, both, nroots, adc):
    """Solve P M P without constructing four-virtual integrals."""
    restricted = len(channels) == 1
    rows, expand, reduce, blocks = _projection(channels, both)
    n = len(rows)
    if nroots > n:
        raise ValueError(f'nroots exceeds the physical CVS dimension {n}')
    nsingles = blocks[0] if restricted else sum(blocks[:2])
    es.conv_tol, es.tol_residual = 1.e-12, 1.e-9
    es.max_space, es.max_cycle = 80, 180
    imds = es.get_imds(eris)
    action = _uadc_ee.matvec(es, imds, eris)
    diagonal = es.get_diag(imds, eris)

    def sigma(x):
        return reduce(action(expand(x)))

    core = _unpack([c.indices for c in channels], restricted)
    parent = _count_parent(adc, es, core, both)
    # The transient count parent can reuse the same transformed integrals.
    # The published result retains no integral handles or array closures.
    parent.transform_integrals = lambda: eris
    e, u, residual, gram, report, attempts = _audited_window(
        parent, sigma, diagonal[rows], blocks, nsingles, int(nroots))
    stop = len(report['order'])
    es.E = e[:nroots].copy()
    es.U = np.column_stack([expand(x) for x in u[:nroots]])
    result = _Projected(es, core, both, residual[:nroots].copy(), adc, n, gram, attempts,
                        e[nroots:stop].copy(), residual[nroots:stop].copy(), report)
    for x in (es.E, es.U, result.residual, result.guard_energies, result.guard_residuals):
        x.flags.writeable = False
    return result


def _integrals(adc, ao2mo, restricted):
    """Transform only blocks needed by the strict ADC(2) secular problem.

    In PySCF the EE ground-to-excited moments trigger a four-virtual
    transform. This private core solve uses no ground-to-excited moments.
    Its MP amplitudes were already supplied by the full valence solve.
    """
    adc.approx_trans_moments = True
    if adc.with_df is not None:
        return ao2mo.transform_integrals_df(adc)
    n = max(_tuple(adc._nmo, restricted))
    nao = adc.mol.nao
    # Use the parent kernel's in-core memory estimate conservatively.
    pairs = nao*(nao+1)//2
    mb = (max(pairs**2, n**4)+(n*(n+1)//2)**2)*(8 if restricted else 16)/1.e6
    if adc._scf._eri is None or (not adc.incore_complete
                                 and mb+lib.current_memory()[0] >= adc.max_memory):
        return ao2mo.transform_integrals_outcore(adc)
    return ao2mo.transform_integrals_incore(adc)


def _count_parent(parent, es, holes, both):
    """Rebuild this projection with the same padded ground amplitudes."""
    restricted = isinstance(parent, radc.RADC)
    a = copy(parent)
    a._adc_es = es
    a.include_double_core = both
    a.correlate_core = False
    a.core_orbitals = holes
    core = _tuple(holes, restricted)
    active = _tuple(a.get_frozen_mask(), restricted)
    occ = _tuple(a._nocc, restricted)
    a._core_masks = tuple(np.isin(np.flatnonzero(m)[:n], group)
                          for m, n, group in zip(active, occ, core, strict=True))
    ao2mo = radc_ao2mo if restricted else uadc_ao2mo
    a.transform_integrals = partial(_integrals, copy(parent), ao2mo, restricted)
    return a


@dataclass(frozen=True)
class _Projected:
    """CPU neutral core eigenpairs for mixed transitions and scattering."""
    _adc_es: object
    core_orbitals: tuple
    include_double_core: bool
    residual: np.ndarray
    _parent: object = field(repr=False, compare=False)
    dimension: int
    gram_error: float
    window_sizes: tuple
    guard_energies: np.ndarray
    guard_residuals: np.ndarray
    guard_rank_check: dict = field(repr=False)
    correlate_core = False

    def _count_parent(self):
        return _count_parent(self._parent, self._adc_es, self.core_orbitals, self.include_double_core)

    @property
    def next_energy(self):
        return float(self.guard_energies[0]) if len(self.guard_energies) else np.inf

    @property
    def truncated_multiplet(self):
        return self.next_energy-self.E[-1] <= 1.e-8

    @property
    def E(self):
        return self._adc_es.E

    @property
    def U(self):
        return self._adc_es.U


def solve(valence, core_orbitals, nroots, include_double_core):
    from . import adc_ops, radc_triplet
    if (not isinstance(nroots, Integral) or isinstance(nroots, bool) or nroots < 1
            or not isinstance(include_double_core, (bool, np.bool_))):
        raise ValueError('use positive integer nroots and boolean include_double_core')
    restricted = isinstance(valence, radc.RADC)
    triplet = isinstance(valence, radc_triplet._Triplet)
    if triplet:
        # The public triplet solve uses spatial MO indices. Also accept
        # its two identical spin lists for a round trip with core_orbitals.
        if isinstance(core_orbitals, (list, tuple, np.ndarray)) and np.ndim(core_orbitals) == 1:
            core_orbitals = (core_orbitals, core_orbitals)
    channels = _channels(valence, core_orbitals, restricted)
    core = _unpack([c.indices for c in channels], restricted)
    frozen = _unpack([c.frozen for c in channels], restricted)
    if not any(c.frozen for c in channels):
        frozen = None
    xp, source, _, method, *_ = adc_ops._states(valence, None, True, 1.e-8)
    if 'CVS' in method or getattr(source, 'f_ov', None) is not None:
        raise ValueError('use a canonical valence EE-ADC(2) solve')
    if triplet or xp is not np:
        if triplet:
            if core[0] != core[1] or (frozen and frozen[0] != frozen[1]):
                raise ValueError('triplet CVS requires identical alpha and beta core selections')
            adc = radc_triplet._new(valence._scf, frozen, xp is not np, True, core[0], False,
                                    include_double_core)
        else:
            from . import radc_cvs, uadc_xas
            cls = radc_cvs.CVSEE if restricted else uadc_xas.CVSEE
            adc = cls(valence._scf, core_orbitals=core, frozen=frozen,
                      correlate_core=False, include_double_core=include_double_core)
        adc.with_df = valence.with_df
        adc.max_space, adc.max_cycle = 80, 180
        adc.conv_tol, adc.tol_residual = 1.e-12, 1.e-9
        adc.kernel(nroots=nroots)
        return adc

    cls, ee, ao2mo = ((radc.RADC, radc_ee.RADCEE, radc_ao2mo) if restricted
                      else (uadc.UADC, uadc_ee.UADCEE, uadc_ao2mo))
    adc = cls(valence._scf, frozen=frozen)
    adc.method, adc.method_type = 'adc(2)', 'ee'
    adc.max_memory, adc.incore_complete = valence.max_memory, valence.incore_complete
    adc.e_corr, adc.with_df = source.e_corr, source.with_df
    # The strict EE secular problem uses only first-order doubles.
    # Preserve second-order singles as well for the mixed property operator.
    phases = _basis(source, adc, channels)
    s, t = _pad((source.t1[0], source.t2[0]), channels, phases, np)
    adc.t1, adc.t2 = (s, None), (t, None)
    es = ee(adc)
    eris = _integrals(adc, ao2mo, restricted)
    return _project(es, eris, channels, include_double_core, nroots, adc)


def _same_molecule(a, b):
    # Ignore mutable operator origins in the leading libcint control area.
    return a is b or (a.nelec == b.nelec and np.array_equal(a._atm, b._atm)
                      and np.array_equal(a._bas, b._bas) and np.array_equal(a._env[20:], b._env[20:]))


def _basis(valence, core, channels):
    """Only independent real MO signs may differ between the two references."""
    restricted = len(channels) == 1
    if not _same_molecule(valence.mol, core.mol):
        raise ValueError('valence and core must share the same geometry and AO basis')
    a, b = valence.with_df, core.with_df
    if a is not b and (a is None or b is None or a.auxmol is None or b.auxmol is None
                       or not _same_molecule(a.auxmol, b.auxmol)):
        raise ValueError('valence and core must share the correlation fit')
    phases = []
    energies = ('mo_energy',) if restricted else ('mo_energy_a', 'mo_energy_b')
    for channel, energy, left, right, active in zip(
            channels, energies, _tuple(valence.mo_coeff_hf, restricted),
            _tuple(core.mo_coeff_hf, restricted), _tuple(core.mo_coeff, restricted), strict=True):
        x, y = host(left), host(right)
        if x.shape != y.shape:
            raise ValueError('mismatched orbital bases')
        if not np.array_equal(y[:, channel.active], host(active)):
            raise ValueError('inconsistent active core orbitals')
        signs = np.sign((x*y).sum(axis=0))
        use = np.r_[~channel.holes, np.ones(channel.nv, dtype=bool)]
        if (not np.allclose(x, y*signs, rtol=0., atol=1.e-8)
                or not np.allclose(host(getattr(valence, energy)), host(getattr(core, energy))[use],
                                    rtol=0., atol=1.e-8)):
            raise ValueError('valence and core must share the ordered canonical HF orbitals')
        phase = signs[channel.active][use]
        phases.append((phase[:-channel.nv], phase[-channel.nv:]))
    return phases


def _check_amplitudes(valence, core, channels, phases, xp):
    expected = _pad((valence.t1[0], valence.t2[0]), channels, phases, xp)
    for block, ref in zip((core.t1[0], core.t2[0]), expected, strict=True):
        for x, y in zip(_tuple(block, len(channels) == 1),
                        _tuple(ref, len(channels) == 1), strict=True):
            if x.shape != y.shape or not bool(xp.allclose(xp.asarray(x), y, rtol=0., atol=1.e-9)):
                raise ValueError('inconsistent valence and core MP ground amplitudes')


def _rows(vectors, cores, channels, phases, both, xp):
    """Insert valence amplitudes with the orbital phases of the core solve."""
    nv, nc = len(vectors), len(cores)
    out = xp.zeros((nv+nc, cores.shape[1]))
    out[nv:] = cores
    vpos = pos = 0
    for counts, i, a in _blocks(channels, phases):
        take = counts == 0
        stop = pos + len(counts)*len(a)
        vend = vpos + len(i)*len(a)
        block = out[:, pos:stop].reshape(nv+nc, len(counts), len(a))
        forbidden = take if both else counts != 1
        if bool(xp.any(xp.abs(block[nv:, xp.asarray(forbidden)]) > 1.e-10)):
            raise ValueError('core roots violate the requested CVS projection')
        signs = xp.asarray(i[:, None]*a)
        block[:nv, xp.asarray(take)] = vectors[:, vpos:vend].reshape(nv, len(i), len(a))*signs
        vpos, pos = vend, stop
    if (vpos, pos) != (vectors.shape[1], cores.shape[1]):
        raise ValueError('invalid valence or core EE vector layout')
    return out


def _cpu_states(core, indices, group, tol):
    from . import adc_ops
    es = core._adc_es
    e = es.E
    if indices is None:
        indices = range(len(e))
    groups = uadc_population._groups(e, indices, group, tol)
    data = adc_ops._selection(np, es, isinstance(es, radc_ee.RADCEE), 'CVS-EE-ADC(2)', groups)
    selected = data.selected
    if (not np.isfinite(e).all() or not np.isfinite(core.residual).all()
            or np.any(e[selected] <= 0.) or np.any(core.residual[selected] > 1.e-8)):
        raise ValueError('invalid CPU CVS eigenvalues or residuals')
    if len(e)-1 in selected and core.next_energy-e[-1] <= max(tol, 1.e-8):
        raise ValueError('incomplete degenerate CVS group, increase nroots')
    return data


def data(valence, core, vi, ci, grouped, tol):
    from . import adc_ops, radc_triplet
    if not hasattr(core, 'core_orbitals') or core.correlate_core:
        raise ValueError('use neutral CVS-EE roots with correlate_core=False')
    if isinstance(valence, radc_triplet._Triplet) != isinstance(core, radc_triplet._Triplet):
        raise ValueError('use triplet solves for both legs of a triplet-to-triplet spectrum')
    v = adc_ops._states(valence, vi, grouped, tol)
    xp, es, restricted, method, *_ = v
    if 'CVS' in method or getattr(es, 'f_ov', None) is not None:
        raise ValueError('use a canonical valence EE-ADC(2) solve')
    cpu = isinstance(core, _Projected)
    c = (_cpu_states(core, ci, grouped, tol) if cpu
         else adc_ops._states(core, ci, grouped, tol))
    if c.xp is not xp or restricted != c.restricted or 'CVS' not in c.method:
        raise ValueError('use the same spin convention and backend for both EE solves')
    channels = _channels(valence, core.core_orbitals, restricted)
    masks = _tuple(c.es.get_frozen_mask() if cpu else core.get_frozen_mask(), restricted)
    if not all(np.array_equal(ch.active, host(mask))
               for ch, mask in zip(channels, masks, strict=True)):
        raise ValueError('core and valence must freeze the same spectators and virtuals')
    phases = _basis(es, c.es, channels)
    _check_amplitudes(es, c.es, channels, phases, xp)
    return v, c, channels, phases


def vectors(valence, core, matched):
    """Normalized common-space rows for both mixed lines and coherent paths."""
    from . import adc_ops
    v, c, channels, phases = matched
    xp, es, restricted, *_ = v

    def select(adc, state):
        _, roots, _, _, groups, slices, selected = state
        if not isinstance(adc, _Projected):
            adc_ops._density(adc, roots, xp, restricted, selected)
        vectors = roots.U[:, selected].T.copy()
        if restricted:
            adc_ops._restricted_metric(roots, groups, slices, vectors, np)
        return vectors

    # The restricted CUDA solver stores columns on the host, the unrestricted
    # solver on device. Match that location for the insertion step.
    vectors = _rows(select(valence, v), select(core, c), channels, phases,
                    core.include_double_core, np if restricted else xp)
    if not restricted and not bool(xp.allclose(vectors @ vectors.T, xp.eye(len(vectors)),
                                               rtol=0., atol=1.e-7)):
        raise ValueError('expected orthogonal unrestricted EE vectors')
    return vectors


def densities(valence, core, matched, pairs, spin):
    v, c = matched[:2]
    return _adc_esa.densities(c.es, v.xp, v.restricted, vectors(valence, core, matched),
                              pairs, spin=spin)
