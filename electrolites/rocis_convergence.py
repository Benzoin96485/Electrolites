"""Effects of PNO truncation, spin-free root cutoffs and orbital windows in ROCIS."""
from dataclasses import replace

import numpy as np

from . import rocis, rocis_rixs, rocis_soc, rohf_cis
from ._population import array_module, host
from ._rocis_matrix import transition_densities
from ._rocis_space import donor_windows, space
from .ecd import gauge_origin

__all__ = ['analyze', 'soc', 'rixs', 'rixs_windows']


def _groups(dets, n, occupied):
    """Factor determinants into their occupied part and at most one virtual."""
    mask = (1 << occupied)-1
    groups = {}
    for row, det in enumerate(dets):
        alpha, beta = det % (1 << n), det >> n
        a, b = alpha >> occupied, beta >> occupied
        if a.bit_count()+b.bit_count() > 1:
            raise ValueError('expected at most one virtual electron')
        # Count the spin of the external particle separately. All occupied
        # orbitals precede it within that spin, so no permutation is needed.
        key = (alpha & mask, beta & mask, int(bool(a))-int(bool(b)))
        groups.setdefault(key, []).append(((a | b).bit_length()-1, row))
    return groups


def _embedding(full, reduced, info):
    """Exact Slater overlaps, including all open-shell spin recouplings."""
    u, dets, active = full
    v, other, slots = reduced
    xp = array_module(u)
    nocc = len(active)-len(info['virtual'])
    if (not np.array_equal(active[nocc:], info['virtual'])
            or not np.array_equal(active[:nocc], slots[:nocc])
            or not np.array_equal(slots[nocc:], info['slots'])):
        raise ValueError('inconsistent PNO embedding')
    left = _groups(dets, len(active), nocc)
    right = _groups(other, len(slots), nocc)
    lift = xp.zeros((len(dets), len(other)))
    rot = xp.asarray(info['rotation'])
    for key, columns in right.items():
        if key[-1] == 0:
            lift[left[key][0][1], columns[0][1]] = 1.
        else:
            i = xp.asarray([r for _, r in sorted(left[key])])
            j = xp.asarray([r for _, r in sorted(columns)])
            lift[i[:, None], j] = rot
    q = u.T @ lift @ v
    if not xp.allclose(q.T @ q, xp.eye(q.shape[1]), atol=1.e-9, rtol=0.):
        raise RuntimeError('the reduced CSFs do not form an isometry')
    return q


def _solve(h, transform, links, c, dipole, nroots):
    xp = array_module(c)
    w, x = xp.linalg.eigh(h)
    size = len(w) if nroots is None else nroots+1
    w, x = w[:size], x[:, :size]
    if not xp.isfinite(w).all() or float(xp.max(abs(h @ x-x*w))) > 1.e-8:
        raise RuntimeError('inconsistent ROCIS eigenproblem')
    gaps = w[1:]-w[0]
    if float(gaps[0]) < 1.e-8:
        raise ValueError('degenerate ROCIS initial state, use rocis.matrices')
    det = transform @ x
    density = transition_densities(det[:, 0], det[:, 1:], links, c.shape[1])
    r = c.T @ dipole @ c
    moments = density.reshape(size-1, -1) @ r.reshape(3, -1).T
    strength = (2./3)*gaps*(moments**2).sum(axis=1)
    return x, dict(dimension=len(h), ground_shift=float(w[0]), energy=host(gaps),
                   f_length=host(strength), reference_weight=float(x[0, 0]**2))


def _build(mf, nroots, orbwin, classes, block_size, stationarity_tol, limit, dftcis, pno):
    c, f, eri, specs, checks = rocis._prepare(
        mf, orbwin, classes, {0: nroots}, block_size, stationarity_tol, limit,
        'singles', dftcis=dftcis, pno=pno)
    h, u, dets, links, info = rocis._project(f, eri, specs[0])
    return h, (u, dets, info['active']), links, c, checks


def _point(full, reference, options, pno, dipole):
    h0, basis, x0 = full
    h, sub, links, c, checks = _build(**options, pno=pno)
    q = _embedding(basis, sub, checks['pno'])
    projected = q.T @ h0 @ q
    args = sub[0], links, c, dipole, options['nroots']
    xp = array_module(h)
    y, ritz = _solve(projected, *args)
    z, rebuilt = _solve(h, *args)
    overlap = x0.T @ q
    n = len(ritz['energy'])
    truncation = ritz['energy']-reference['energy'][:n]
    # Rayleigh-Ritz applies to ordered eigenvalues. Subtracting two
    # different CI ground energies need not preserve an upper bound.
    delta = ritz['ground_shift']-reference['ground_shift']
    if min(delta, delta+truncation.min()) < -1.e-8:
        raise RuntimeError('projected eigenvalues violate the variational bound')
    return dict(pno=checks['pno'], projected=ritz, rebuilt=rebuilt,
                truncation=truncation, rebuilding=rebuilt['energy']-ritz['energy'],
                total=rebuilt['energy']-reference['energy'][:n],
                matrix_error=float(xp.max(abs(h-projected))),
                retained_weight=host((overlap**2).sum(axis=1)),
                projected_overlap=host((overlap @ y)**2),
                rebuilt_overlap=host((overlap @ z)**2))


def analyze(mf, nroots=None, *, pno, cutoffs=None, dftcis=None, orbwin=None, classes=None,
            block_size=32, stationarity_tol=1.e-6, max_memory=None, origin='charge'):
    """Audit ordered spin-free excitation gaps and length strengths.

    The full virtual window is solved once. Each point first projects the
    full Hamiltonian, then compares to a fresh calculation on the same
    recanonicalized PNOs. Use a rocis.CorePNO configuration. cutoffs, if
    given, overrides its cutoff. nroots counts excited reference-spin
    roots, and must fit the smallest reduced space. None returns all.

    All energies are Hartree. Overlaps are squared, with full roots on
    rows and reduced roots on columns, including both ground states.
    retained_weight sums over the entire selected space regardless of
    nroots. Use sums over complete degenerate groups when comparing lines.
    With project_dft=True the rebuilt result uses the compact projection
    algorithm and rebuilding measures its numerical discrepancy. This dense
    validation calculation requires space for the full problem.
    """
    if not isinstance(pno, rocis.CorePNO):
        raise ValueError('pno requires a CorePNO selection')
    if cutoffs is None:
        selections = [pno]
    else:
        if (not isinstance(cutoffs, (tuple, list, np.ndarray)) or np.ndim(cutoffs) != 1
                or not len(cutoffs)):
            raise ValueError('cutoffs must be a nonempty sequence')
        selections = [replace(pno, cutoff=t) for t in cutoffs]
    rocis._requests(nroots, 0, 0)
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    limit = mf.max_memory if max_memory is None else max_memory
    options = dict(mf=mf, nroots=nroots, orbwin=orbwin, classes=classes, block_size=block_size,
                   stationarity_tol=stationarity_tol, limit=limit, dftcis=dftcis)
    h0, basis, links, c, checks = _build(**options, pno=None)
    xp = array_module(c)
    with mf.mol.with_common_orig(point):
        dipole = xp.asarray(mf.mol.intor_symmetric('int1e_r', comp=3))
    x0, ref = _solve(h0, basis[0], links, c, dipole, nroots)
    del links, c
    # Reserve full-space arrays and intermediates across the second solve.
    reserve = 1.e-6*(h0.nbytes+x0.nbytes+basis[0].nbytes+dipole.nbytes)
    if reserve >= limit:
        raise MemoryError('insufficient memory for the ROCIS convergence comparison')
    options['limit'] -= reserve
    points = [_point((h0, basis, x0), ref, options, sel, dipole) for sel in selections]
    return dict(reference=ref, points=points, backend='cpu' if xp is np else 'gpu',
                orbital_residual=checks['orbital_residual'], origin=point)


def _selection(parent, counts, complete):
    """Take separate prefixes of the spin-free sectors, retaining every M."""
    if not isinstance(counts, (tuple, list, np.ndarray)) or np.shape(counts) != (3,):
        raise ValueError('each cutoff must be (nroots, higher, lower)')
    requested = rocis._requests(*counts)
    missing = requested.keys()-parent['sectors'].keys()
    if missing:
        raise ValueError('requested spin sector is absent from the parent calculation')
    roots = parent['root_energy']
    retained, indices = {}, []
    start = offset = 0
    for change, info in parent['sectors'].items():
        mult = info['multiplicity']
        size = len(info['coeff'])
        if change in requested:
            count = requested[change]
            n = size if count is None else int(count)+int(change == 0)
            if n > size:
                raise ValueError(f'cutoff exceeds retained roots for multiplicity {mult}')
            stop = rocis._root_boundary(roots[start:start+size], n, (mult-1)/2, complete)
            retained[change] = stop-int(change == 0)
            indices.append(np.arange(offset, offset+mult*stop))
        start += size
        offset += mult*size
    if start != len(roots) or offset != len(parent['energies']):
        raise ValueError('inconsistent parent spin sectors')
    return tuple(retained.get(k, 0) for k in (0, 1, -1)), np.concatenate(indices)


def _profile(lines, grid, width):
    """Limit the Gaussian grid by stick temporary to about 2**18 entries."""
    step = max(1, (1 << 18)//len(lines['f_length']))
    return np.concatenate([rocis_soc.spectrum(lines, grid[i:i+step], fwhm_ev=width)
                           for i in range(0, len(grid), step)])


def _subspace(parent, basis, xp, vectors):
    # Restrict the Hamiltonian *before* spin mixing. The columns of
    # overlap express the new SOC eigenvectors in the parent's mixed
    # basis, which is also the basis of the saved dipole operators.
    # basis holds row indices or an isometry in the parent (root, M) basis.
    if basis.ndim == 1:
        sub = xp.asarray(parent['hamiltonian'][np.ix_(basis, basis)])
        rows = vectors[xp.asarray(basis)]
    else:
        sub = basis.T @ (xp.asarray(parent['hamiltonian']) @ basis)
        sub = .5*(sub+sub.conj().T)
        rows = basis.T @ vectors
    e, u = xp.linalg.eigh(sub)
    overlap = rows.conj().T @ u
    residual = float(xp.linalg.norm(sub @ u-u*e, axis=0).max())
    metric = float(abs(overlap.conj().T @ overlap-xp.eye(len(e))).max())
    if not np.isfinite([residual, metric]).all() or residual > 1.e-8 or metric > 1.e-9:
        raise RuntimeError('invalid reduced SOC eigensystem or overlap')
    e = host(e)
    shift = e-parent['energies'][:len(e)]
    if min(shift) < -1.e-8:
        raise RuntimeError('reduced SOC levels violate the variational bound')
    n = len(parent['populations'])
    # Singular values are invariant to rotations within either initial manifold.
    cosine = np.linalg.svd(host(overlap[:n, :n]), compute_uv=False)
    return e, u, overlap, shift, cosine**2


def _restrict(parent, indices, xp, vectors, dipoles):
    e, _, overlap, shift, principal = _subspace(parent, indices, xp, vectors)
    n = len(parent['populations'])
    if n >= len(e):
        raise ValueError('root cutoff leaves no final states')
    # Only initial-state rows enter absorption. A full square dipole
    # transform on every cutoff would cost three more dense products.
    rows = overlap[:, :n].conj().T @ dipoles @ overlap
    lines = dict(energies=e, dipoles=host(rows))
    rocis_soc._sticks(lines, n, parent['temperature'])
    return lines, shift, principal


def soc(parent, counts, grid_ev, *, fwhm_ev=1., complete_multiplets=True,
        device='auto', max_memory=4000):
    """Convergence of thermal absorption with the number of spin-free roots.

    Supply a result from rocis_soc.analyze or l_edge and a sequence
    of (nroots, higher, lower) triples. None for nroots keeps every
    reference-spin excitation in the parent. A zero higher or lower
    count omits that sector. Only roots retained by the parent can be
    selected. By default a cutoff expands to include its degenerate
    group. Set complete_multiplets=False to reject a split instead.

    The orbital space, SOC scale, temperature and initial count are
    fixed. The parent is the comparison, even when itself truncated.
    Level shifts use the common reference-spin CI ground in Hartree.
    Profiles are oscillator strength per eV on the same increasing
    grid. relative_l1 divides the integral of the absolute difference
    by the parent area on that grid, and is None at zero parent area.

    'auto' uses the parent backend for diagonalization and contractions.
    Spectra and returned arrays use the host. max_memory is an estimate
    in MB for the scan in addition to the already stored parent.
    """
    if not isinstance(parent, dict) or not {
            'sectors', 'hamiltonian', 'dipoles', 'vectors', 'root_energy', 'energies',
            'populations', 'temperature', 'backend', 'energy_ev', 'f_length'} <= parent.keys():
        raise ValueError('expected a ROCIS SOC parent result')
    if not isinstance(counts, (tuple, list, np.ndarray)) or np.ndim(counts) != 2 or not len(counts):
        raise ValueError('counts must contain (nroots, higher, lower) triples')
    if not isinstance(complete_multiplets, (bool, np.bool_)):
        raise ValueError('complete_multiplets must be a boolean')
    if device not in ('auto', 'cpu', 'gpu'):
        raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
    rohf_cis._positive(fwhm_ev, 'fwhm_ev')
    rohf_cis._positive(max_memory, 'max_memory')
    if np.iscomplexobj(grid_ev):
        raise ValueError('grid_ev must be real')
    grid = np.asarray(grid_ev, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError('grid_ev must be a finite increasing grid of at least two points')
    selections = [_selection(parent, x, complete_multiplets) for x in counts]
    size, n = len(parent['energies']), len(parent['populations'])
    largest = max(len(idx) for _, idx in selections)
    # Device copies, subspace diagonalization, overlap products,
    # initial rows, retained results and batched Gaussian evaluation.
    work = 16.e-6*(4*size**2+10*size*largest+6*n*size)
    work += 8.e-6*((len(counts)+4)*len(grid)+(3*n+4)*sum(len(i) for _, i in selections)
                   + 4*min(max(1 << 18, len(parent['f_length'])), len(grid)*len(parent['f_length'])))
    if work > max_memory:
        raise MemoryError(f'SOC convergence workspace estimate {work:.1f} MB exceeds max_memory')
    backend = parent['backend'] if device == 'auto' else device
    if backend == 'gpu':
        import cupy as xp
    else:
        xp = np
    vectors, dipoles = xp.asarray(parent['vectors']), xp.asarray(parent['dipoles'])
    reference = _profile(parent, grid, fwhm_ev)
    weights = np.diff(grid)*.5

    def integral(y):
        return float(weights @ (y[1:]+y[:-1]))

    area = integral(reference)
    points = []
    for requested, (retained, indices) in zip(counts, selections):
        lines, shift, principal = _restrict(parent, indices, xp, vectors, dipoles)
        profile = _profile(lines, grid, fwhm_ev)
        error = integral(abs(profile-reference))
        points.append(dict(requested=tuple(requested), retained=retained,
                           energies=lines['energies'], level_shift=shift,
                           initial_overlap=principal, populations=lines['populations'],
                           energy_ev=lines['energy_ev'], f_length=lines['f_length'],
                           f_sum=float(lines['f_length'].sum()), profile=profile,
                           area=integral(profile), l1=error, relative_l1=error/area if area else None))
    return dict(points=points, reference=reference, area=area, grid_ev=grid, fwhm_ev=fwhm_ev,
                f_sum=float(parent['f_length'].sum()), backend=backend, workspace_mb=work)


_MAPS = ('total', 'direct', 'interference')
_RIXS_KEYS = {'sectors', 'hamiltonian', 'dipoles', 'vectors', 'root_energy', 'energies',
              'populations', 'temperature', 'backend', 'intermediate', 'inelastic',
              'orbwin', 'core_hole'}


def _weights(a):
    """Trapezoidal weights on an increasing grid."""
    w = np.zeros(len(a))
    step = .5*np.diff(a)
    w[1:] += step
    w[:-1] += step
    return w


def _scalar_width(value, name):
    if np.ndim(value):
        raise ValueError(f'{name} must be a scalar, per-level widths are not supported in a scan')
    rohf_cis._positive(value, name)
    return float(value)


def _gamma(parent, value):
    """A scalar, or the core-level widths of a rule that follows each level."""
    if isinstance(value, (str, dict)):
        return rocis_rixs._level_table(parent, value)[1]
    return _scalar_width(value, 'gamma_ev')


def _sectors(parent, retained):
    """Leading spin-free roots of each retained sector, in parent order."""
    counts = dict(zip((0, 1, -1), retained))
    return {change: dict(coeff=info['coeff'][:counts[change]+int(change == 0)],
                         labels=info['labels'], multiplicity=info['multiplicity'])
            for change, info in parent['sectors'].items() if change == 0 or counts[change]}


def _scatter(parent, sectors, basis, xp, vectors, dipoles, widths, opts, holes=None,
             mix=False):
    """Partition one reduced space and evaluate its map, or record why not."""
    e, u, overlap, shift, principal = _subspace(parent, basis, xp, vectors)
    point = dict(energies=e, level_shift=shift, initial_overlap=principal)
    n = len(parent['populations'])
    sub = dict(energies=e, vectors=host(u), sectors=sectors)
    # Missing core or final states and an ambiguous or contaminated
    # partition are properties of the cutoff. Report them per point.
    try:
        sub['populations'] = rocis_soc._populations(e, n, parent['temperature'])
        rocis_rixs._partition(sub, parent['orbwin'][:2])
    except ValueError as err:
        point['excluded'] = str(err)
        return point
    p, v, f = sub['populations'], sub['intermediate'], sub['inelastic']
    if opts['elastic']:
        f = np.r_[np.arange(n), f]
    occupied = np.flatnonzero(p)
    # Transform only <f|D|v> and <v|D|i> of the reduced mixed states.
    # Neither the parent classification nor its indices are reused.
    middle = overlap[:, xp.asarray(v)]
    emit = overlap[:, xp.asarray(f)].conj().T @ (dipoles @ middle)
    absorb = middle.conj().T @ (dipoles @ overlap[:, xp.asarray(occupied)])
    column = {int(i): k for k, i in enumerate(occupied)}
    if holes is None:
        gamma = rocis_rixs._width(widths[0], e[v], 'gamma_ev')
    else:
        # The same width operator in the retained (root, M) basis.
        if basis.ndim == 1:
            rows = xp.asarray(basis)
            ops = holes[:, rows[:, None], rows]
        else:
            ops = xp.stack([basis.T @ (h @ basis) for h in holes])
        g = rocis_rixs._width_matrix(ops, u[:, xp.asarray(v)], widths[0])
        rule = rocis_rixs._hole_widths(g, e[v])
        gamma = rocis_rixs._width(rule['gamma_ev'], e[v], 'gamma_ev')
        point.update(gamma_ev=rule['gamma_ev'], width_spread_ev=rule['spread_ev'],
                     width_coupling=rule['coupling'])
    mixed = rocis_rixs._decaying(g, e[v]) if mix else None
    if mix:
        point['poles'] = rocis_rixs._pole_table(mixed)
    final = rocis_rixs._width(widths[1], e[f], 'fwhm_ev')
    maps = rocis_rixs._maps(xp, e, p, v, f, gamma, final, lambda i: absorb[:, :, column[int(i)]],
                            lambda sl: emit[:, sl], opts, mixed)
    point.update(populations=p, core_hole=sub['core_hole'], intermediate=v,
                 inelastic=sub['inelastic'], final=f, **maps)
    return point


def rixs(parent, counts, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev='natural', fwhm_ev,
         mix_widths=False, elastic=False, direct='level', polarization=None, complete_multiplets=True,
         block_size=32, device='auto', max_memory=4000):
    """Convergence of a RIXS map with the number of spin-free roots.

    Supply a result from rocis_rixs.analyze and (nroots, higher, lower)
    triples as in soc. Each point diagonalizes the retained SOC block,
    repartitions core-hole and valence levels from the reduced
    eigenvectors and recomputes the Kramers-Heisenberg map. Orbitals,
    windows, SOC scale, temperature and the initial count are fixed.

    Grid and map options follow rocis_rixs.spectrum, except that both
    axes must increase strictly. fwhm_ev must be a scalar. gamma_ev is a
    scalar, 'natural' or a mapping of core levels; a rule recomputes the
    width of every reduced level from its own core-hole character
    (rocis_rixs.core_widths) and reports it in the point. mix_widths
    solves each point with its whole width operator and adds poles. A
    point that loses all intermediate or final states, splits the
    initial manifold, or makes the core partition ambiguous is kept
    with the reason in 'excluded' and without maps.

    The parent map with the same options is the comparison. Each
    l1 entry integrates the absolute difference of total, direct or
    interference by the two-dimensional trapezoidal rule. relative_l1
    divides each by the parent total area, and is None at zero area.
    peak gives the incident and second-axis energies and the maximum
    total intensity on the grid. Map units follow docs/M3_ROCIS_RIXS.md.

    'auto' uses the parent backend. Returned arrays are on the host.
    max_memory is an estimate in MB in addition to the stored parent.
    """
    _parent_result(parent)
    _flag(complete_multiplets)
    _triples(counts)
    selections = [_selection(parent, row, complete_multiplets) for row in counts]

    def points(xp):
        for requested, (retained, indices) in zip(counts, selections):
            yield (dict(requested=tuple(requested), retained=retained),
                   _sectors(parent, retained), indices)

    return _scan(parent, points, [len(idx) for _, idx in selections], incident_ev, loss_ev,
                 emission_ev, gamma_ev, fwhm_ev, elastic, direct, polarization, block_size,
                 device, max_memory, mix_widths)


def _parent_result(parent):
    if not isinstance(parent, dict) or not _RIXS_KEYS <= parent.keys():
        raise ValueError('expected a rocis_rixs.analyze parent result')


def _flag(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('complete_multiplets must be a boolean')


def _triples(counts):
    if not isinstance(counts, (tuple, list, np.ndarray)) or np.ndim(counts) != 2 or not len(counts):
        raise ValueError('counts must contain (nroots, higher, lower) triples')


def _scan(parent, points, sizes, incident_ev, loss_ev, emission_ev, gamma_ev, fwhm_ev, elastic,
          direct, polarization, block_size, device, max_memory, mix_widths, rotated=False):
    """Evaluate the parent map and one map per reduced space.

    points(xp) yields the labels of a point, its spin-free sectors and
    its basis. sizes are the mixed dimensions, or upper bounds to them.
    """
    if device not in ('auto', 'cpu', 'gpu'):
        raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
    rohf_cis._positive(max_memory, 'max_memory')
    widths = _gamma(parent, gamma_ev), _scalar_width(fwhm_ev, 'fwhm_ev')
    rule = isinstance(gamma_ev, (str, dict))
    mix = rocis_rixs._mixing(mix_widths, rule, direct)
    opts = rocis_rixs._options(incident_ev, loss_ev, emission_ev, elastic, direct,
                               polarization, block_size)
    x, y = opts['x'], opts['y']
    for name, a in (('incident_ev', x), (opts['axis'], y)):
        if len(a) < 2 or np.any(np.diff(a) <= 0):
            raise ValueError(f'{name} must increase strictly with at least two points')
    size, n = len(parent['energies']), len(parent['populations'])
    largest = max(sizes)
    block = opts['block']
    # Device copies of the parent, reduced eigensystem, partition,
    # overlap and dipole blocks, poles, stored maps and broadening.
    work = 16.e-6*(4*size**2+7*largest**2+6*size*largest+3*n*largest
                   + largest*len(x)+18*block*largest)
    work += 8.e-6*(len(x)*len(y)*(3*len(sizes)+8)+4*block*len(x)
                   + 3*block*len(y)*(block if opts['emission'] else 1))
    if rule:
        # Parent and restricted hole operators and the width matrices.
        work += 16.e-6*(2*size**2+3*largest**2)
    if mix:
        # The pole eigensystem, its inverse and transformed dipole legs.
        work += 16.e-6*7*largest**2
    if rotated:
        # The isometry, its real spin-free factors and half-transformed operators.
        work += 8.e-6*(2*size*largest+3*size**2)+16.e-6*size*largest
    if work > max_memory:
        raise MemoryError(f'RIXS convergence workspace estimate {work:.1f} MB exceeds max_memory')
    backend, xp = rocis_rixs._module(device, parent['backend'])
    vectors, dipoles = xp.asarray(parent['vectors']), xp.asarray(parent['dipoles'])
    holes = xp.asarray(parent['hole_operators']) if rule else None
    reference = rocis_rixs.spectrum(parent, x, **{opts['axis']: y}, gamma_ev=gamma_ev,
                                    fwhm_ev=widths[1], mix_widths=mix, elastic=elastic,
                                    direct=direct, polarization=polarization, block_size=block, device=backend)
    wx, wy = _weights(x), _weights(y)
    area = float(wx @ reference['total'] @ wy)
    results = []
    for labels, sectors, basis in points(xp):
        point = dict(labels, **_scatter(parent, sectors, basis, xp, vectors, dipoles, widths,
                                        opts, holes, mix))
        if 'excluded' not in point:
            total = point['total']
            i, j = np.unravel_index(total.argmax(), total.shape)
            l1 = {k: float(wx @ abs(point[k]-reference[k]) @ wy) for k in _MAPS}
            point.update(area=float(wx @ total @ wy), l1=l1,
                         relative_l1={k: l1[k]/area if area else None for k in _MAPS},
                         peak=(float(x[i]), float(y[j]), float(total[i, j])))
        results.append(point)
    return dict(points=results, reference={k: reference[k] for k in _MAPS}, area=area,
                incident_ev=x, **{opts['axis']: y}, gamma_ev=gamma_ev if rule else widths[0],
                fwhm_ev=widths[1], reference_gamma_ev=reference['gamma_ev'],
                level_widths_ev=reference['core_widths']['level_widths_ev'] if rule else None,
                reference_poles=reference['poles'], mix_widths=mix,
                elastic=elastic, direct=direct, backend=backend, workspace_mb=work)


def _keys(spec):
    """Spatial configurations of one spin sector, in labels of the input MOs."""
    active = spec['active']
    return {(kind, *(int(active[k]) for k in mos)) for kind, mos, _ in spec['records']}


def _columns(parent, window):
    """Parent CSF columns of each spin sector inside a smaller window."""
    win = donor_windows(parent['mo_occ'], window)
    if win[:2] != tuple(parent['orbwin'][:2]):
        raise ValueError('every window must keep the core donors of the parent')
    columns = {}
    occ = parent['mo_occ']
    for change, info in parent['sectors'].items():
        if change == 1 and not np.any(occ[win[4]:win[5]+1] == 0):
            continue  # S+1 needs a virtual acceptor
        # Large limit: only the labels are used, no determinant matrix.
        spec = space(occ, win, None, change, np.inf, info.get('lower_space'))
        wanted = _keys(spec)
        # ia and isa share one spatial configuration.
        names = [('ia', *k[1:]) if k[0] == 'isa' else k for k in info['labels']]
        if not wanted <= set(names):
            raise ValueError(f'window {window} is not inside the parent window')
        col = np.array([j for j, k in enumerate(names) if k in wanted], dtype=int)
        if len(col) != spec['ncsf']:
            raise RuntimeError('inconsistent CSF count in the reduced window')
        columns[change] = col
    return win, columns


def _edge_gap(occ, energy, win):
    """Smallest orbital gap across a window edge between equal occupations."""
    _, core, lo, hi, start, stop = win
    pairs = [(lo-1, lo)] if lo-1 > core else []
    pairs += [(hi, hi+1), (stop, stop+1)]
    if start and occ[start] != 2:
        pairs.append((start-1, start))
    gaps = [abs(energy[b]-energy[a]) for a, b in pairs if b < len(occ) and occ[a] == occ[b]]
    return float(min(gaps)) if gaps else None


def _window_point(parent, win, columns, count, complete, xp):
    """Spin-free roots of a reduced window and their isometry into the parent."""
    requested = rocis._requests(*count)
    sectors, blocks, retained, roots = {}, [], {}, []
    start = 0
    for change, info in parent['sectors'].items():
        size, mult = len(info['coeff']), info['multiplicity']
        energy = xp.asarray(parent['root_energy'][start:start+size])
        start += size
        if change not in requested:
            blocks.append((size, mult, None))
            continue
        # Rows are parent roots. All of them are present, so this block
        # of columns is an exact copy of the reduced CSF basis.
        c = xp.asarray(info['coeff'])[:, xp.asarray(columns[change])]
        w, x = xp.linalg.eigh(c.T @ (energy[:, None]*c))
        w = host(w)
        n = requested[change]
        n = len(w) if n is None else int(n)+int(change == 0)
        if n > len(w):
            raise ValueError(f'only {len(w)-int(change == 0)} roots for multiplicity {mult} '
                             f'in window {win}')
        n = rocis._root_boundary(w, n, (mult-1)/2, complete)
        x = x[:, :n]
        retained[change] = n-int(change == 0)
        roots.append(w[:n])
        labels = [info['labels'][j] for j in columns[change]]
        sectors[change] = dict(coeff=host(x.T), labels=labels, multiplicity=mult)
        blocks.append((size, mult, c @ x))
    basis = xp.zeros((sum(a*m for a, m, _ in blocks),
                      sum(m*b.shape[1] for _, m, b in blocks if b is not None)))
    i = j = 0
    for size, mult, b in blocks:
        if b is not None:
            for m in range(mult):
                basis[i+m:i+size*mult:mult, j+m:j+b.shape[1]*mult:mult] = b
            j += b.shape[1]*mult
        i += size*mult
    roots = np.concatenate(roots)
    point = dict(window=win, edge_gap=_edge_gap(parent['mo_occ'], parent['mo_energy'], win),
                 retained=tuple(retained.get(k, 0) for k in (0, 1, -1)),
                 ground_shift=float(roots[0]), root_energy=roots-roots[0])
    return point, sectors, basis


def rixs_windows(parent, windows, incident_ev, loss_ev=None, *, counts=None, emission_ev=None,
                 gamma_ev='natural', fwhm_ev, mix_widths=False, elastic=False, direct='level',
                 polarization=None, complete_multiplets=True, block_size=32, device='auto',
                 max_memory=4000):
    """Convergence of a RIXS map with the second-donor and acceptor windows.

    Supply a rocis_rixs.analyze result for the largest window that
    retains every root of each spin sector, and six-index windows inside
    it with the same core donors. A smaller window selects a subset of
    the parent CSFs in the same orbitals. Each point projects the parent
    Hamiltonian, SOC, dipole and core-hole operators onto that subset,
    diagonalizes the spin-free blocks and then the SOC problem. This
    equals a separate rocis_rixs.analyze call on the same SCF orbitals,
    without new integrals. Core PNO parents are rejected because their
    virtuals depend on the window.

    counts optionally limits the spin-free roots, as one (nroots,
    higher, lower) triple for all windows or one per window. None keeps
    all roots of the parent sectors. Grids, widths, exclusions and
    differences from the parent follow rixs, and so does mix_widths. Each point adds its window,
    edge_gap, the smallest orbital energy difference (Hartree) between
    neighbours of equal occupation on the two sides of a window edge, its
    spin-free root_energy relative to its own CI ground state and the
    rise ground_shift of that state above the parent CI ground state,
    in Hartree. A vanishing edge_gap means that the window splits
    degenerate orbitals and its map depends on their arbitrary rotation.
    """
    _parent_result(parent)
    _flag(complete_multiplets)
    if not {'mo_occ', 'mo_energy'} <= parent.keys():
        raise ValueError('expected a rocis_rixs.analyze parent result')
    if 'pno' in parent:
        raise NotImplementedError('window scans need canonical virtual orbitals, not core PNOs')
    if any(np.shape(info['coeff'])[0] != np.shape(info['coeff'])[1]
           for info in parent['sectors'].values()):
        raise ValueError('window scans need a parent that retains all roots of each sector')
    if not isinstance(windows, (tuple, list, np.ndarray)) or np.ndim(windows) != 2 or not len(windows):
        raise ValueError('windows must contain six-index RIXS windows')
    if isinstance(counts, tuple) and len(counts) == 3 and all(np.ndim(c) == 0 for c in counts):
        counts = [counts]*len(windows)
    elif counts is not None:
        _triples(counts)
        if len(counts) != len(windows):
            raise ValueError('give one root cutoff, or one for each window')
    selections = [_columns(parent, w) for w in windows]
    if counts is None:
        counts = [(None, *(len(col.get(k, ())) for k in (1, -1))) for _, col in selections]
    for row in counts:
        if rocis._requests(*row).keys()-parent['sectors'].keys():
            raise ValueError('requested spin sector is absent from the parent calculation')
    sizes = [sum(parent['sectors'][k]['multiplicity']*len(c) for k, c in col.items())
             for _, col in selections]

    def points(xp):
        for (win, col), count in zip(selections, counts):
            point, sectors, basis = _window_point(parent, win, col, count, complete_multiplets, xp)
            yield dict(point, requested=tuple(count)), sectors, basis

    return _scan(parent, points, sizes, incident_ev, loss_ev, emission_ev, gamma_ev, fwhm_ev,
                 elastic, direct, polarization, block_size, device, max_memory, mix_widths,
                 rotated=True)
