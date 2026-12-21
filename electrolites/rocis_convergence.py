"""Measure the effect of PNO truncation and of spin-free root cutoffs in ROCIS."""
from dataclasses import replace

import numpy as np

from . import rocis, rocis_rixs, rocis_soc, rohf_cis
from ._population import array_module, host
from ._rocis_matrix import transition_densities
from .ecd import gauge_origin

__all__ = ['analyze', 'soc', 'rixs']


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


def _subspace(parent, indices, xp, vectors):
    # Restrict the Hamiltonian *before* spin mixing. The columns of
    # overlap express the new SOC eigenvectors in the parent's mixed
    # basis, which is also the basis of the saved dipole operators.
    sub = xp.asarray(parent['hamiltonian'][np.ix_(indices, indices)])
    e, u = xp.linalg.eigh(sub)
    overlap = vectors[xp.asarray(indices)].conj().T @ u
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


def _scatter(parent, retained, indices, xp, vectors, dipoles, widths, opts, holes=None):
    """Partition one reduced space and evaluate its map, or record why not."""
    e, u, overlap, shift, principal = _subspace(parent, indices, xp, vectors)
    point = dict(retained=retained, energies=e, level_shift=shift, initial_overlap=principal)
    n = len(parent['populations'])
    sub = dict(energies=e, vectors=host(u), sectors=_sectors(parent, retained))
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
        rows = xp.asarray(indices)
        rule = rocis_rixs._hole_widths(holes[:, rows[:, None], rows], u[:, xp.asarray(v)], e[v],
                                       widths[0])
        gamma = rocis_rixs._width(rule['gamma_ev'], e[v], 'gamma_ev')
        point.update(gamma_ev=rule['gamma_ev'], width_spread_ev=rule['spread_ev'],
                     width_coupling=rule['coupling'])
    final = rocis_rixs._width(widths[1], e[f], 'fwhm_ev')
    maps = rocis_rixs._maps(xp, e, p, v, f, gamma, final, lambda i: absorb[:, :, column[int(i)]],
                            lambda sl: emit[:, sl], opts)
    point.update(populations=p, core_hole=sub['core_hole'], intermediate=v,
                 inelastic=sub['inelastic'], final=f, **maps)
    return point


def rixs(parent, counts, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev='natural', fwhm_ev,
         elastic=False, direct='level', polarization=None, complete_multiplets=True,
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
    (rocis_rixs.core_widths) and reports it in the point. A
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
    if not isinstance(parent, dict) or not _RIXS_KEYS <= parent.keys():
        raise ValueError('expected a rocis_rixs.analyze parent result')
    if not isinstance(counts, (tuple, list, np.ndarray)) or np.ndim(counts) != 2 or not len(counts):
        raise ValueError('counts must contain (nroots, higher, lower) triples')
    if not isinstance(complete_multiplets, (bool, np.bool_)):
        raise ValueError('complete_multiplets must be a boolean')
    if device not in ('auto', 'cpu', 'gpu'):
        raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
    rohf_cis._positive(max_memory, 'max_memory')
    widths = _gamma(parent, gamma_ev), _scalar_width(fwhm_ev, 'fwhm_ev')
    rule = isinstance(gamma_ev, (str, dict))
    opts = rocis_rixs._options(incident_ev, loss_ev, emission_ev, elastic, direct,
                               polarization, block_size)
    x, y = opts['x'], opts['y']
    for name, a in (('incident_ev', x), (opts['axis'], y)):
        if len(a) < 2 or np.any(np.diff(a) <= 0):
            raise ValueError(f'{name} must increase strictly with at least two points')
    selections = [_selection(parent, row, complete_multiplets) for row in counts]
    size, n = len(parent['energies']), len(parent['populations'])
    largest = max(len(idx) for _, idx in selections)
    block = opts['block']
    # Device copies of the parent, reduced eigensystem, partition,
    # overlap and dipole blocks, poles, stored maps and broadening.
    work = 16.e-6*(4*size**2+7*largest**2+6*size*largest+3*n*largest
                   + largest*len(x)+18*block*largest)
    work += 8.e-6*(len(x)*len(y)*(3*len(counts)+8)+4*block*len(x)
                   + 3*block*len(y)*(block if opts['emission'] else 1))
    if rule:
        # Parent and restricted hole operators and the width matrices.
        work += 16.e-6*(2*size**2+3*largest**2)
    if work > max_memory:
        raise MemoryError(f'RIXS convergence workspace estimate {work:.1f} MB exceeds max_memory')
    backend, xp = rocis_rixs._module(device, parent['backend'])
    vectors, dipoles = xp.asarray(parent['vectors']), xp.asarray(parent['dipoles'])
    holes = xp.asarray(parent['hole_operators']) if rule else None
    reference = rocis_rixs.spectrum(parent, x, **{opts['axis']: y}, gamma_ev=gamma_ev,
                                    fwhm_ev=widths[1], elastic=elastic, direct=direct,
                                    polarization=polarization, block_size=block, device=backend)
    wx, wy = _weights(x), _weights(y)
    area = float(wx @ reference['total'] @ wy)
    points = []
    for requested, (retained, indices) in zip(counts, selections):
        point = _scatter(parent, retained, indices, xp, vectors, dipoles, widths, opts, holes)
        point['requested'] = tuple(requested)
        if 'excluded' not in point:
            total = point['total']
            i, j = np.unravel_index(total.argmax(), total.shape)
            l1 = {k: float(wx @ abs(point[k]-reference[k]) @ wy) for k in _MAPS}
            point.update(area=float(wx @ total @ wy), l1=l1,
                         relative_l1={k: l1[k]/area if area else None for k in _MAPS},
                         peak=(float(x[i]), float(y[j]), float(total[i, j])))
        points.append(point)
    return dict(points=points, reference={k: reference[k] for k in _MAPS}, area=area,
                incident_ev=x, **{opts['axis']: y}, gamma_ev=gamma_ev if rule else widths[0],
                fwhm_ev=widths[1], reference_gamma_ev=reference['gamma_ev'],
                level_widths_ev=reference['core_widths']['level_widths_ev'] if rule else None,
                elastic=elastic, direct=direct, backend=backend, workspace_mb=work)
