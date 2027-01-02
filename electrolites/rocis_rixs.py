"""Near-resonant electric dipole RIXS from a common high-spin ROCIS basis."""
from functools import partial
from numbers import Real

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV
from scipy.sparse.csgraph import connected_components

from . import _core_levels, rocis_soc, rohf_cis
from ._population import host
from ._rocis_space import donor_windows

__all__ = ['analyze', 'core_widths', 'spectrum']

_DEGENERATE = 1.e-10  # Hartree, as in the initial population calculation
_MAX_CONDITION = 1.e5  # squared times machine precision, about 2e-6 of the map


def _groups(e):
    starts = np.r_[0, 1+np.flatnonzero(np.diff(e) > _DEGENERATE)]
    return starts, np.diff(np.r_[starts, len(e)])


def _partition(result, core):
    """Project the one-core-hole CSFs into each mixed eigenspace."""
    vectors = result['vectors']
    # Each configuration can have at most one hole in the closed set.
    # Within each spin block the scalar projector is diagonal in M.
    projected = np.zeros_like(vectors)
    offset = 0
    for sector in result['sectors'].values():
        coeff = sector['coeff']
        mask = [any(core[0] <= k <= core[1] for k in label[1::2])
                for label in sector['labels']]
        rows = coeff[:, mask]
        op = rows @ rows.T
        m = sector['multiplicity']
        stop = offset+m*len(coeff)
        for j in range(m):
            sl = slice(offset+j, stop, m)
            projected[sl] = op @ vectors[sl]
        offset = stop
    _classify(result, projected)


def _classify(result, projected, tol=1.e-8):
    """Select intermediate and final levels from the core-hole operator times vectors."""
    e, vectors = result['energies'], result['vectors']
    n = len(result['populations'])
    holes = np.sum(vectors.conj()*projected, axis=0).real
    if (not np.isfinite(holes).all() or holes.min() < -1.e-8 or holes.max() > 1.+tol):
        raise RuntimeError('invalid core-hole populations')
    # A rotation of an exactly degenerate group must not change the
    # partition. Check its extremal possible weights before assigning it.
    for first, size in zip(*_groups(e)):
        sl = slice(first, first+size)
        w = (holes[sl] if size == 1 else
             np.linalg.eigvalsh(vectors[:, sl].conj().T @ projected[:, sl]))
        if w[0] <= .5+1.e-10 and w[-1] >= .5-1.e-10:
            raise ValueError('ambiguous core character in a level, check donor windows')
    middle = np.flatnonzero(holes > .5)
    final = np.flatnonzero(holes[n:] < .5)+n
    if not len(middle) or not len(final):
        raise ValueError('need both intermediate and final states, check nroots and orbwin')
    if middle[0] < n:
        raise ValueError('initial manifold contains a core excitation')
    result.update(core_hole=holes, intermediate=middle, inelastic=final)


def analyze(mf, orbwin, nroots=None, *, soc_scale=0., **options):
    """Solve joint ROCIS for (core_lo, core_hi, donor_lo, donor_hi, start, stop).

    Bounds are inclusive and zero-based. The first donors must be closed
    and the second occupied. The common acceptor range may contain SOMOs.
    nroots counts excited roots of the reference spin. Include enough to
    reach the core band. Set soc_scale=1 for full SOC. Other options follow
    rocis_soc.analyze including dftcis and pno, except resolve_core.
    Both windows share the same virtual space. The absorption result
    gains core_hole weights and intermediate and inelastic level indices.
    core_level names the element and (n, l) of the core window, or holds
    the reason it has none. For an s shell or complete p shells it also
    stores hole_operators and level_holes, the hole count of each mixed
    level in each core level (L2 then L3 for 2p), used by core_widths.
    With SOC the j levels come from the core spinors. With soc_scale=0
    each p hole is shared statistically, one third j=1/2.
    """
    if not mf.converged:
        raise ValueError('converge the ROHF or ROKS reference first')
    result = _joint(mf, orbwin, partial(rocis_soc.analyze, mf, nroots), soc_scale, options)
    result['mo_energy'] = host(mf.mo_energy)
    return result


def _joint(ref, orbwin, solve, soc_scale, options):
    """Solve both donor windows with solve(orbwin=...) and assign the levels.

    ref has mol, mo_coeff and mo_occ. solve is rocis_soc.analyze or a function
    with the same options and results.
    """
    occ = host(ref.mo_occ)
    win = donor_windows(occ, orbwin)
    for key in ('resolve_core', 'core_shell'):
        if key in options:
            raise ValueError(f'{key} is set by the RIXS core window')
    try:
        shell = _core_levels.identify(ref, *win[:2])
    except ValueError as err:
        shell = dict(error=str(err))
    core = None if 'error' in shell else (win[1]-win[0]+1, shell['l'])
    result = solve(orbwin=win, soc_scale=soc_scale, core_shell=core, **options)
    _partition(result, win[:2])
    if core is not None:
        v = result['vectors']
        holes = np.einsum('ij,kij->kj', v.conj(), result['hole_operators'] @ v).real
        if core[1]:
            holes[1] -= holes[0]
        if abs(holes.sum(axis=0)-result['core_hole']).max() > 1.e-8 or holes.min() < -1.e-8:
            raise RuntimeError('inconsistent core-level hole counts')
        result['level_holes'] = holes
    result.update(orbwin=win, core_level=shell, mo_occ=occ.astype(int))
    return result


def _grid(values, name, positive=False):
    a = host(values)
    if (a.ndim != 1 or not a.size or a.dtype.kind not in 'iuf' or
            not np.isfinite(a).all() or (positive and a.min() <= 0)):
        raise ValueError(f'invalid {name} energy grid')
    return a.astype(float)


def _width(values, energies, name):
    a = host(values)
    if (a.shape not in ((), energies.shape) or a.dtype.kind not in 'iuf'
            or not np.isfinite(a).all() or a.min() <= 0):
        raise ValueError(f'{name} must be a positive scalar or one width per selected level')
    w = np.broadcast_to(a, energies.shape)/HARTREE2EV
    if np.any((np.diff(energies) <= _DEGENERATE) & (np.diff(w) != 0)):
        raise ValueError(f'{name} must be constant within degenerate levels')
    return w


def _level_table(result, gamma_ev):
    """Names and widths (eV) of the core levels for a width rule."""
    shell = result.get('core_level')
    if not isinstance(shell, dict):
        raise ValueError('core-hole widths need a rocis_rixs.analyze result')
    if 'error' in shell:
        raise ValueError(f"no core-level width rule: {shell['error']}")
    if 'hole_operators' not in result:
        raise ValueError('core-hole widths need a rocis_rixs.analyze result')
    names = shell['levels']
    if isinstance(gamma_ev, str):
        if gamma_ev != 'natural':
            raise ValueError("gamma_ev must be 'natural', a mapping of levels, or numbers")
        widths = [_core_levels.natural_width(shell['atomic_number'], k) for k in names]
    else:
        if set(gamma_ev) != set(names):
            raise ValueError(f'gamma_ev must give exactly the levels {names}')
        widths = [gamma_ev[k] for k in names]
        if any(not isinstance(w, Real) or isinstance(w, bool) or not np.isfinite(w) or w <= 0
               for w in widths):
            raise ValueError('core-level widths must be positive and finite')
    return names, np.asarray(widths, dtype=float)


def _width_matrix(ops, vectors, widths):
    """The width operator sum_j width_j n_j (eV) between mixed levels."""
    op = widths[0]*ops[0] if len(ops) == 1 else widths[0]*ops[0]+widths[1]*(ops[1]-ops[0])
    return host(vectors.conj().T @ (op @ vectors))


def _hole_widths(g, e):
    """FWHM (eV) of each level as the diagonal of the width matrix g.

    Exactly degenerate levels share the mean, which is invariant to their
    rotation. spread_ev is the largest eigenvalue range of the width
    operator within one such level. coupling is the largest off-diagonal
    half width over the level spacing, a check on the diagonal form.
    """
    gamma = np.empty(len(e))
    group = np.empty(len(e), dtype=int)
    spread = 0.
    for k, (first, size) in enumerate(zip(*_groups(e))):
        block = g[first:first+size, first:first+size]
        gamma[first:first+size] = np.trace(block).real/size
        group[first:first+size] = k
        if size > 1:
            w = np.linalg.eigvalsh(block)
            spread = max(spread, float(w[-1]-w[0]))
    if not np.isfinite(gamma).all() or gamma.min() <= 0:
        raise ValueError('nonpositive core-hole width, check the core window')
    other = group[:, None] != group[None, :]
    gap = abs(e[:, None]-e[None, :])*HARTREE2EV
    coupling = float((.5*abs(g)[other]/gap[other]).max()) if other.any() else 0.
    return dict(gamma_ev=gamma, spread_ev=spread, coupling=coupling)


def _decaying(g, e):
    """Poles of diag(e)-i g/2 for energies e (Hartree) and a width matrix g (eV).

    The matrix is not normal, so its right vectors and the inverse of
    them give the two dipole legs. Poles closer than _DEGENERATE in the
    complex plane form one group of adjacent columns with orthonormal
    right vectors. condition is the largest product of right and left
    vector norms. It is one without mixing and diverges where two poles
    and their vectors coalesce.
    """
    shift = e.mean()
    g = .5*(g+g.conj().T)
    z, right = np.linalg.eig(np.diag(e-shift)-.5j*g/HARTREE2EV)
    # Cluster in the complex plane. Equal positions may have distinct widths.
    order = np.lexsort((z.imag, z.real))
    z, right = z[order], right[:, order]
    count, label = connected_components(abs(z[:, None]-z) <= _DEGENERATE, directed=False)
    order = np.argsort(label, kind='stable')
    z, right = z[order], right[:, order]
    sizes = np.bincount(label, minlength=count)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    for first, size in zip(starts, sizes):
        if size > 1:
            sl = slice(first, first+size)
            right[:, sl] = np.linalg.qr(right[:, sl])[0]
            z[sl] = z[sl].mean()
    left = np.linalg.inv(right)
    condition = float((np.linalg.norm(right, axis=0)*np.linalg.norm(left, axis=1)).max())
    if not np.isfinite(condition) or condition > _MAX_CONDITION:
        raise FloatingPointError('nearly coalescing core-hole poles, use mix_widths=False or '
                                 'slightly different widths')
    if z.imag.max() >= 0:
        raise ValueError('nonpositive core-hole width, check the core window')
    return dict(z=z+shift, right=right, left=left, starts=starts, sizes=sizes,
                condition=condition)


def _pole_table(poles):
    """Host summary of _decaying in eV."""
    return dict(energy_ev=poles['z'].real*HARTREE2EV, fwhm_ev=-2*poles['z'].imag*HARTREE2EV,
                condition=poles['condition'])


def _mixing(value, rule, direct):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('mix_widths must be a boolean')
    if value and not rule:
        raise ValueError("mix_widths needs core-level widths, gamma_ev='natural' or a mapping")
    if value and direct == 'state':
        raise ValueError("mix_widths needs direct='level'")
    return bool(value)


def core_widths(result, gamma_ev='natural'):
    """Intermediate-level FWHM (eV) from the core-hole character of each level.

    Each level V gets sum_j width_j <V|n_j|V>, where n_j counts holes in
    core level j (the j=1/2 and j=3/2 spinors of a p shell). The widths
    do not depend on the plotting grid. 'natural' takes the recommended
    atomic widths of Campbell and Papp, At. Data Nucl. Data Tables 77, 1
    (2001), Table IIA (Z=10-92). A mapping such as {'L2': 1., 'L3': .5}
    gives phenomenological level widths in eV. Return the per-level
    widths with the level names and the diagnostics of _hole_widths.
    """
    return _core_rule(result, gamma_ev)[0]


def _core_rule(result, gamma_ev):
    names, widths = _level_table(result, gamma_ev)
    v = result['intermediate']
    g = _width_matrix(result['hole_operators'], result['vectors'][:, v], widths)
    out = _hole_widths(g, result['energies'][v])
    return dict(out, levels=names, level_widths_ev=dict(zip(names, widths.tolist()))), g


def _polarization(value):
    if value is None:
        return None
    a = host(value)
    if (a.shape != (2, 3) or a.dtype.kind not in 'iufc' or not np.isfinite(a).all()
            or not np.allclose(np.linalg.norm(a, axis=1), 1., rtol=0., atol=1.e-9)):
        raise ValueError('polarization requires incoming and outgoing unit three-vectors')
    return a.astype(complex)


def _poles(xp, starts, sizes, direct):
    """Prepare gather indices for groups of degenerate intermediate levels."""
    if direct == 'state' or sizes.max() == 1:
        return np.arange(sizes.sum()), []
    buckets = []
    for count in np.unique(sizes):
        indices = np.flatnonzero(sizes == count)
        src = starts[indices, None]+np.arange(count)
        buckets.append((xp.asarray(indices), xp.asarray(src)))
    return starts, buckets


def _products(xp, absorb, emit, pol, count, buckets):
    # <F|D_r|V><V|D_l|I>, with the scattered polarization conjugated.
    if pol is None:
        a = (emit[:, None]*absorb[None, :, None]).reshape(9, *emit.shape[1:])
    else:
        a = ((pol[1].conj() @ emit.transpose(1, 0, 2))*(pol[0] @ absorb))[None]
    if not buckets:
        return a
    sums = xp.empty((*a.shape[:-1], count), dtype=a.dtype)
    for target, src in buckets:
        sums[..., target] = a[..., src].sum(axis=-1)
    return sums


def _strength(terms, propagator):
    # (Cartesian pairs, final levels, poles) @ (poles, incident grid).
    # Square after summing all poles for total and before for direct.
    total = (abs(terms @ propagator)**2).sum(axis=0)
    direct = (abs(terms)**2).sum(axis=0) @ (abs(propagator)**2)
    return total, direct


def _broaden(out, lines, incident, y, loss, widths, emission, block):
    if not emission:
        profile = widths[:, None]/((loss[:, None]-y)**2+(.5*widths[:, None])**2)
        for target, strength in zip(out, lines):
            target += strength.T @ profile
        return
    # With an emission grid, the loss changes in each incident row.
    for j in range(0, len(incident), block):
        sl = slice(j, j+block)
        delta = loss[:, None, None]-incident[None, sl, None]+y
        w = widths[:, None, None]
        profile = w/(delta**2+(.5*w)**2)
        for target, strength in zip(out, lines):
            target[sl] += (strength[:, sl, None]*profile).sum(axis=0)


def _options(incident_ev, loss_ev, emission_ev, elastic, direct, polarization, block_size):
    """Validate the grid and options that do not depend on the states."""
    if (loss_ev is None) == (emission_ev is None):
        raise ValueError('specify exactly one of loss_ev and emission_ev')
    if not isinstance(elastic, (bool, np.bool_)):
        raise ValueError('elastic must be a boolean')
    if not isinstance(direct, str) or direct not in ('level', 'state'):
        raise ValueError("direct must be 'level' or 'state'")
    rohf_cis._positive(block_size, 'block_size', True)
    pol = _polarization(polarization)
    emission = loss_ev is None
    axis = 'emission_ev' if emission else 'loss_ev'
    return dict(x=_grid(incident_ev, 'incident', True),
                y=_grid(emission_ev if emission else loss_ev, axis, emission),
                axis=axis, emission=emission, elastic=elastic, direct=direct,
                pol=pol, block=block_size)


def _module(device, backend):
    if device == 'auto':
        device = backend
    if device == 'gpu':
        import cupy as xp
    elif device == 'cpu':
        xp = np
    else:
        raise ValueError('device must be auto, cpu or gpu')
    return device, xp


def _maps(xp, e, p, v, f, gamma, widths, absorb, emit, opts, mixed=None):
    """Accumulate the total and direct maps over populated initial levels.

    absorb(i) returns <v|D|i> with shape (3, V) and emit(sl) returns
    <f|D|v> with shape (3, F, V) for the final positions sl. Either may
    be on the host or the device. Widths are in Hartree. mixed takes
    the poles of _decaying instead of the levels v and widths gamma.
    """
    starts, sizes = _groups(e[v]) if mixed is None else (mixed['starts'], mixed['sizes'])
    poles, buckets = _poles(xp, starts, sizes, opts['direct'])
    emission, block = opts['emission'], opts['block']
    incident, second = xp.asarray(opts['x']/HARTREE2EV), xp.asarray(opts['y']/HARTREE2EV)
    if mixed is None:
        z = xp.asarray(e[v[poles]]-.5j*gamma[poles])
    else:
        z, right, left = (xp.asarray(a) for a in (mixed['z'][poles], mixed['right'], mixed['left']))
    pol = None if opts['pol'] is None else xp.asarray(opts['pol'])
    out = [xp.zeros((len(incident), len(second))) for _ in range(2)]
    # Stream final states. Never form an I x F x V x grid array.
    for i in np.flatnonzero(p):
        a = xp.asarray(absorb(i))
        if mixed is not None:
            a = a @ left.T
        propagator = np.sqrt(p[i])/(z[:, None]-e[i]-incident)
        for j in range(0, len(f), block):
            sl = slice(j, j+block)
            b = xp.asarray(emit(sl))
            if mixed is not None:
                b = b @ right
            terms = _products(xp, a, b, pol, len(poles), buckets)
            lines = _strength(terms, propagator)
            _broaden(out, lines, incident, second, xp.asarray(e[f[sl]]-e[i]),
                     xp.asarray(widths[sl]), emission, block)
    scattered = second if emission else xp.maximum(incident[:, None]-second, 0.)
    factor = ALPHA**4*incident[:, None]*scattered**3
    if pol is None:
        factor *= 8*np.pi/9
    total, background = (host(a*factor) for a in out)
    if not np.isfinite(total).all() or not np.isfinite(background).all():
        raise FloatingPointError('nonfinite RIXS intensity')
    return dict(total=total, direct=background, interference=total-background)


def spectrum(result, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev='natural',
             fwhm_ev, mix_widths=False, elastic=False, direct='level', polarization=None,
             block_size=32, device='auto'):
    """Compute a resonant Kramers-Heisenberg map from analyze.

    Specify one of loss_ev or emission_ev. Widths in eV are full widths
    at half maximum, scalar or arrays in intermediate (gamma_ev) and
    selected final (fwhm_ev) order. By default each intermediate level
    takes the natural width of its core-hole character (core_widths).
    A mapping of core levels applies the same rule with other widths.
    The used widths return in gamma_ev, the rule in core_widths.
    mix_widths=True keeps the whole width operator of that rule between
    the intermediate levels. Its complex poles then replace the levels,
    in the total and in the direct term, and return in poles. gamma_ev
    keeps the diagonal widths. elastic includes the whole initial
    manifold among the final states. direct='level' sums degenerate
    amplitudes coherently within each pole. 'state' resolves individual
    eigenvectors for the direct term only. The default cross section is
    orientation averaged and integrated over outgoing polarizations and
    directions. For a fixed molecule supply (incoming, outgoing) unit
    polarization vectors, optionally complex. Maps have incident rows,
    use the atomic-unit convention in docs/M3_ROCIS_RIXS.md and return
    on the host. The backend defaults to the one used by analyze.
    """
    opts = _options(incident_ev, loss_ev, emission_ev, elastic, direct, polarization,
                    block_size)
    e, p = result['energies'], result['populations']
    v, f = result['intermediate'], result['inelastic']
    if elastic:
        f = np.r_[np.arange(len(p)), f]
    by_level = isinstance(gamma_ev, (str, dict))
    mix = _mixing(mix_widths, by_level, direct)
    rule, g = _core_rule(result, gamma_ev) if by_level else (None, None)
    gamma = _width(gamma_ev if rule is None else rule['gamma_ev'], e[v], 'gamma_ev')
    widths = _width(fwhm_ev, e[f], 'fwhm_ev')
    device, xp = _module(device, result['backend'])
    mixed = _decaying(g, e[v]) if mix else None
    d = result['dipoles']
    maps = _maps(xp, e, p, v, f, gamma, widths, lambda i: d[:, v, i],
                 lambda sl: d[:, f[sl, None], v], opts, mixed)
    return dict(incident_ev=opts['x'], **{opts['axis']: opts['y']}, final=f,
                intermediate=v, **maps, backend=device, gamma_ev=gamma*HARTREE2EV,
                core_widths=rule, poles=_pole_table(mixed) if mix else None)
