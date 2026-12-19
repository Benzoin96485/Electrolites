"""Near-resonant electric dipole RIXS from a common high-spin ROCIS basis."""
import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from . import rocis_soc, rohf_cis
from ._population import host
from ._rocis_space import donor_windows

__all__ = ['analyze', 'spectrum']

_DEGENERATE = 1.e-10  # Hartree, as in the initial population calculation


def _groups(e):
    starts = np.r_[0, 1+np.flatnonzero(np.diff(e) > _DEGENERATE)]
    return starts, np.diff(np.r_[starts, len(e)])


def _partition(result, core):
    """Project the one-core-hole CSFs into each mixed eigenspace."""
    e, vectors = result['energies'], result['vectors']
    n = len(result['populations'])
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
    holes = np.sum(vectors.conj()*projected, axis=0).real
    if (not np.isfinite(holes).all() or holes.min() < -1.e-8 or holes.max() > 1.+1.e-8):
        raise RuntimeError('invalid ROCIS core-hole populations')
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
    """
    if not mf.converged:
        raise ValueError('converge the ROHF or ROKS reference first')
    win = donor_windows(host(mf.mo_occ), orbwin)
    if 'resolve_core' in options:
        raise ValueError('resolve_core applies only to a single 2p window')
    result = rocis_soc.analyze(mf, nroots, orbwin=win, soc_scale=soc_scale, **options)
    _partition(result, win[:2])
    result['orbwin'] = win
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


def _polarization(value):
    if value is None:
        return None
    a = host(value)
    if (a.shape != (2, 3) or a.dtype.kind not in 'iufc' or not np.isfinite(a).all()
            or not np.allclose(np.linalg.norm(a, axis=1), 1., rtol=0., atol=1.e-9)):
        raise ValueError('polarization requires incoming and outgoing unit three-vectors')
    return a.astype(complex)


def _poles(xp, energies, direct):
    """Group intermediate levels by degeneracy and prepare gather indices."""
    starts, sizes = _groups(energies)
    if direct == 'state' or sizes.max() == 1:
        return np.arange(len(energies)), []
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


def _maps(xp, e, p, v, f, gamma, widths, absorb, emit, opts):
    """Accumulate the total and direct maps over populated initial levels.

    absorb(i) returns <v|D|i> with shape (3, V) and emit(sl) returns
    <f|D|v> with shape (3, F, V) for the final positions sl. Either may
    be on the host or the device. Widths are in Hartree.
    """
    poles, buckets = _poles(xp, e[v], opts['direct'])
    emission, block = opts['emission'], opts['block']
    incident, second = xp.asarray(opts['x']/HARTREE2EV), xp.asarray(opts['y']/HARTREE2EV)
    z = xp.asarray(e[v[poles]]-.5j*gamma[poles])
    pol = None if opts['pol'] is None else xp.asarray(opts['pol'])
    out = [xp.zeros((len(incident), len(second))) for _ in range(2)]
    # Stream final states. Never form an I x F x V x grid array.
    for i in np.flatnonzero(p):
        a = xp.asarray(absorb(i))
        propagator = np.sqrt(p[i])/(z[:, None]-e[i]-incident)
        for j in range(0, len(f), block):
            sl = slice(j, j+block)
            terms = _products(xp, a, xp.asarray(emit(sl)), pol, len(poles), buckets)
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


def spectrum(result, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev, fwhm_ev,
             elastic=False, direct='level', polarization=None, block_size=32, device='auto'):
    """Compute a resonant Kramers-Heisenberg map from analyze.

    Specify one of loss_ev or emission_ev. Widths in eV are full widths
    at half maximum, scalar or arrays in intermediate (gamma_ev) and
    selected final (fwhm_ev) order. elastic includes the whole initial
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
    gamma = _width(gamma_ev, e[v], 'gamma_ev')
    widths = _width(fwhm_ev, e[f], 'fwhm_ev')
    device, xp = _module(device, result['backend'])
    d = result['dipoles']
    maps = _maps(xp, e, p, v, f, gamma, widths, lambda i: d[:, v, i],
                 lambda sl: d[:, f[sl, None], v], opts)
    return dict(incident_ev=opts['x'], **{opts['axis']: opts['y']}, final=f,
                intermediate=v, **maps, backend=device)
