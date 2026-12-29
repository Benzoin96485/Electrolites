"""Electric dipole and quadrupole Kramers-Heisenberg amplitudes for CAS/RAS."""
from itertools import product

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from . import rocis_rixs as kh
from ._cas_xray_electric import transverse
from ._population import array_module, host


def _ranks(operators):
    choices = {'E1': (0,), 'E2': (1,), 'E1+E2': (0, 1)}
    if isinstance(operators, str):
        operators = (operators, operators)
    if (not isinstance(operators, (tuple, list)) or len(operators) != 2
            or not all(isinstance(k, str) and k in choices for k in operators)):
        raise ValueError('operators must specify E1, E2 or E1+E2 for the two photon legs')
    return tuple(choices[k] for k in operators)


def _five(q):
    """Traceless symmetric part in an orthonormal basis, Cartesian axes first."""
    xp = array_module(q)
    return xp.stack(((q[0, 0]-q[1, 1])/np.sqrt(2.),
                     (2*q[2, 2]-q[0, 0]-q[1, 1])/np.sqrt(6.),
                     (q[0, 1]+q[1, 0])/np.sqrt(2.),
                     (q[0, 2]+q[2, 0])/np.sqrt(2.),
                     (q[1, 2]+q[2, 1])/np.sqrt(2.)))


def _rotations():
    """Normalized Haar rule for products of up to eight rotation elements."""
    z, w = np.polynomial.legendre.leggauss(5)
    s = np.sqrt(1-z*z)
    a = (2*np.pi/9)*np.arange(9)
    zeros = np.zeros_like(a)
    rz = np.array([[np.cos(a), -np.sin(a), zeros],
                   [np.sin(a), np.cos(a), zeros],
                   [zeros, zeros, zeros+1]]).transpose(2, 0, 1)
    ry = np.array([[z, 0*z, s], [0*z, 0*z+1, 0*z], [-s, 0*z, z]]).transpose(2, 0, 1)
    r = rz[:, None, None] @ ry[:, None] @ rz
    return r.reshape(-1, 3, 3), np.tile(np.repeat(w, 9), 9)/162


def _modes(ranks, beam, rotations):
    n, pol = beam
    e = pol @ rotations
    modes = {}
    if 0 in ranks:
        modes[0] = e
    if 1 in ranks:
        q = e[..., :, None]*(n @ rotations)[:, None, None, :]
        modes[1] = _five(q.transpose(2, 3, 0, 1)).transpose(1, 2, 0)
    return modes


def _geometry(xp, ranks, directions, polarization, powder):
    """Project each leg or form the orientation-averaged photon tensor metric."""
    if not isinstance(powder, (bool, np.bool_)):
        raise ValueError('powder must be a boolean')
    pairs = tuple(product(*ranks))
    if directions is None:
        if polarization is not None or powder:
            raise ValueError('directions are required for polarized E2 or powder scattering')
        # The two independent angular integrals each diagonalize photon rank.
        # Per leg the E2 mean square is ||Q^0||^2/10 and E1 is ||D||^2/3.
        scales = ({0: 1., 1: np.sqrt(.3)},)*2
        return scales, {(k, k): None for k in pairs}, 8*np.pi/9

    if polarization is None:
        polarization = (None, None)
    try:
        ni, no = directions
        ei, eo = polarization
    except (ValueError, TypeError) as error:
        raise ValueError('give one direction and polarization per photon leg') from error
    incoming, outgoing = transverse(ni, ei), transverse(no, eo)
    scale = 1./len(incoming[1])  # incident average, outgoing sum
    if powder:
        rot, w = _rotations()
    else:
        rot = np.eye(3)[None]
    a, b = _modes(ranks[0], incoming, rot), _modes(ranks[1], outgoing, rot)
    if not powder:
        # In a fixed frame we can project before forming the outer product.
        proj = ({k: xp.asarray(t[0]) for k, t in a.items()},
                {k: xp.asarray(t[0].conj()) for k, t in b.items()})
        return proj, {(k, t): None for i, k in enumerate(pairs) for t in pairs[i:]}, scale

    # Integrate only the geometry. Each column is a photon tensor component,
    # each row one simultaneous rotation and one pair of analyzer channels.
    basis = {}
    for i, j in pairs:
        g = np.einsum('rfa,rib->rfiab', b[j].conj(), a[i])
        basis[i, j] = (np.sqrt(w)[:, None, None, None, None]*g).reshape(-1, np.prod(g.shape[-2:]))
    metric = {(k, t): xp.asarray(basis[k].conj().T @ basis[t])
              for i, k in enumerate(pairs) for t in pairs[i:]}
    return (None, None), metric, scale


def _leg(xp, result, idx, ranks, projection, sign, transform):
    # The per-grid photon frequencies are multiplied in after broadening.
    vertices = {}
    for k in ranks:
        if k == 0:
            t = xp.asarray(result['dipoles'][(slice(None), *idx)])
        else:
            t = sign*.5j*ALPHA*_five(xp.asarray(result['quadrupoles'][(slice(None),)*2+idx]))
        if projection is not None:
            proj = projection[k]
            if np.isscalar(proj):
                t = proj*t
            else:
                t = (proj @ t.reshape(t.shape[0], -1)).reshape(len(proj), *t.shape[1:])
        vertices[k] = t if transform is None else t @ transform
    return vertices


def _products(xp, a, b, count, buckets):
    terms = (b[:, None]*a[None, :, None]).reshape(-1, *b.shape[1:])
    if not buckets:
        return terms
    sums = xp.empty((*terms.shape[:-1], count), dtype=terms.dtype)
    for target, src in buckets:
        sums[..., target] = terms[..., src].sum(axis=-1)
    return sums


def _inner(a, b, metric):
    if metric is not None:
        b = (metric @ b.reshape(b.shape[0], -1)).reshape(a.shape)
    return (a.conj()*b).real.sum(axis=0)


def _strength(xp, a, b, prop, incident, metric, buckets, powers):
    terms = {(i, j): _products(xp, x, y, len(prop), buckets)
             for i, x in a.items() for j, y in b.items()}
    amps = {k: t @ prop for k, t in terms.items()}
    intensities = abs(prop)**2
    shape = next(iter(amps.values())).shape[1:]
    lines = [xp.zeros(shape) for _ in range(2*len(powers))]
    for (k, t), g in metric.items():
        factor = (1. if k == t else 2.) * incident**(k[0]+t[0])
        idx = 2*powers.index(k[1]+t[1])
        lines[idx] += factor*_inner(amps[k], amps[t], g)
        lines[idx+1] += factor*(_inner(terms[k], terms[t], g) @ intensities)
    return lines


def _maps(xp, result, f, gamma, widths, opts, mixed, ranks, geometry):
    proj, metric, scale = geometry
    e, p, v = result['energies'], result['populations'], result['intermediate']
    starts, sizes = kh._groups(e[v]) if mixed is None else (mixed['starts'], mixed['sizes'])
    poles, buckets = kh._poles(xp, starts, sizes, opts['direct'])
    incident, second = (xp.asarray(opts[k]/HARTREE2EV) for k in ('x', 'y'))
    emission, block = opts['emission'], opts['block']
    if mixed is None:
        left = right = None
        z = xp.asarray(e[v[poles]]-.5j*gamma[poles])
    else:
        z = xp.asarray(mixed['z'][poles])
        left, right = xp.asarray(mixed['left'].T), xp.asarray(mixed['right'])

    # Separate powers 0, 1, 2 of the outgoing frequency. The photon
    # frequency varies over a broadened line, even for a single final state.
    powers = sorted({k[1]+t[1] for k, t in metric})
    out = [xp.zeros((len(incident), len(second))) for _ in range(2*len(powers))]
    for i in np.flatnonzero(p):
        a = _leg(xp, result, (v, i), ranks[0], proj[0], 1, left)
        prop = np.sqrt(p[i])/(z[:, None]-e[i]-incident)
        for j in range(0, len(f), block):
            sl = slice(j, j+block)
            b = _leg(xp, result, (f[sl, None], v), ranks[1], proj[1], -1, right)
            lines = _strength(xp, a, b, prop, incident, metric, buckets, powers)
            kh._broaden(out, lines, incident, second, xp.asarray(e[f[sl]]-e[i]),
                        xp.asarray(widths[sl]), emission, block)
    scattered = second if emission else xp.maximum(incident[:, None]-second, 0.)
    factor = scale*ALPHA**4*incident[:, None]*scattered**3
    total, direct = (host(factor*sum(a*scattered**i for i, a in zip(powers, out[j::2])))
                     for j in range(2))
    if not np.isfinite(total).all() or not np.isfinite(direct).all():
        raise FloatingPointError('nonfinite RIXS intensity')
    return dict(total=total, direct=direct, interference=total-direct)


def spectrum(result, incident_ev, loss_ev, *, operators, directions, powder, emission_ev=None,
             gamma_ev='natural', fwhm_ev, mix_widths=False, elastic=False, direct='level',
             polarization=None, block_size=32, device='auto'):
    ranks = _ranks(operators)
    if 1 in ranks[0]+ranks[1] and 'quadrupoles' not in result:
        raise ValueError('E2 scattering requires couple(..., quadrupole=True)')
    opts = kh._options(incident_ev, loss_ev, emission_ev, elastic, direct, None, block_size)
    e, p = result['energies'], result['populations']
    v, f = result['intermediate'], result['inelastic']
    if elastic:
        f = np.r_[np.arange(len(p)), f]
    by_level = isinstance(gamma_ev, (str, dict))
    mix = kh._mixing(mix_widths, by_level, direct)
    rule, g = kh._core_rule(result, gamma_ev) if by_level else (None, None)
    gamma = kh._width(gamma_ev if rule is None else rule['gamma_ev'], e[v], 'gamma_ev')
    widths = kh._width(fwhm_ev, e[f], 'fwhm_ev')
    device, xp = kh._module(device, result['backend'])
    mixed = kh._decaying(g, e[v]) if mix else None
    geometry = _geometry(xp, ranks, directions, polarization, powder)
    maps = _maps(xp, result, f, gamma, widths, opts, mixed, ranks, geometry)
    return dict(incident_ev=opts['x'], **{opts['axis']: opts['y']}, final=f,
                intermediate=v, **maps, backend=device, gamma_ev=gamma*HARTREE2EV,
                core_widths=rule, poles=kh._pole_table(mixed) if mix else None,
                operators=operators, powder=powder, directions=directions,
                polarization=polarization, origin=result.get('origin'))
