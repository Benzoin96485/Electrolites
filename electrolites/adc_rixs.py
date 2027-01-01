"""Resonant electric dipole scattering from matched CVS-EE and valence ADC(2).

See docs/M3_ADC_RIXS.md for the projected ISR operators, cross section
units, polarization and the finite intermediate-state approximation.
"""
import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from . import _adc_core_valence as cv
from . import _adc_esa as isr
from . import ops, rocis_rixs
from ._population import host

__all__ = ['analyze', 'amplitudes', 'spectrum']


def _core_blocks(xp, vectors, unpack, shapes, holes):
    """Keep only rows with a core hole in the first slot, including ba."""
    singles = []
    doubles = []
    for p, h in enumerate(holes):
        a = shapes[p][1]
        n = len(vectors)*len(h)
        singles.append(xp.empty((n, a)))
        doubles.append([xp.empty((n, o, a, b)) for o, b in shapes])
    for k, row in enumerate(vectors):
        u, d = unpack(row)
        for p, h in enumerate(holes):
            sl = slice(k*len(h), (k+1)*len(h))
            singles[p][sl] = u[p][h]
            for q, block in enumerate(doubles[p]):
                block[sl] = isr._block(d, p, q)[h]
    return singles, doubles


def _dipoles(matched, vectors, point):
    """Ground and valence bras contracted against the very same CVS kets.

    Only <bra|h^+ p|CVS> with h a selected occupied spin orbital can
    contribute. Project the ISR blocks onto those rows and contract the
    entire core root list in one batch. No pair-indexed AO densities.
    """
    v, c, channels, _ = matched
    xp = v.xp
    coeff, s, t = isr._reference(c.es, xp, v.restricted, vectors)
    metric = isr._doubles(t, t)
    shapes = tuple(x.shape for x in s)
    nv, nc = len(v.selected), len(c.selected)
    holes = [xp.asarray(np.flatnonzero(ch.holes)) for ch in channels]

    def unpack(row):
        return isr._unpack(xp.asarray(row), shapes, v.restricted, xp)

    y, z = _core_blocks(xp, vectors[nv:], unpack, shapes, holes)
    with c.es.mol.with_common_orig(point):
        r = xp.asarray(c.es.mol.intor_symmetric('int1e_r', comp=3))
    dip = [a[:, h].T @ r @ a for a, h in zip(coeff[:len(holes)], holes, strict=True)]

    def project(p, left=None):
        # Batches are ordered by (core root, selected hole). Ground:
        # D_oo = -Y s^T + <T|h+ i|Z>, D_ov = Y (I - T_vv/2).
        u = y[p]
        if left is None:
            oo = -u @ s[p].T
            ov = u-.5*(u @ metric[p][1])
            d = t
        else:
            # The selected holes have zero MP amplitudes. Consequently
            # remove(T,Y) and the connected triples-pair term vanish.
            x = left.single[p]
            oo = -u @ (x+.5*(left.gram[p]+x @ metric[p][1])).T
            ov = -u @ (left.cross[p][1]+x.T @ s[p])
            d = left.double
        for q, block in enumerate(z[p]):
            weight = .5 if p == q else 1.
            a = isr._block(d, p, q)
            oo -= weight*(block.reshape(len(u), -1) @ a.reshape(len(a), -1).T)
            if left is not None:
                ov += xp.einsum('Ijab,jb->Ia', block, left.single[q])
        rho = xp.concatenate((oo, ov), axis=1)
        return rho.reshape(nc, -1) @ dip[p].reshape(3, -1).T

    # Spin-adapted singlets contribute identical alpha and beta blocks.
    moments = xp.empty((len(holes), nv+1, nc, 3))
    for i in range(nv+1):
        left = None if i == 0 else isr._root(*unpack(vectors[i-1]), t, metric, xp)
        for p in range(len(holes)):
            moments[p, i] = project(p, left)
    moments = host(moments)
    if v.restricted:
        moments = np.repeat(moments, 2, axis=0)
    if not np.isfinite(moments).all():
        raise FloatingPointError('nonfinite projected ADC transition moments')
    return moments[:, 0].conj(), moments[:, 1:]


def _energies(selection):
    energy = host(selection.es.E)
    return np.repeat([energy[list(group)].mean() for group in selection.groups],
                     list(map(len, selection.groups)))


def analyze(valence, core, *, valence_indices=None, core_indices=None, origin='mass',
            degeneracy_tol=1.e-8):
    """Build signed dipoles for ground -> core -> valence or elastic scattering.

    Pass matching valence EE-ADC(2) and adc_ops.core_states solvers.
    Each selection counts excited roots from zero in its own solve. Select
    complete groups within degeneracy_tol (hartree). Groups have common
    mean energies and retain their full vector spaces. Individual matrix
    elements in a repeated eigenspace depend on the chosen basis.

    The host arrays absorption[c, xyz] and emission[v, c, xyz] are in
    the +r convention of adc_ops. Each spin_* array adds a leading
    alpha/beta axis. The energy vectors in hartree follow the selected
    root order, with members of each degenerate group kept together.
    """
    matched = cv.data(valence, core, valence_indices, core_indices, True, degeneracy_tol)
    v, c = matched[:2]
    ve, ce = _energies(v), _energies(c)
    if ce.min() <= ve.max()+1.e-8:
        raise ValueError('all selected CVS energies must exceed valence energies by >1e-8 Eh')
    point = ops._origin(v.es.mol, origin, False, False, 110)
    a, b = _dipoles(matched, cv.vectors(valence, core, matched), point)
    return dict(method='CVS-EE/EE-ADC(2)', backend='cpu' if v.xp is np else 'gpu',
                restricted=v.restricted, origin=point, core_orbitals=core.core_orbitals,
                include_double_core=core.include_double_core,
                core_groups=c.groups, valence_groups=v.groups,
                core_indices=np.array(c.selected), valence_indices=np.array(v.selected),
                core_energy=ce, valence_energy=ve,
                spin_absorption=a, absorption=a.sum(axis=0),
                spin_emission=b, emission=b.sum(axis=0))


def _levels(result, name):
    groups = result[name+'_groups']
    indices = result[name+'_indices']
    energy = rocis_rixs._grid(result[name+'_energy'], name, True)
    if (not groups or not all(groups) or len(set(indices)) != len(energy)
            or not np.array_equal([i for g in groups for i in g], indices)):
        raise ValueError(f'invalid {name} groups')
    sizes = np.array(list(map(len, groups)))
    starts = np.cumsum(sizes)-sizes
    if (not np.array_equal(energy, np.repeat(energy[starts], sizes))
            or len(np.unique(energy)) != len(groups)):
        raise ValueError(f'inconsistent {name} degeneracies')
    return energy, starts, sizes


def _width(value, starts, sizes, name):
    a = host(value)
    if (a.shape not in ((), (sizes.sum(),)) or a.dtype.kind not in 'iuf'
            or not np.isfinite(a).all() or a.min() <= 0):
        raise ValueError(f'{name} must be positive and finite, scalar or one per selected state')
    widths = np.broadcast_to(a, (sizes.sum(),)).astype(float)
    if not np.array_equal(widths, np.repeat(widths[starts], sizes)):
        raise ValueError(f'{name} must be constant within each degenerate group')
    return widths


def _paths(result, incident, gamma_ev, elastic, device):
    if not isinstance(elastic, (bool, np.bool_)):
        raise ValueError('elastic must be a boolean')
    backend, xp = rocis_rixs._module(device, result['backend'])
    ce, starts, sizes = _levels(result, 'core')
    ve, _, _ = _levels(result, 'valence')
    if ce.min() <= ve.max()+1.e-8:
        raise ValueError('expected the core poles above the selected valence roots')
    gamma = _width(gamma_ev, starts, sizes, 'gamma_ev')
    a, b = map(host, (result['absorption'], result['emission']))
    if (a.shape != (len(ce), 3) or b.shape != (len(ve), len(ce), 3)
            or any(x.dtype.kind not in 'fc' or not np.isfinite(x).all() for x in (a, b))):
        raise ValueError('invalid signed ADC transition moments')
    final = result['valence_indices'].copy()
    groups = result['valence_groups']
    if elastic:
        b = np.concatenate((a.conj()[None], b))
        ve = np.r_[0., ve]
        final = np.r_[-1, final]
        groups = ((-1,),)+groups
    meta = dict(backend=backend, incident_ev=incident, gamma_ev=gamma,
                core_indices=result['core_indices'].copy(), core_ev=ce*HARTREE2EV,
                final=final, final_ev=ve*HARTREE2EV, elastic=elastic,
                core_groups=result['core_groups'], final_groups=groups)
    poles, buckets = rocis_rixs._poles(xp, starts, sizes, 'level')
    z = xp.asarray((meta['core_ev']-.5j*gamma)[poles])
    propagator = HARTREE2EV/(z[:, None]-xp.asarray(incident))
    return (meta, xp, xp.asarray(a.T), xp.asarray(b.transpose(2, 0, 1)),
            buckets, propagator)


def amplitudes(result, incident_ev, *, gamma_ev, elastic=False, device='auto'):
    """Complex resonant Kramers–Heisenberg tensors in atomic units.

    tensor[i, f, out, in] uses incident row i, final row f and outgoing,
    incoming Cartesian indices. Denominator E_c - omega - i Gamma_c/2.
    Supply a positive scalar or one FWHM per selected core state in eV.
    elastic=True prepends the ground state, designated by final = -1.
    Absolute phases depend on the basis of final states.
    """
    incident = rocis_rixs._grid(incident_ev, 'incident', True)
    meta, xp, a, b, buckets, p = _paths(result, incident, gamma_ev, elastic, device)
    terms = rocis_rixs._products(xp, a, b, None, len(p), buckets)
    tensor = (terms @ p).T.reshape(len(incident), b.shape[1], 3, 3)
    meta['tensor'] = host(tensor)
    if not np.isfinite(meta['tensor']).all():
        raise FloatingPointError('nonfinite resonant scattering amplitude')
    return meta


def _average(pol, angle):
    """Square-root weights of the SO(3) average in a real coupled basis."""
    basis = [np.eye(3)/np.sqrt(3.)]
    for sign in (-1, 1):
        for j, k in ((0, 1), (0, 2), (1, 2)):
            x = np.zeros((3, 3))
            x[j, k], x[k, j] = 1., sign
            basis.append(x/np.sqrt(2.))
    basis += [np.diag([1., -1., 0.])/np.sqrt(2.),
              np.diag([1., 1., -2.])/np.sqrt(6.)]
    transform = np.reshape(basis, (9, 9))
    if angle is None:
        weight = abs(transform @ np.outer(pol[1], pol[0].conj()).ravel())**2
        for sl in (slice(0, 1), slice(1, 4), slice(4, 9)):
            weight[sl] = weight[sl].mean()
    else:
        # Sum both transverse analyzers at this detector direction.
        s = np.sin(np.deg2rad(angle))**2
        weight = np.repeat([s/3., (1.-s/2.)/3., (1.+s/6.)/5.], [1, 3, 5])
    return np.sqrt(weight)[:, None]*transform


def _analyzer(opts, orientational_average, angle_deg):
    if not isinstance(orientational_average, (bool, np.bool_)):
        raise ValueError('orientational_average must be a boolean')
    pol = opts['pol']
    if angle_deg is not None:
        angle = host(angle_deg)
        if (pol is not None or angle.shape or angle.dtype.kind not in 'iuf'
                or not 0. <= angle <= 180.):
            raise ValueError('angle_deg requires 0 to 180 degrees and no polarization pair')
        angle_deg = float(angle)
    return pol, angle_deg


def _phase_space(xp, x, y, emission, integrated):
    # _broaden integrates to 2*pi in the supplied axis units (here eV).
    # Use atomic units for photon phase space and eliminate closed channels.
    scattered = y if emission else xp.maximum(x[:, None]-y, 0.)
    factor = (ALPHA/HARTREE2EV)**4*x[:, None]*scattered**3/(2*np.pi)
    if integrated:
        factor *= 8*np.pi/9
    return factor


def spectrum(result, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev, fwhm_ev,
             elastic=False, polarization=None, orientational_average=False,
             angle_deg=None, block_size=32, device='auto'):
    """Differential resonant photon cross sections on an incident × loss/emission grid.

    Specify one of loss_ev or emission_ev. Gamma and final widths are
    positive Lorentzian FWHM in eV, scalar or per selected state. Use a
    common width in each degenerate group. With elastic=True the first
    final width belongs to the elastic line. No default lifetime model.

    Without polarization or angle, average over molecular orientations and sum
    over emitted polarizations and directions (a0²/eV). With a pair of
    unit vectors (incoming, outgoing), possibly complex, a specified
    analyzer selects one channel (a0²/sr/eV). Its frame is molecular
    unless orientational_average=True selects a random sample in the lab.
    Alternatively angle_deg (0 to 180) is the angle between incident
    linear polarization and emitted wave vector for a random sample.
    Sum both transverse analyzer channels at that direction (a0²/sr/eV).

    The host maps include total (coherent), direct (different pole
    energies added incoherently) and interference (their difference).
    All three preserve coherence inside degenerate intermediate groups.
    """
    opts = rocis_rixs._options(incident_ev, loss_ev, emission_ev, elastic,
                              'level', polarization, block_size)
    pol, angle_deg = _analyzer(opts, orientational_average, angle_deg)
    _, starts, sizes = _levels(result, 'valence')
    if elastic:
        starts, sizes = np.r_[0, 1+starts], np.r_[1, sizes]
    widths = _width(fwhm_ev, starts, sizes, 'fwhm_ev')
    meta, xp, a, b, buckets, p = _paths(result, opts['x'], gamma_ev, elastic, device)
    x, y = map(xp.asarray, (opts['x'], opts['y']))
    avg = analyzer = None
    if angle_deg is not None or (pol is not None and orientational_average):
        avg = xp.asarray(_average(pol, angle_deg))
    elif pol is not None:
        analyzer = xp.asarray(pol)
    out = [xp.zeros((len(x), len(y))) for _ in range(2)]
    for start in range(0, b.shape[1], block_size):
        sl = slice(start, start+block_size)
        terms = rocis_rixs._products(xp, a, b[:, sl], analyzer, len(p), buckets)
        if avg is not None:
            terms = (avg @ terms.reshape(9, -1)).reshape(terms.shape)
        lines = rocis_rixs._strength(terms, p)
        rocis_rixs._broaden(out, lines, x, y, xp.asarray(meta['final_ev'][sl]),
                           xp.asarray(widths[sl]), opts['emission'], block_size)

    integrated = pol is None and angle_deg is None
    factor = _phase_space(xp, x, y, opts['emission'], integrated)
    total, direct = (host(value*factor) for value in out)
    if not np.isfinite(total).all() or not np.isfinite(direct).all():
        raise FloatingPointError('nonfinite resonant cross section')
    meta[opts['axis']] = opts['y']
    meta.update(total=total, direct=direct, interference=total-direct,
                fwhm_ev=widths, polarization=pol, angle_deg=angle_deg,
                orientational_average=orientational_average or pol is None,
                units='a0^2/eV' if integrated else 'a0^2/sr/eV')
    return meta
