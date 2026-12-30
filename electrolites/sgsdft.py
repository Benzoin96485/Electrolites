"""X-ray spectra from ground-state orbitals and orbital energies (SGS-DFT).

Emission fills a core orbital from a higher occupied one. Absorption
excites it into an empty one. Energies are orbital energy differences.
Spin-orbit coupling mixes all spin orbitals in one diagonalization.

    from electrolites import sgsdft
    r = sgsdft.analyze(mf, ((0,), (0,)))            # UKS, alpha and beta 1s
    x = sgsdft.spin_orbit(mf, (0, 1))               # lowest two spinors
    y = sgsdft.spectrum(r['xes'], grid_ev, fwhm_ev=2.)

See docs/M3_SGSDFT.md for equations, tests and limits.
"""
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from . import ops, rocis_rixs, somf
from ._population import array_module, host
from .ecd import gauge_origin

__all__ = ['analyze', 'spin_orbit', 'rixs', 'gaussian_rixs', 'cross_section', 'spectrum']
spectrum = ops.spectrum

_GAP = 1.e-8  # Hartree, smallest transition energy


def _reference(mf):
    """Spin orbitals (2, AO, 2 nmo), energies and occupations, alpha first."""
    mol = mf.mol
    if not getattr(mf, 'converged', False):
        raise ValueError('converge the SCF first')
    if hasattr(mol, 'lattice_vectors') or mol.cart or mol.has_ecp():
        raise NotImplementedError('requires an all-electron molecule with spherical functions')
    coeff = mf.mo_coeff
    pair = isinstance(coeff, (list, tuple))
    xp = array_module(coeff[0] if pair and len(coeff) else coeff)
    c = xp.stack(coeff) if pair and len(coeff) == 2 else xp.asarray(coeff)
    e, occ = host(mf.mo_energy), host(mf.mo_occ)
    if c.dtype.kind == 'c':
        raise NotImplementedError('requires real orbitals')
    restricted = occ.ndim == 1
    if (occ.ndim not in (1, 2) or (not restricted and occ.shape[0] != 2)
            or e.shape != occ.shape or not occ.size or occ.shape[-1] > mol.nao
            or c.shape != (*occ.shape[:-1], mol.nao, occ.shape[-1])):
        raise ValueError('inconsistent orbital, energy and occupation dimensions')
    if (any(a.dtype.kind not in 'iuf' for a in (c, e, occ)) or
            not bool(xp.isfinite(c).all()) or not np.isfinite(e).all() or not np.isfinite(occ).all()):
        raise ValueError('orbitals, energies and occupations must be real and finite')
    e = e.astype(float, copy=False)
    if restricted:
        c, e, occ = xp.stack((c, c)), np.stack((e, e)), np.stack((occ, occ))/2
    if c.ndim != 3 or not np.all((occ == 0) | (occ == 1)):
        raise NotImplementedError('requires RHF/RKS or UHF/UKS with integer occupations')
    if not np.array_equal(occ.sum(axis=1), mol.nelec):
        raise ValueError('occupation counts must match the molecular spin populations')
    n = c.shape[2]
    spinors = xp.zeros((2, c.shape[1], 2*n))
    spinors[0, :, :n], spinors[1, :, n:] = c[0], c[1]
    return spinors, e.ravel(), occ.ravel() == 1, restricted


def _indices(value, size, name):
    a = np.asarray(value)
    if (a.ndim != 1 or (a.size and a.dtype.kind not in 'iu') or len(set(a.tolist())) != a.size
            or (a.size and not 0 <= a.min() <= a.max() < size)):
        raise ValueError(f'{name} needs distinct orbital indices from 0 to {size-1}')
    return a.astype(int)


def _spin_free(value, nmo, restricted, name):
    """Positions in the alpha and beta list of spin orbitals."""
    if value is None:
        return None
    if restricted:
        value = value, value
    elif (not isinstance(value, (list, tuple, np.ndarray)) or (isinstance(value, np.ndarray) and value.ndim == 0)
          or len(value) != 2 or any(isinstance(v, Integral) for v in value)):
        raise ValueError(f'give {name} as an alpha and a beta list')
    a, b = (_indices(v, nmo, name) for v in value)
    return np.r_[a, b+nmo]


def _select(core, donors, acceptors, occupied):
    if core is None or not len(core) or not occupied[core].all():
        raise ValueError('core needs occupied orbitals')
    if donors is None:
        donors = np.flatnonzero(occupied)
    elif not occupied[donors].all():
        raise ValueError('donors must be occupied orbitals')
    if acceptors is None:
        acceptors = np.flatnonzero(~occupied)
    elif occupied[acceptors].any():
        raise ValueError('acceptors must be empty orbitals')
    return core, donors, acceptors


def _lines(mol, c, e, spin, core, partner, point, options):
    """Sticks <core|O|partner> for all pairs with a positive energy."""
    xp = array_module(c)
    gap = e[partner]-e[core][:, None]
    allowed = np.ones(gap.shape, dtype=bool) if spin is None else (
        spin[core][:, None] == spin[partner])
    i, p = np.nonzero(allowed & (gap > _GAP))
    order = np.argsort(gap[i, p], kind='stable')
    i, p = i[order], p[order]
    if not len(i):
        return None
    left, right = c[:, :, core].conj(), c[:, :, partner]
    ix, px = xp.asarray(i), xp.asarray(p)

    def contract(integrals, odd):
        # The operators are spin free, so the two components add.
        out = []
        for o in integrals.reshape(-1, mol.nao, mol.nao):
            half = xp.asarray(o) @ right
            out.append((left.transpose(0, 2, 1) @ half).sum(axis=0)[ix, px])
        return host(xp.stack(out, axis=1))

    def density(n):
        return left[:, :, i[n]].T @ right[:, :, p[n]]

    result = ops._properties(mol, gap[i, p], point, xp, contract, density, *options)
    result.update(core=core[i], partner=partner[p])
    return result


def _spectra(mf, c, e, spin, windows, xas, origin, options):
    core, donors, acceptors = windows
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    if not all(isinstance(k, (bool, np.bool_)) for k in (xas, *options[:2])):
        raise ValueError('xas, multipoles and semiclassical must be booleans')
    if options[1]:
        from pyscf.dft.LebedevGrid import LEBEDEV_NGRID
        if (not isinstance(options[2], Integral) or options[2] < 6
                or options[2] not in LEBEDEV_NGRID):
            raise ValueError('choose a Lebedev angular grid with at least six points')
    out = dict(core=core, donors=donors, acceptors=acceptors, orbital_energy=e, xes=None,
               xas=None, backend='cpu' if array_module(c) is np else 'gpu')
    out['xes'] = _lines(mf.mol, c, e, spin, core, donors, point, options)
    if xas:
        out['xas'] = _lines(mf.mol, c, e, spin, core, acceptors, point, options)
    if out['xes'] is not None:
        # Spontaneous emission of one core hole, atomic units.
        xes = out['xes']
        xes['rate'] = 2*nist.ALPHA**3*xes['energy']**2*xes['f_length']
    if out['xes'] is None and out['xas'] is None:
        raise ValueError('no transition with a positive energy')
    return out


def analyze(mf, core, donors=None, acceptors=None, *, xas=True, origin='charge',
            multipoles=False, semiclassical=False, angular_points=110):
    """Emission and absorption lines of RHF/RKS or UHF/UKS orbitals.

    core, donors and acceptors hold zero-based MO indices, for UHF/UKS as
    a pair of alpha and beta lists. donors defaults to all occupied
    MOs and acceptors to all empty ones. Pairs without a positive energy
    are left out. Returns 'xes' and 'xas' dictionaries with the keys of
    ops.analyze and, per line, spin (0 or 1), core and partner. Each line
    is one spin orbital pair, so a closed shell lists equal alpha and beta
    lines. The strengths assume a filled partner and one core hole for
    emission. An empty spectrum is None. Input objects are unchanged.
    """
    c, e, occupied, restricted = _reference(mf)
    n = len(e)//2
    windows = _select(*(_spin_free(v, n, restricted, name) for v, name in (
        (core, 'core'), (donors, 'donors'), (acceptors, 'acceptors'))), occupied)
    spin = np.repeat((0, 1), n)
    out = _spectra(mf, c, e, spin, windows, xas, origin,
                   (multipoles, semiclassical, angular_points))
    out.update(spin=spin, spin_free=True, nmo=n)
    for lines in (out['xes'], out['xas']):
        if lines is not None:
            lines['spin'] = spin[lines['core']]
            lines['core'], lines['partner'] = lines['core'] % n, lines['partner'] % n
    return out


def _hamiltonian(mf, c, e, method, soc_scale, somf_device, auxbasis, zeff):
    """diag(e) + i sum_k z_k s_k over the alpha and beta spin orbitals."""
    xp = array_module(c)
    n = len(e)//2
    h = xp.diag(xp.asarray(e)).astype(complex)
    if isinstance(method, str) and method not in somf.PRESETS:
        raise ValueError(f'unknown SOMF method {method!r}')
    if (method == 'zeff') != (zeff is not None):
        raise ValueError("give zeff only and always for method='zeff'")
    device = somf.resolve_device(mf.mol, somf_device)
    if not soc_scale:
        return h
    z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method=method, auxbasis=auxbasis,
                            device=device, zeff=zeff)
    z = xp.asarray(.5*soc_scale*(z-z.transpose(0, 2, 1)))
    a, b = c[0, :, :n], c[1, :, n:]
    aa, bb, ab = (left.T @ z @ right for left, right in ((a, a), (b, b), (a, b)))
    h[:n, :n] += .5j*aa[2]
    h[n:, n:] -= .5j*bb[2]
    h[:n, n:] = .5j*ab[0]+.5*ab[1]
    h[n:, :n] = h[:n, n:].conj().T
    return h


def spin_orbit(mf, core, donors=None, acceptors=None, *, method='exact', soc_scale=1.,
               somf_device='auto', auxbasis='def2-universal-jfit', zeff=None, xas=True, origin='charge',
               multipoles=False, semiclassical=False, angular_points=110):
    """The lines of analyze between spin-orbit coupled one-electron levels.

    The Kohn-Sham energies and the mean-field SOC operator of somf
    (method as in somf.somf_integrals) are diagonalized once in all spin
    orbitals, without a new SCF. core, donors and acceptors are positions
    in the energy ordered list of 2 nmo spinors. A spinor counts as
    occupied if more than half of it lies in the occupied spin-free space.
    The result adds vectors (rows alpha then beta MOs) and occupied. The
    operators are spin free, without the spin magnetic moment.
    For method='zeff' supply all effective charges explicitly.
    """
    if (not isinstance(soc_scale, Real) or isinstance(soc_scale, bool)
            or not np.isfinite(soc_scale) or soc_scale < 0):
        raise ValueError('soc_scale must be finite and nonnegative')
    c, e, occ, _ = _reference(mf)
    xp = array_module(c)
    h = _hamiltonian(mf, c, e, method, soc_scale, somf_device, auxbasis, zeff)
    levels, vectors = xp.linalg.eigh(h)
    residual = float(abs(h @ vectors-vectors*levels).max())
    if not np.isfinite(residual) or residual > 1.e-11*max(1.e3, float(abs(levels).max())):
        raise RuntimeError('inaccurate spin-orbit eigenvectors')
    weight = host((abs(vectors[xp.asarray(occ)])**2).sum(axis=0))
    occupied = weight > .5
    if occupied.sum() != occ.sum():
        raise RuntimeError('SOC mixes occupied and empty orbitals too strongly to assign them')
    levels = host(levels)
    # SOC windows refer to energy-ordered spinors.
    windows = _select(*(None if v is None else _indices(v, len(e), name) for v, name in (
        (core, 'core'), (donors, 'donors'), (acceptors, 'acceptors'))), occupied)
    out = _spectra(mf, c @ vectors, levels, None, windows, xas, origin,
                   (multipoles, semiclassical, angular_points))
    out.update(vectors=host(vectors), occupied=occupied, occupied_weight=weight,
               spin_free=False, method=method, soc_scale=soc_scale)
    return out


def _amplitudes(lines, rows, cols, position):
    d = np.zeros((3, len(rows), len(cols)), dtype=complex)
    if lines is not None:
        i, p = position(lines)
        d[:, np.searchsorted(rows, i), np.searchsorted(cols, p)] = lines['dipole'].T
    return d


def _rixs_lines(result):
    if result['xas'] is None or result['xes'] is None:
        raise ValueError('RIXS needs emission and absorption lines')
    core, donor, acceptor = (np.sort(result[k]) for k in ('core', 'donors', 'acceptors'))
    e = result['orbital_energy']
    if result['spin_free']:
        def position(lines):
            shift = lines['spin']*result['nmo']
            return lines['core']+shift, lines['partner']+shift
    else:
        def position(lines):
            return lines['core'], lines['partner']
    up = _amplitudes(result['xas'], core, acceptor, position)
    down = _amplitudes(result['xes'], core, donor, position)
    return core, donor, acceptor, e, up, down


def _gaussian_map(incident, ordinate, strengths, incoming, outgoing, widths, emission, block, xp,
                  width_axis='loss'):
    """Gaussian broadening, with line and output energies in eV."""
    x, y = xp.asarray(incident), xp.asarray(ordinate)
    result = xp.zeros((len(x), len(y)))
    wx, wy = widths
    # Gaussian full width at half maximum = 2 sqrt(log 2) * 1/e half-width.
    gx, gy = 2*np.sqrt(np.log(2.))/wx, 2*np.sqrt(np.log(2.))/wy
    for start in range(0, len(strengths), block):
        sl = slice(start, start+block)
        dx = (x[:, None]-xp.asarray(incoming[sl]))*gx
        left = xp.exp(-dx**2)*xp.asarray(strengths[sl])
        center = xp.asarray(outgoing[sl] if width_axis == 'emission'
                            else incoming[sl]-outgoing[sl])
        if emission == (width_axis == 'emission'):
            dy = (y[:, None]-center)*gy
            result += left @ xp.exp(-dy**2).T
        else:
            # Switching the vertical axis shears the Gaussian in a 2D map.
            # Keep a single displacement buffer near 8 MiB per tile.
            rows = max(1, (1 << 20)//(len(y)*len(center)))
            for pos in range(0, len(x), rows):
                batch = slice(pos, pos+rows)
                dy = (x[batch, None, None]-y[None, :, None]-center)*gy
                result[batch] += (xp.exp(-dy**2) @ left[batch, :, None])[:, :, 0]
    return result*(gx*gy/np.pi)


def gaussian_rixs(result, incident_ev, loss_ev=None, *, emission_ev=None,
                  incident_fwhm_ev, final_fwhm_ev, width_axis='loss', block_size=256,
                  device='auto'):
    """Direct, unpolarized Gaussian RIXS maps, without core interference.

    Return 'density' (dipole products per eV squared), and 'intensity'
    (density times incident * scattered**3, photon energies in Hartree).
    These are relative spectra, with no absolute cross-section factor.
    Both widths are FWHM in eV. The final width applies to energy loss
    even on an emission grid. Set width_axis='emission' for broadening
    in emitted photon energy instead.
    """
    opts = rocis_rixs._options(incident_ev, loss_ev, emission_ev, False, 'state',
                               None, block_size)
    if width_axis not in ('loss', 'emission'):
        raise ValueError('width_axis must be loss or emission')
    widths = (_positive_scalar(incident_fwhm_ev, 'incident_fwhm_ev'),
              _positive_scalar(final_fwhm_ev, 'final_fwhm_ev'))
    device, xp = rocis_rixs._module(device, result['backend'])
    x, y, emission = opts['x'], opts['y'], opts['emission']
    core, donor, acceptor, e, up, down = _rixs_lines(result)
    u, d = (np.sum(abs(z)**2, axis=0) for z in (up, down))
    density = xp.zeros((len(x), len(y)))
    active = np.flatnonzero(u.any(axis=1) & d.any(axis=1))
    if not len(active):
        raise ValueError('no dipole-allowed core excitation and decay')
    for k in active:
        a, j = np.flatnonzero(u[k]), np.flatnonzero(d[k])
        incoming = (e[acceptor[a]]-e[core[k]])*nist.HARTREE2EV
        outgoing = (e[donor[j]]-e[core[k]])*nist.HARTREE2EV
        weights = u[k, a, None]*d[k, j]
        density += _gaussian_map(x, y, weights.ravel(), np.repeat(incoming, len(j)),
                                 np.tile(outgoing, len(a)), widths, emission, block_size, xp,
                                 width_axis)
    density = host(density)
    scattered = y if emission else np.maximum(x[:, None]-y, 0.)
    intensity = density*(x[:, None]/nist.HARTREE2EV)*(scattered/nist.HARTREE2EV)**3
    if not np.isfinite(intensity).all() or not np.isfinite(density).all():
        raise FloatingPointError('nonfinite Gaussian RIXS spectrum')
    return dict(incident_ev=x, **{opts['axis']: y}, density=density, intensity=intensity,
                backend=device, width_axis=width_axis)


def _positive_scalar(value, name):
    a = host(value)
    if a.ndim or a.dtype.kind not in 'iuf' or not np.isfinite(a) or a <= 0:
        raise ValueError(f'{name} must be a finite positive scalar')
    return float(a)


def rixs(result, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev, fwhm_ev,
         polarization=None, block_size=32, device='auto'):
    """Resonant map of core -> acceptor absorption and donor -> core emission.

    Every (donor, acceptor) pair is a final state at the loss
    e_acceptor-e_donor. 'direct' adds the core orbitals i without
    interference, the expression of the ORCA 7 manual. 'total' adds their
    amplitudes first (Kramers-Heisenberg). gamma_ev (one value, or one per
    core orbital in result['core'] order) and fwhm_ev are full widths.
    Other options, grids and units follow rocis_rixs.spectrum.
    """
    opts = rocis_rixs._options(incident_ev, loss_ev, emission_ev, False, 'state',
                               polarization, block_size)
    core, donor, acceptor, e, up, down = _rixs_lines(result)
    middle = e[acceptor]-e[core][:, None]
    vi, va = np.nonzero(abs(up).max(axis=0) > 0)
    order = np.argsort(middle[vi, va], kind='stable')
    vi, va = vi[order], va[order]
    # Drop final states without an amplitude, such as other-spin pairs.
    reach = np.einsum('ij,ia->ja', abs(down).max(axis=0), abs(up).max(axis=0)) > 0
    fj, fa = np.nonzero(reach)
    if not len(fj):
        raise ValueError('no dipole-allowed core excitation and decay')
    levels = np.r_[0., middle[vi, va], e[acceptor[fa]]-e[donor[fj]]]
    v = np.arange(1, 1+len(vi))
    f = np.arange(1+len(vi), len(levels))
    # A width belongs to the hole. Distinct holes can have the same
    # excitation energy when coupled to different spectators.
    order = np.argsort(e[core], kind='stable')
    gamma_ev = host(gamma_ev)
    if gamma_ev.ndim:
        if gamma_ev.shape != core.shape:
            raise ValueError('gamma_ev must be one value or one per core orbital')
        gamma_ev = gamma_ev[np.argsort(result['core'])[order]]
    per_core = rocis_rixs._width(gamma_ev, e[core[order]], 'gamma_ev')
    gamma = per_core[np.argsort(order)[vi]]
    if np.ndim(fwhm_ev):
        raise ValueError('fwhm_ev must be a positive number')
    widths = rocis_rixs._width(fwhm_ev, levels[f], 'fwhm_ev')
    device, xp = rocis_rixs._module(device, result['backend'])
    absorb = up[:, vi, va].conj()
    maps = rocis_rixs._maps(xp, levels, np.ones(1), v, f, gamma, widths, lambda i: absorb,
                            lambda sl: (down[:, vi][:, :, fj[sl]].transpose(0, 2, 1)
                                        * (va == fa[sl, None])), opts)
    return dict(incident_ev=opts['x'], **{opts['axis']: opts['y']}, **maps, backend=device)


def cross_section(lines, grid_ev, *, gamma_ev):
    """Lorentzian electric dipole cross section in bohr^2 at grid_ev.

    4 pi w/(3 c) sum |D|^2 (G/2)/((E-w)^2+G^2/4) with G the full width.
    """
    grid = rocis_rixs._grid(grid_ev, 'grid_ev', positive=True)
    gamma = _positive_scalar(gamma_ev, 'gamma_ev')
    w, half = grid/nist.HARTREE2EV, .5*gamma/nist.HARTREE2EV
    square = (abs(lines['dipole'])**2).sum(axis=1)
    profile = half/((w[:, None]-lines['energy'])**2+half**2)
    return 4*np.pi*nist.ALPHA/3*w*(profile @ square)
