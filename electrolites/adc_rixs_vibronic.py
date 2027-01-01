"""Vibrationally resolved resonant scattering through displaced harmonic surfaces.

Electronic inputs are the signed moments and vertical gaps from adc_rixs.
Use cm^-1 for frequencies, eV for photon axes and full widths, Kelvin for
temperature and dimensionless ground coordinates for displacements.
See docs/M3_ADC_RIXS_VIBRONIC.md for convergence and phase conventions.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import _vibronic as vib, _vibronic_fc as fc, adc_rixs, rocis_rixs as maps, vibrations
from ._population import host

__all__ = ['Harmonic', 'vertical_gradient', 'amplitudes', 'spectrum']

_EV = nist.HARTREE2EV/nist.HARTREE2WAVENUMBER
_KT = nist.BOLTZMANN*nist.HARTREE2EV/nist.HARTREE2J


@dataclass(frozen=True)
class Harmonic:
    """Displaced wells in the selected electronic order.

    frequency is a ground-state frequency vector in cm^-1. Give one row
    per selected core or valence state for the displacements and optional
    frequencies. Each optional rotation has shape (states, modes, modes)
    and maps that well's mass coordinates into the ground frame. All
    members of a degenerate electronic group must share a well.
    """

    frequency: np.ndarray
    core_displacement: np.ndarray
    valence_displacement: np.ndarray
    core_frequency: np.ndarray | None = None
    valence_frequency: np.ndarray | None = None
    core_rotation: np.ndarray | None = None
    valence_rotation: np.ndarray | None = None


def _real(value, name):
    a = host(value)
    if a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'expected finite real {name}')
    return a.astype(float, copy=False)


def vertical_gradient(mol, hessian, core_gradient, valence_gradient, *, mass=None, cutoff=0.):
    """Construct parallel equal-curvature wells at a ground-state minimum.

    Supply the ground Hessian and one total gradient per selected state
    in atomic units. Masses are in amu and the mode cutoff is in cm^-1.
    """
    cutoff = vib._nonnegative(cutoff, 'cutoff')
    h, mass, _ = vibrations._inputs(mol, hessian, mass)
    freq, modes = vibrations._modes(mol, h, mass)
    if not cutoff and np.any(freq <= 0):
        raise ValueError('unstable ground modes, check the minimum or specify a cutoff')
    use = freq > cutoff
    if not use.any():
        raise ValueError('no modes above cutoff')
    scale = np.sqrt(nist.AMU2AU)*(freq[use]/vib._WN)**1.5

    def displacement(values):
        g = _real(values, 'gradients')
        if g.ndim != 3 or not len(g) or g.shape[1:] != (mol.natm, 3):
            raise ValueError('expected gradients with shape (states, atoms, 3)')
        return -np.einsum('max,sax->sm', modes[use], g)/scale

    return Harmonic(freq[use], displacement(core_gradient), displacement(valence_gradient))


def _wells(ground, model, kind, starts, sizes):
    modes = len(ground.frequency)

    def field(label, tail, default=None):
        name = kind+'_'+label
        value = getattr(model, name)
        shape = (sizes.sum(), *tail)
        if value is None and default is not None:
            return np.broadcast_to(default, (len(starts), *tail))
        a = _real(value, name)
        if a.shape != shape:
            raise ValueError(f'expected {name} of shape {shape}')
        group_values = a[starts]
        if not np.array_equal(a, np.repeat(group_values, sizes, axis=0)):
            raise ValueError(f'{name} must be constant within each degenerate group')
        return group_values

    centers = field('displacement', (modes,))/np.sqrt(ground.frequency)
    frequencies = field('frequency', (modes,), ground.frequency)
    rotations = field('rotation', (modes, modes), ground.rotation)
    if (frequencies <= 0.).any():
        raise ValueError('expected positive oscillator frequencies')
    if not np.allclose(rotations.swapaxes(1, 2) @ rotations, ground.rotation,
                       atol=1.e-10, rtol=0.):
        raise ValueError('expected orthogonal Duschinsky rotations')
    return tuple(fc.Surface(w, r, k) for w, r, k in zip(frequencies, rotations, centers, strict=True))


def _initial_limit(kt, w):
    """Bound the sum by independent occupations of the softest oscillator."""
    if kt == 0.:
        return 0
    from scipy.stats import nbinom

    p = -np.expm1(-w.min()*_EV/kt)
    if p == 1.:
        return 0
    limit = nbinom.isf(1.e-8, len(w), p)
    if not np.isfinite(limit):
        raise ValueError('thermal basis is too large, specify max_initial')
    return int(limit)


def _thermal(kt, ground, initial):
    energy = initial.quanta @ ground.frequency*_EV
    if kt == 0.:
        return energy, (energy == 0.).astype(float)
    norm = np.prod(-np.expm1(-ground.frequency*_EV/kt))
    return energy, norm*np.exp(-energy/kt)


def _limits(nmode, quanta, cores, states, nx, block, max_elements, grid):
    if not isinstance(max_elements, Integral) or isinstance(max_elements, bool) or max_elements < 1:
        raise ValueError('max_elements must be a positive integer')
    ni, nc, nf = [fc.dimension(nmode, k) for k in quanta]
    # Bound the large tables before constructing the oscillator bases.
    count = max(nmode*max(ni, nc, nf, nmode*max(cores, states)), cores*nc*max(ni, nf, nx),
                states*ni*nf, states*cores*nc, 9*cores*nc*min(block, nf))
    if grid is None:
        count = max(count, 9*nx*ni*states*nf)
    else:
        ny, emission = grid
        profile = min(block, nf)*(min(block, nx) if emission else 1)
        count = max(count, nx*ny, profile*ny, 9*min(block, nf)*nx)
    if count > max_elements:
        raise ValueError(f'vibrational basis exceeds max_elements ({count}), '
                         'reduce modes, quanta, block or grid size')


@dataclass(frozen=True)
class _Plan:
    xp: object
    absorption: object
    emission: object
    buckets: list
    core_starts: np.ndarray
    core_sizes: np.ndarray
    final_sizes: np.ndarray
    ground: fc.Surface
    core: tuple
    final: tuple
    initial: fc.Basis
    mid: fc.Basis
    out: fc.Basis
    block: int


def _prepare(result, model, incident, gamma_ev, include_ground, device, quanta,
             temperature, block, max_elements, grid=None):
    if not isinstance(model, Harmonic):
        raise TypeError('use a Harmonic model')
    w = _real(model.frequency, 'ground frequencies')
    if w.ndim != 1 or not w.size or w.min() <= 0.:
        raise ValueError('expected a vector of positive ground frequencies')
    if not isinstance(block, Integral) or isinstance(block, bool) or block < 1:
        raise ValueError('block_size must be a positive integer')
    if not isinstance(include_ground, (bool, np.bool_)):
        raise ValueError('include_ground must be a boolean')
    temperature = vib._nonnegative(temperature, 'temperature')
    kt = _KT*temperature
    if quanta[0] is None:
        quanta = (_initial_limit(kt, w), *quanta[1:])
    _, cs, cn = adc_rixs._levels(result, 'core')
    _, vs, vn = adc_rixs._levels(result, 'valence')
    count = int(vn.sum())+int(include_ground)
    _limits(len(w), quanta, int(cn.sum()), count, len(incident), int(block), max_elements, grid)
    ground = fc.Surface(w, np.eye(len(w)), np.zeros_like(w))
    core = _wells(ground, model, 'core', cs, cn)
    final = _wells(ground, model, 'valence', vs, vn)
    if include_ground:
        final, vn = (ground,)+final, np.r_[1, vn]

    # Reuse the electronic validation and signed moments. Only the
    # vibrational denominators below enter the scattering calculation.
    meta, xp, a, b, buckets, _ = adc_rixs._paths(result, incident, gamma_ev, include_ground, device)
    meta.pop('elastic')
    initial, mid, out = (fc.basis(len(w), k) for k in quanta)
    ei, p = _thermal(kt, ground, initial)

    def energies(wells, vertical, sizes, basis):
        shift = np.array([s.shift(ground) for s in wells])*_EV
        origin = vertical+np.repeat(shift, sizes)
        excitation = np.array([basis.quanta @ s.frequency for s in wells])*_EV
        return origin, origin[:, None]+np.repeat(excitation, sizes, axis=0)

    c0, ec = energies(core, meta['core_ev'], cn, mid)
    f0, ef = energies(final, meta['final_ev'], vn, out)
    if not (np.isfinite(c0).all() and np.isfinite(f0).all() and c0.min() > f0.max()
            and f0[int(include_ground):].min() > 0.):
        raise ValueError('expected ordered ground, valence and core 0-0 energies')
    meta.update(include_ground=include_ground, initial_quanta=initial.quanta, core_quanta=mid.quanta,
                final_quanta=out.quanta, initial_ev=ei, initial_weight=p, temperature=temperature,
                retained_population=float(p.sum()), core_origin_ev=c0, final_origin_ev=f0,
                core_vib_ev=ec, final_vib_ev=ef, line_ev=ef[None]-ei[:, None, None],
                core_coverage=np.empty((len(c0), len(initial))),
                final_coverage=np.empty((len(f0), len(c0), len(mid))))
    plan = _Plan(xp, a, b, buckets, cs, cn, vn, ground, core, final, initial, mid, out, block)
    return meta, plan


def _poles(meta, starts, xp):
    """Keep indistinguishable vibrational poles coherent in the direct map."""
    energy = meta['core_vib_ev'][starts]
    width = meta['gamma_ev'][starts, None]
    z = (energy-.5j*width).ravel()
    order = np.lexsort((z.real, z.imag))
    z = z[order]
    primary = np.r_[0, 1+np.flatnonzero(np.diff(z) != 0.)]
    sizes = np.diff(np.r_[primary, len(z)])
    _, buckets = maps._poles(xp, primary, sizes, 'level')
    return xp.asarray(z[primary]), xp.asarray(order), buckets


def _blocks(meta, plan, analyzer=None, avg=None):
    xp = plan.xp
    mu = maps._products(xp, plan.absorption, plan.emission, analyzer, len(plan.core), plan.buckets)
    if avg is not None:
        mu = (avg @ mu.reshape(9, -1)).reshape(mu.shape)
    z, order, combine = _poles(meta, plan.core_starts, xp)
    x = xp.asarray(meta['incident_ev'])
    absorb = np.stack([fc.overlaps(plan.ground, s, plan.initial, plan.mid) for s in plan.core])
    meta['core_coverage'][:] = np.repeat((absorb**2).sum(axis=2), plan.core_sizes, axis=0)
    absorb = xp.asarray(absorb)

    # Stream final electronic groups. All members share the same well.
    offset = 0
    for well, size in zip(plan.final, plan.final_sizes, strict=True):
        emit = np.stack([fc.overlaps(well, s, plan.out, plan.mid) for s in plan.core], axis=1)
        span = slice(offset, offset+size)
        meta['final_coverage'][span] = np.repeat((emit**2).sum(axis=0), plan.core_sizes, axis=0)
        emit = xp.asarray(emit)
        for i, ei in enumerate(meta['initial_ev']):
            prop = nist.HARTREE2EV/(z[:, None]-ei-x)
            for f in range(offset, offset+size):
                for start in range(0, len(plan.out), plan.block):
                    sl = slice(start, start+plan.block)
                    fc_product = emit[sl]*absorb[:, i, :]
                    raw = mu[:, f, None, :, None]*fc_product
                    terms = raw.reshape(*raw.shape[:2], -1)[..., order]
                    if combine:
                        summed = xp.empty((*terms.shape[:2], len(z)), dtype=terms.dtype)
                        for target, source in combine:
                            summed[..., target] = terms[..., source].sum(axis=-1)
                        terms = summed
                    yield i, f, sl, terms, prop
        offset += size


def amplitudes(result, model, incident_ev, *, gamma_ev, max_core, max_final,
               max_initial=None, temperature=0., include_ground=False,
               block_size=32, device='auto', max_elements=8_000_000):
    """Unweighted Kramers–Heisenberg tensors for individual vibrational lines.

    tensor[incident, initial_quanta_index, final_state, final_quanta_index,
    out, in] is in atomic units. line_ev has the middle three axes. Each
    max_* argument caps the sum of occupations on one harmonic surface.
    include_ground adds the electronic ground state, including Raman lines.
    Thermal weights apply to intensities only. The default max_initial
    targets at most 1e-8 omitted population. Check retained_population
    and coverage diagnostics and converge the three cutoffs independently.
    """
    x = maps._grid(incident_ev, 'incident', True)
    quanta = max_initial, max_core, max_final
    meta, plan = _prepare(result, model, x, gamma_ev, include_ground, device,
                          quanta, temperature, block_size, max_elements)
    tensor = np.empty((len(x), *meta['line_ev'].shape, 3, 3), dtype=complex)
    for i, f, sl, terms, prop in _blocks(meta, plan):
        part = host(terms @ prop).transpose(2, 1, 0)
        tensor[:, i, f, sl] = part.reshape(len(x), -1, 3, 3)
    if not np.isfinite(tensor).all():
        raise FloatingPointError('nonfinite vibronic scattering amplitude')
    return dict(meta, tensor=tensor)


def spectrum(result, model, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev, fwhm_ev,
             max_core, max_final, max_initial=None, temperature=0., include_ground=False,
             polarization=None, orientational_average=False, angle_deg=None, block_size=32,
             device='auto', max_elements=8_000_000):
    """Thermally averaged Lorentzian RIXS map in the adc_rixs conventions.

    Give one of loss_ev or emission_ev. All widths are full widths in eV.
    fwhm_ev is scalar or per final electronic state, with the ground state
    first if requested. The direct map sums distinct complex vibrational
    poles incoherently. Initial populations retain their infinite-basis
    normalization. Check retained_population after truncation.
    """
    opts = maps._options(incident_ev, loss_ev, emission_ev, include_ground,
                         'level', polarization, block_size)
    pol, angle = adc_rixs._analyzer(opts, orientational_average, angle_deg)
    _, starts, sizes = adc_rixs._levels(result, 'valence')
    if include_ground:
        starts, sizes = np.r_[0, 1+starts], np.r_[1, sizes]
    widths = adc_rixs._width(fwhm_ev, starts, sizes, 'fwhm_ev')
    quanta = max_initial, max_core, max_final
    meta, plan = _prepare(result, model, opts['x'], gamma_ev, include_ground, device, quanta,
                          temperature, block_size, max_elements, (len(opts['y']), opts['emission']))
    xp = plan.xp
    x, y = xp.asarray(opts['x']), xp.asarray(opts['y'])
    avg = analyzer = None
    if angle is not None or (pol is not None and orientational_average):
        avg = xp.asarray(adc_rixs._average(pol, angle))
    elif pol is not None:
        analyzer = xp.asarray(pol)

    out = [xp.zeros((len(x), len(y))) for _ in range(2)]
    for i, f, sl, terms, prop in _blocks(meta, plan, analyzer, avg):
        lines = tuple(meta['initial_weight'][i]*s for s in maps._strength(terms, prop))
        loss = xp.asarray(meta['line_ev'][i, f, sl])
        maps._broaden(out, lines, x, y, loss, xp.full(len(loss), widths[f]),
                      opts['emission'], block_size)

    integrated = pol is None and angle is None
    factor = adc_rixs._phase_space(xp, x, y, opts['emission'], integrated)
    total, direct = (host(value*factor) for value in out)
    if not np.isfinite(total).all() or not np.isfinite(direct).all():
        raise FloatingPointError('nonfinite vibronic cross section')
    meta[opts['axis']] = opts['y']
    meta.update(total=total, direct=direct, interference=total-direct, fwhm_ev=widths,
                polarization=pol, angle_deg=angle, orientational_average=orientational_average or pol is None,
                units='a0^2/eV' if integrated else 'a0^2/sr/eV')
    return meta
