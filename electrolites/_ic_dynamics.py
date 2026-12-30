"""Finite-mode linear vibronic dynamics, including crossings inside a TD subspace."""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import _ic_propagate, _ic_subspace, _ic_vibronic, _vibronic as vib, vibronic
from ._population import host
from .vibrations import _inputs, _modes, _positive


def _normalized(x, shape, name):
    x = host(x)
    if (x.shape != shape or x.dtype.kind not in 'iufc' or not np.isfinite(x).all()
            or abs(np.linalg.norm(x)-1.) > 1.e-10):
        raise ValueError(f'expected normalized {name} of shape {shape}')
    return np.array(x/np.linalg.norm(x), dtype=complex, order='C')


def _electronic(initial, n):
    """Represent an initial electronic state as positive weighted columns."""
    if isinstance(initial, Integral) and not isinstance(initial, bool):
        if not 1 <= initial <= n:
            raise ValueError('initial must be a one-based electronic index')
        return np.ones(1), np.eye(n, dtype=complex)[:, initial-1:initial]
    if host(initial).ndim != 2:
        return np.ones(1), _normalized(initial, (n,), 'electronic vector')[:, None]
    rho = _ic_vibronic.hermitian(initial, (n, n), 'electronic density')
    p, u = np.linalg.eigh(rho)
    if p.min() < -1.e-12 or abs(p.sum()-1.) > 1.e-10:
        raise ValueError('initial density must be positive semidefinite with unit trace')
    use = p > np.finfo(float).eps*n
    return p[use]/p[use].sum(), u[:, use]


def _thermal(action, freq, temperature, cutoff):
    """Conditional Boltzmann mixture within the finite uncoupled product basis."""
    with np.errstate(over='ignore', divide='ignore'):
        energy = action.harmonic
        w = np.exp(-energy/vibronic._KT/temperature)
        z = -np.asarray(action.levels)*freq/vibronic._KT/temperature
        outside = -np.expm1(np.log(-np.expm1(z)).sum())
    w /= w.sum()
    # Accumulate lightest first to avoid losing tiny weights in a
    # subtraction. Keep a whole oscillator energy shell at the cutoff.
    order = np.argsort(energy)[::-1]
    n = min(np.searchsorted(np.cumsum(w[order]), cutoff, side='right'), len(w)-1)
    included = np.flatnonzero(energy <= energy[order[n]]+1.e-10)
    discarded = w[energy > energy[order[n]]+1.e-10].sum()
    return included, w[included]/w[included].sum(), float(outside), float(discarded)


def _prepare(action, freq, initial, packet, quanta, temperature, thermal_tol, max_packets):
    n, levels = action.ns, action.levels
    outside = discarded = 0.
    if packet is not None:
        if initial is not None or quanta is not None or temperature:
            raise ValueError('use packet alone without initial, quanta or positive temperature')
        state = _normalized(packet, (n, *levels), 'vibronic packet')
        packets, weights = [(1., state)], np.ones(1)
    else:
        if initial is None:
            raise ValueError('supply initial or a normalized packet')
        pe, columns = _electronic(initial, n)
        if temperature:
            if quanta is not None:
                raise ValueError('set either quanta or positive temperature')
            idx, pv, outside, discarded = _thermal(action, freq, temperature, thermal_tol)
        else:
            if quanta is None:
                quanta = (0,)*len(levels)
            if (not isinstance(quanta, (tuple, list, np.ndarray)) or np.ndim(quanta) != 1
                    or len(quanta) != len(levels) or
                    any(not isinstance(q, Integral) or isinstance(q, bool) or not 0 <= q < k
                        for q, k in zip(quanta, levels))):
                raise ValueError('expected one retained integer occupation per mode')
            idx, pv = [np.ravel_multi_index(tuple(quanta), levels)], np.ones(1)
        count = len(pe)*len(pv)
        if count > max_packets:
            raise ValueError(f'initial mixture needs {count} packets, increase max_packets '
                             'or specify a larger thermal_tol')
        weights = np.outer(pe, pv).ravel()

        def generate():
            for i, vector in enumerate(columns.T):
                for j, k in enumerate(idx):
                    x = np.zeros((n, action.n), dtype=complex)
                    x[:, k] = vector
                    yield pe[i]*pv[j], x

        packets = generate()
    return packets, dict(packet_count=len(weights), packet_weights=weights,
                         thermal_basis_tail=outside, thermal_discarded=discarded)


def _integer(x, name):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(x)


def ic_dynamics(frequency, time_fs, *, hamiltonian, slopes, levels, initial=None, packet=None,
                quanta=None, temperature=0., thermal_tol=1.e-10, max_packets=128,
                tol=1.e-11, window=16, max_steps=100000, max_dimension=1000000,
                resolve_levels=False, backend='cpu'):
    """Propagate a finite linear vibronic Hamiltonian on a common harmonic basis.

    Frequencies, the electronic Hamiltonian and its slopes per dimensionless
    displacement are in cm^-1. Slopes have axes (state, state, mode). The
    time grid is in fs, increasing from any nonnegative first sample. Choose
    initial as a one-based state index, a normalized electronic column or
    a positive electronic density of trace one. Prepare a number state
    (quanta, vacuum by default) or an independent thermal oscillator bath
    in K. Alternatively pass a normalized packet with shape (state,*levels).

    Return host arrays with time first. Energy omits the common zero point.
    Electronic density, populations, mean occupations, coordinates and
    conjugate momenta are dimensionless. Set resolve_levels=True to retain
    each mode's occupation probabilities. The boundary residual is the RMS
    coupling into omitted oscillator levels in cm^-1. No rates are inferred.
    See docs/M3_IC_DYNAMICS.md for error and cutoff diagnostics.
    """
    vibronic._check_backend(backend)
    if not isinstance(resolve_levels, (bool, np.bool_)):
        raise ValueError('resolve_levels must be boolean')
    times = host(time_fs)
    if (times.ndim != 1 or not times.size or times.dtype.kind not in 'iuf'
            or not np.isfinite(times).all() or times[0] < 0
            or not np.all(np.diff(times.astype(float)) > 0.)):
        raise ValueError('time_fs must be a strictly increasing nonnegative finite vector')
    times = times.astype(float)
    freq = vib._frequencies(frequency, 'frequencies')
    h = host(hamiltonian)
    if h.ndim != 2 or len(h) == 0:
        raise ValueError('expected a nonempty electronic Hamiltonian')
    n = len(h)
    h = _ic_vibronic.hermitian(h, (n, n), 'Hamiltonian')
    g = _ic_vibronic.hermitian(slopes, (n, n, len(freq)), 'slopes')
    h, g = .5*(h+h.T.conj()), .5*(g+g.swapaxes(0, 1).conj())
    levels = _ic_vibronic._levels(levels, len(freq), n, max_dimension)
    tol = _positive(tol, 'tol')
    thermal_tol = vib._nonnegative(thermal_tol, 'thermal_tol')
    if tol >= 1. or thermal_tol >= 1.:
        raise ValueError('tol and thermal_tol must be smaller than one')
    temperature = vib._nonnegative(temperature, 'temperature')
    max_packets = _integer(max_packets, 'max_packets')
    max_steps = _integer(max_steps, 'max_steps')
    window = _integer(window, 'window')
    xp = np
    if backend == 'gpu':
        import cupy as xp
    action = _ic_propagate._Action(freq, h, g, levels, xp)
    packets, meta = _prepare(action, freq, initial, packet, quanta, temperature, thermal_tol, max_packets)
    out = _ic_propagate.propagate(action, times, packets, count=meta['packet_count'], tol=tol,
                                  window=window, max_steps=max_steps, resolve_levels=resolve_levels)
    out.update(meta, process='ic_dynamics', spectral_backend=backend, time_fs=times,
               frequency=freq, levels=levels, dimension=action.dim, temperature=temperature,
               hamiltonian=h, slopes=g, max_norm_error=float(abs(out['norm']-1.).max()))
    return out


def ic_lvc_from_td(td, roots, *, modes=None, hessian=None, mass=None, etf=True,
                   min_gap=0., cutoff=0.):
    """Build one isolated excited-state Hamiltonian and its full matrix of slopes.

    Roots are one-based, modes are zero-based indices into all_frequencies.
    Only the gap to excluded computed roots is tested (min_gap in cm^-1).
    """
    (roots,), amplitudes, separation = _ic_subspace._subspaces(td, (roots,), etf, min_gap)
    native = hessian is None
    err = 0.
    if native:
        from ._td_nac import excited_curvature
        hessian, err = excited_curvature(td)
    hess, masses, asymmetry = _inputs(td._scf.mol, hessian, mass)
    freq, normal = _modes(td._scf.mol, hess, masses)
    cutoff = vib._nonnegative(cutoff, 'cutoff')
    if modes is None:
        if not cutoff and np.any(freq <= 0.):
            raise ValueError('unstable modes, select stable modes explicitly or set a cutoff')
        modes = np.flatnonzero(freq > cutoff)
    if (not isinstance(modes, (list, tuple, np.ndarray)) or np.ndim(modes) != 1 or not len(modes)
            or any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(freq)
                   or freq[i] <= cutoff for i in modes) or len(set(modes)) != len(modes)):
        raise ValueError('choose distinct zero-based modes above the cutoff')
    idx = np.asarray(modes, dtype=int)
    gradients, residual = _ic_subspace._gradients(td, amplitudes, etf)
    scale = vib._WN*np.sqrt(vib._WN/(freq[idx]*nist.AMU2AU))
    g = np.einsum('max,ijax->ijm', normal[idx], gradients)*scale
    return dict(roots=roots, frequency=freq[idx], modes=normal[idx], mode_index=idx,
                all_frequencies=freq, mass=masses, hessian_asymmetry=asymmetry, etf=bool(etf),
                hamiltonian=np.diag([a[2]*vib._WN for a in amplitudes]), slopes=g,
                gradient_matrix=gradients, separation=separation,
                response_residual=max(err, residual), spin='singlet' if td.singlet else 'triplet',
                curvature_source='ground' if native else 'supplied',
                backend='cpu' if amplitudes[0][0] is np else 'gpu',
                coupling_model='tda' if amplitudes[0][-1] else 'td_metric')


def ic_dynamics_from_td(td, roots, time_fs, *, modes=None, hessian=None, mass=None, etf=True,
                        min_gap=0., cutoff=0., initial=None, spectral_backend='cpu', **options):
    """Propagate a TD-derived model. Integer initial labels are original one-based TD roots."""
    vibronic._check_backend(spectral_backend)
    model = ic_lvc_from_td(td, roots, modes=modes, hessian=hessian, mass=mass, etf=etf,
                           min_gap=min_gap, cutoff=cutoff)
    if isinstance(initial, Integral) and not isinstance(initial, bool):
        if initial not in model['roots']:
            raise ValueError('initial TD root must belong to roots')
        initial = model['roots'].index(initial)+1
    result = ic_dynamics(model['frequency'], time_fs, hamiltonian=model['hamiltonian'],
                         slopes=model['slopes'], initial=initial, backend=spectral_backend, **options)
    result.update(model)
    return result
