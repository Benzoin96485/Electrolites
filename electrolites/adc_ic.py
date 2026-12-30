"""Local linear vibronic models for isolated valence EE-ADC(2) manifolds.

Zero-based ADC roots, Cartesian derivatives in Eh/bohr, oscillator energies
in cm^-1, propagation time in fs. The connection transports the occupied
and virtual indices of singles and doubles. It omits derivatives of the
correlated intermediate states. See docs/M3_ADC_IC.md before interpreting
the local model or its intergroup couplings.
"""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import (_adc_connection as connection, _vibronic as vib, adc_ee,
               adc_vibration, nonradiative, vibrations, vibronic)
from ._population import host

__all__ = ['blocks', 'transport', 'stencil', 'lvc', 'dynamics', 'subspace']


def _frame(adc, roots, verify_count, root_tol, z_tol, min_gap):
    if roots is None:
        raise ValueError('specify an electronic manifold')
    a = connection.prepare(adc, roots, verify_count=verify_count, root_tol=root_tol, z_tol=z_tol)
    gap = connection._separation(a.energies, a.indices, a.dimension, min_gap, a.residual)
    return a, gap


def _blocks(a, gap, etf):
    gradients, ref, z, err = connection.gradients(a, etf)
    return dict(roots=a.indices, spin=a.spin, backend=a.backend, etf=bool(etf),
                coupling_model='adc2_labels', separation=gap, root_residual=a.residual,
                z_residual=z, orbital_residual=err, rank_verified=a.verify_count,
                singles_weight=a.singles, reference_energy=a.reference_energy,
                reference_gradient=ref, gradient_matrix=gradients,
                hamiltonian=np.diag(a.energies[list(a.indices)]*vib._WN))


def blocks(adc, roots, *, etf=True, min_gap=0., verify_count=True, root_tol=1.e-7, z_tol=1.e-10):
    """Analytic matrix of total derivatives for one selected manifold.

    Use a completed adc_ee.solve result and distinct zero-based root
    indices. Include every degenerate partner and a higher buffer state.
    min_gap is a floor on the external separation in cm^-1. Interior
    gaps are never divided out. With etf=True, use the symmetric AO
    metric connection. False includes the antisymmetric AO motion.
    """
    return _blocks(*_frame(adc, roots, verify_count, root_tol, z_tol, min_gap), etf)


def transport(adc, other, roots, *, other_roots=None, etf=True, min_gap=0.,
              min_overlap=.8, orbital_threshold=.8, ambiguity_tol=.05,
              verify_count=True, root_tol=1.e-7):
    """Locally align a displaced EE manifold with its reference.

    Displaced columns are right-multiplied by rotation. Omit other_roots
    to select by total projection on the reference group. The singular
    values and the largest competing projection onto the omitted states
    test continuity. hamiltonian contains the rotated relative energies
    in cm^-1, total_hamiltonian includes the MP2 energy in hartree.
    """
    a, gap = _frame(adc, roots, verify_count, root_tol, 1.e-10, min_gap)
    b = connection.prepare(other, None, verify_count=verify_count, root_tol=root_tol, z_tol=1.e-10)
    result = connection.align(a, b, other_roots, etf=etf, min_gap=min_gap, min_overlap=min_overlap,
                              orbital_threshold=orbital_threshold, ambiguity_tol=ambiguity_tol)
    result.update(reference_separation=gap, rank_verified=a.verify_count, spin=a.spin,
                  backend=a.backend, other_backend=b.backend, root_residual=a.residual,
                  other_root_residual=b.residual, coupling_model='adc2_labels')
    return result


def _displaced(a, mol, root_tol, z_tol):
    """Each perturbed point starts from the original HF determinant."""
    triplet = a.spin == 'triplet'
    auxbasis = getattr(a.adc.with_df, 'auxbasis', None)
    if a.adc.with_df is not None and auxbasis is None:
        raise ValueError('specify the ADC auxiliary basis before displacing fitted roots')
    mf = adc_vibration._reference(a.mf.to_rhf() if triplet else a.mf, mol)
    other = adc_ee.solve(mf, len(a.energies), gpu=a.backend == 'gpu', triplet=triplet,
                         frozen=a.frozen[0] if a.spin != 'uhf' else a.frozen,
                         auxbasis=auxbasis,
                         verify_count=a.verify_count, tol_residual=min(root_tol, 1.e-9))
    # adc_ee.solve has just counted and completed the window if requested.
    return connection.prepare(other, None, verify_count=False, root_tol=root_tol, z_tol=z_tol)


def _stencil(a, directions, step, order, etf, min_gap, min_overlap, orbital_threshold,
             ambiguity_tol, root_tol, z_tol):
    step = vibrations._positive(step, 'step')
    if not isinstance(order, Integral) or order not in (2, 4):
        raise ValueError('use difference order 2 or 4')
    xyz = a.mol.atom_coords()
    cartesian = directions is None
    if cartesian:
        directions = np.eye(xyz.size).reshape(-1, *xyz.shape)
    else:
        directions = vibrations._real(directions, 'directions')
        if directions.shape == xyz.shape:
            directions = directions[None]
        if (directions.ndim != 3 or directions.shape[1:] != xyz.shape
                or not len(directions) or not np.all(directions.any(axis=(1, 2)))):
            raise ValueError('use nonzero (atom, xyz) directions')
    weights = (.5,) if order == 2 else (2./3, -1./12)
    k = len(a.indices)
    center = np.diag(a.reference_energy+a.energies[list(a.indices)])
    g = np.zeros((k, k, len(directions)))
    dref = np.zeros_like(directions)
    samples = []
    for j, vector in enumerate(directions):
        for m, weight in enumerate(weights, start=1):
            for sign in (-1, 1):
                t = sign*m*step
                moved = a.mol.set_geom_(xyz+t*vector, unit='Bohr', inplace=False)
                try:
                    b = _displaced(a, moved, root_tol, z_tol)
                    info = connection.align(a, b, None, etf=etf, min_gap=min_gap, min_overlap=min_overlap,
                                            orbital_threshold=orbital_threshold, ambiguity_tol=ambiguity_tol)
                    ref, z, err = b.evaluate()
                except Exception as exc:
                    raise RuntimeError(f'EE-ADC displacement {j}, t={t:g} failed ({exc})') from exc
                g[..., j] += (sign*weight/step)*(info.pop('total_hamiltonian')-center)
                dref[j] += (sign*weight/step)*ref
                samples.append(dict(direction=j, step=t, root_residual=b.residual,
                                    z_residual=z, orbital_residual=err, **info))
                del b
    data = dict(roots=a.indices, spin=a.spin, etf=bool(etf), coupling_model='adc2_labels',
                step=step, order=order, samples=tuple(samples),
                rank_verified=a.verify_count, backend=a.backend,
                min_orbital_overlap=min(s['orbital_overlap'] for s in samples),
                max_leakage=max(s['max_leakage'] for s in samples))
    if cartesian:
        h, _, asymmetry = vibrations._inputs(a.mol, dref.reshape(xyz.size, xyz.size), None)
        data.update(gradient_matrix=g.reshape(k, k, *xyz.shape), reference_hessian=h,
                    hessian_asymmetry=asymmetry)
    else:
        data.update(directions=directions, directional_matrix=g, reference_gradient_derivative=dref)
    return data


def stencil(adc, roots, directions=None, *, step=.002, order=2, etf=True, min_gap=0.,
            min_overlap=.98, orbital_threshold=.98, ambiguity_tol=.05, verify_count=True,
            root_tol=1.e-7, z_tol=1.e-10):
    """Differentiate transported energies and matched MP2 gradients by displacement.

    Supply one direction or a stack of directions with trailing shape
    (atom, xyz). A step h in bohr multiplies the supplied vector directly.
    Omit directions to form all Cartesian entries and the MP2 Hessian.
    Every HF and ADC problem is reconverged and matched to the center.
    """
    a, _ = _frame(adc, roots, verify_count, root_tol, z_tol, min_gap)
    return _stencil(a, directions, step, order, etf, min_gap, min_overlap, orbital_threshold,
                    ambiguity_tol, root_tol, z_tol)


def _modes(mol, hessian, mass, modes, cutoff):
    h, masses, asymmetry = vibrations._inputs(mol, hessian, mass)
    freq, normal = vibrations._modes(mol, h, masses)
    cutoff = vib._nonnegative(cutoff, 'cutoff')
    if modes is None:
        if not cutoff and np.any(freq <= 0.):
            raise ValueError('unstable modes, select stable modes or use a positive cutoff')
        modes = np.flatnonzero(freq > cutoff)
    elif isinstance(modes, Integral):
        modes = (modes,)
    if (not isinstance(modes, (list, tuple, np.ndarray)) or np.ndim(modes) != 1 or not len(modes)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(freq)
                   or freq[i] <= cutoff for i in modes) or len(set(modes)) != len(modes)):
        raise ValueError('choose distinct zero-based modes above the cutoff')
    idx = np.asarray(modes, dtype=int)
    return dict(frequency=freq[idx], all_frequencies=freq, modes=normal[idx], mass=masses,
                mode_index=idx, hessian_asymmetry=asymmetry)


def lvc(adc, roots, *, hessian=None, mass=None, modes=None, cutoff=0., etf=True, min_gap=0.,
        verify_count=True, root_tol=1.e-7, z_tol=1.e-10, step=.002, order=2):
    """Build a local Hamiltonian and slopes on common harmonic modes.

    Supply a Cartesian Hessian in hartree/bohr^2, or omit it to compute
    the matching MP2 Hessian with stencil(). Frequencies and vertical
    Hamiltonian are in cm^-1, slopes per dimensionless displacement.
    """
    a, gap = _frame(adc, roots, verify_count, root_tol, z_tol, min_gap)
    data = _blocks(a, gap, etf)
    if hessian is None:
        scan = _stencil(a, None, step, order, etf, min_gap, .98, .98, .05, root_tol, z_tol)
        hessian = scan['reference_hessian']
        delta = abs(scan['gradient_matrix']-data['gradient_matrix'])
        data.update(curvature_source='mp2', stencil=scan, stencil_error=float(delta.max()))
    else:
        data['curvature_source'] = 'supplied'
    data.update(_modes(a.mol, hessian, mass, modes, cutoff))
    if 'stencil' in data:
        data['hessian_asymmetry'] = data['stencil']['hessian_asymmetry']
    scale = vib._WN*np.sqrt(vib._WN/(data['frequency']*nist.AMU2AU))
    data['slopes'] = np.einsum('max,ijax->ijm', data['modes'], data['gradient_matrix'])*scale
    return data


def dynamics(adc, roots, time_fs, *, levels, hessian=None, mass=None, modes=None, cutoff=0.,
             etf=True, min_gap=0., verify_count=True, root_tol=1.e-7, z_tol=1.e-10,
             step=.002, order=2, initial=None, spectral_backend='cpu', **options):
    """Propagate an ADC linear model using nonradiative.ic_dynamics.

    An integral initial selects a zero-based ADC root in roots. An initial
    vector, density or packet uses the supplied root order. Set levels
    to the number of oscillator levels per mode. Electronic
    response and the propagation backend are chosen independently.
    """
    vibronic._check_backend(spectral_backend)
    if isinstance(initial, Integral) and not isinstance(initial, bool):
        ids = connection._indices(roots, len(connection._excited(adc).E))
        if initial not in ids:
            raise ValueError('initial ADC root must belong to roots')
        initial = ids.index(initial)+1
    model = lvc(adc, roots, hessian=hessian, mass=mass, modes=modes, cutoff=cutoff,
                etf=etf, min_gap=min_gap, verify_count=verify_count, root_tol=root_tol,
                z_tol=z_tol, step=step, order=order)
    out = nonradiative.ic_dynamics(model['frequency'], time_fs, hamiltonian=model['hamiltonian'],
                                   slopes=model['slopes'], initial=initial, levels=levels,
                                   backend=spectral_backend, **options)
    out.update(model)
    return out


def subspace(adc, initial, final, *, hessian=None, mass=None, modes=None, cutoff=0.,
             etf=True, min_gap=0., verify_count=True, root_tol=1.e-7, z_tol=1.e-10,
             step=.002, order=2, levels=None, spectral_backend='cpu', **options):
    """Perturbative IC between separated groups in the transported label model.

    Without levels use nonradiative.ic_subspace with centroid gradients.
    Supply levels for nonradiative.ic_vibronic, retaining all intragroup
    linear slopes. The intergroup derivative connection uses only external
    gaps. It is a local effective coupling, not a full ISR derivative.
    """
    vibronic._check_backend(spectral_backend)
    omega = host(connection._excited(adc).E)
    n = len(omega)
    initial, final = (connection._indices(group, n) for group in (initial, final))
    if set(initial).intersection(final):
        raise ValueError('initial and final groups must be disjoint')
    delta = omega[None, list(initial)]-omega[list(final), None]
    limit = max(1.e-7, vib._nonnegative(min_gap, 'min_gap')/vib._WN)
    if np.min(abs(delta)) <= limit:
        raise ValueError('keep initial and final groups separated, including degenerate partners')
    if 'initial_frequency' in options or 'duschinsky' in options:
        raise ValueError('the ADC local model uses common harmonic modes')
    if levels is not None and 'e00' in options:
        raise ValueError('e00 applies only to the centroid model')
    model = lvc(adc, initial+final, hessian=hessian, mass=mass, modes=modes, cutoff=cutoff,
                etf=etf, min_gap=min_gap, verify_count=verify_count, root_tol=root_tol,
                z_tol=z_tol, step=step, order=order)
    if np.min(abs(delta)) <= 10*model['root_residual']:
        raise ValueError('separation is too small for the ADC residual')
    n = len(initial)
    h, slopes = model['hamiltonian'], model['slopes']
    hi, hf = h[:n, :n], h[n:, n:]
    ei, ef = hi.diagonal(), hf.diagonal()
    gi, gf = slopes[:n, :n], slopes[n:, n:]
    freq = model['frequency']
    cross = model['gradient_matrix'][n:, :n]
    d = cross/delta[:, :, None, None]
    nac = np.einsum('max,fiax->fim', model['modes'], d)/np.sqrt(nist.AMU2AU)
    if levels is None:
        ki, kf = (-x.trace()/(len(x)*freq) for x in (gi, gf))
        shift = .5*freq @ (ki**2-kf**2)
        gap = ei.mean()-ef.mean()-shift
        e00 = options.pop('e00', None)
        if e00 is None:
            e00 = gap
        result = nonradiative.ic_subspace(freq, ki-kf, e00, nac, initial_offsets=np.diag(ei-ei.mean()),
                                           final_offsets=np.diag(ef-ef.mean()),
                                           backend=spectral_backend, **options)
        result.update(surface_model='centroid_gradients', predicted_e00=gap,
                      initial_relaxation=.5*freq @ ki**2, final_relaxation=.5*freq @ kf**2,
                      initial_displacement=ki, final_displacement=kf)
    else:
        result = nonradiative.ic_vibronic(freq, nac, initial_hamiltonian=hi, final_hamiltonian=hf,
                                           initial_slopes=gi, final_slopes=gf, levels=levels,
                                           backend=spectral_backend, **options)
        result['surface_model'] = 'linear_vibronic'
    for label, indices, slope in (('initial', slice(n), gi), ('final', slice(n, None), gf)):
        result[label+'_gradient_matrix'] = model['gradient_matrix'][indices, indices]
        traceless = slope-np.eye(len(slope))[:, :, None]*slope.trace()/len(slope)
        result[label+'_slope_rms'] = np.linalg.norm(traceless, axis=(0, 1))/np.sqrt(len(slope))
    result.update(model, initial=initial, final=final, initial_energies=ei, final_energies=ef,
                  initial_slopes=gi, final_slopes=gf, nac=nac, cartesian_label_derivative=d,
                  coupling_gap=delta*vib._WN, transition_gradient=cross,
                  separation=min(model['separation'], float(abs(delta).min()*vib._WN)))
    return result
