"""Zero-point and thermal vibrational averages of body-fixed properties (I13).

Normal coordinates q are dimensionless, the harmonic energies and cubic
derivatives are in hartree. See docs/M3_VIBRATIONAL_AVERAGE.md for the
order of the expansion, electronic backends and rotational approximation.
"""
from collections.abc import Mapping

import numpy as np
from pyscf.data import nist

from . import anharmonic as an
from ._harmonic_modes import _internal, _normal_modes
from ._population import host, real_array

__all__ = ['moments', 'average', 'average_surfaces', 'dipole', 'surfaces', 'scf_surfaces']

_KB = nist.BOLTZMANN/nist.HARTREE2J
_PROPERTIES = ('dipole', 'efg', 'shielding', 'spin_spin', 'hfc', 'g_tensor', 'polarizability')


def _array(value, name, shape=None):
    a = host(value)
    if not a.size or a.dtype.kind not in 'fiuc':
        raise ValueError(f'{name} must be a nonempty numeric array')
    if shape is not None and a.shape != shape:
        raise ValueError(f'expected {name} of shape {shape}, got {a.shape}')
    return real_array(np, a, name)


def _omega(ff):
    w = _array(ff.get('omega'), 'omega')
    if w.ndim != 1 or np.any(w <= 0):
        raise ValueError('omega must be a vector of positive harmonic energies in hartree')
    return w


def _log_inertia1(ff, m):
    if ff.get('rotor') != 'nonlinear':
        raise ValueError('classical rotation requires a nonlinear rotor')
    if 'log_inertia1' in ff:
        return _array(ff['log_inertia1'], 'log_inertia1', (m,))
    # B_a = 1/(2 I_a) in the equilibrium principal frame. Only the trace
    # of I^{-1} dI enters, so degeneracy of principal moments is harmless.
    b = _array(ff.get('rotational'), 'rotational', (3,))
    if np.any(b <= 0):
        raise ValueError('rotational constants must be positive')
    db = _array(ff.get('inverse_inertia1'), 'inverse_inertia1', (3, m))
    return -(db/b[:, None]).sum(axis=0)


def moments(ff, temperature=0., *, rotation=False, rotor_options=None):
    """Mean displacements and diagonal second moments in dimensionless q.

    ff is an anharmonic.force_field or a compact field from scf_surfaces.
    Only omega and cubic (or cubic_ijj[i,j] = phi[i,j,j]) enter for pure
    vibration. temperature in K can be a scalar or a vector. A vector adds
    a leading temperature axis to the output. rotation=True adds the leading
    classical centrifugal term for nonlinear molecules. rotation='quantum'
    uses free rigid-rotor populations for linear or nonlinear molecules.
    rotor_options can set rtol, max_j and spin (SpinStatistics) for the
    latter calculation. For a single odd mode, spin statistics condition
    both the rotor and the oscillator on their exchange symmetry.
    """
    w = _omega(ff)
    m = len(w)
    if 'cubic_ijj' in ff:
        f = _array(ff['cubic_ijj'], 'cubic_ijj', (m, m))
    else:
        f = np.einsum('ijj->ij', _array(ff.get('cubic'), 'cubic', (m, m, m)))
    t = _array(temperature, 'temperature')
    if t.ndim > 1 or np.any(t < 0):
        raise ValueError('expected a nonnegative temperature or vector of temperatures in K')
    quantum = isinstance(rotation, str) and rotation == 'quantum'
    if not quantum and not isinstance(rotation, (bool, np.bool_)):
        raise ValueError("rotation must be a boolean or 'quantum'")
    if rotor_options is not None and (not quantum or not isinstance(rotor_options, Mapping)
                                      or not set(rotor_options) <= {'rtol', 'max_j', 'spin'}):
        raise ValueError("rotor_options can set rtol, max_j and spin for rotation='quantum'")
    kt = t[..., None]*_KB
    x = np.full(t.shape+(m,), np.inf)
    np.divide(.5*w, kt, out=x, where=kt > 0)
    square = .5/np.tanh(x)
    centrifugal = np.zeros_like(square)
    out = dict(temperature=t, square=square)
    if quantum:
        from . import vibrational_rotor
        rotor = out['rotor'] = vibrational_rotor.response(ff, t, **(rotor_options or {}))
        centrifugal = rotor['centrifugal']
        if 'spin' in rotor and len(rotor['rotational']) == 3:
            k = rotor['spin'].odd_mode
            if k is None:
                raise ValueError('spin statistics for a top require one identified odd_mode')
            if abs(f[k]).max() > 1.e-12+1.e-4*abs(f).max():
                raise ValueError('cubic terms break odd-mode exchange symmetry')
            # Even levels v=2n have <q²> = 1/2 + 2/(exp(2ω/kT)-1).
            # The odd ladder starts one quantum higher.
            square[..., k] = 1./np.tanh(2*x[..., k])-.5+rotor['odd_vibration_fraction']
            if rotor['spin'].vibrational_parity == 'thermal':
                # The odd-ladder indicator lies in [0,1], so the omitted
                # population bounds the change of its expectation.
                error = np.zeros_like(square)
                error[..., k] = rotor['partition_tail']
                out['square_error'] = error
                out['mean_error'] = rotor['centrifugal_error']+.5*(error @ abs(f).T)/w
    elif rotation:
        centrifugal = .5*kt*_log_inertia1(ff, m)/w
    vibrational = -.5*(square @ f.T)/w
    out.update(vibrational=vibrational, centrifugal=centrifugal, mean=vibrational+centrifugal)
    return out


def average(ff, equilibrium, first, second, temperature=0., *, rotation=False, rotor_options=None):
    """Average a scalar, vector or tensor in its input units and fixed frame.

    first[i] and second[i] are dP/dq_i and d²P/dq_i² at equilibrium.
    Pass only the diagonal in the two mode indices of the latter. All
    property axes follow the mode axis. The returned 'value' includes
    equilibrium. The correction is the sum of 'electrical', 'mechanical'
    and 'centrifugal', or the sum of 'by_mode' over the mode axis.
    See moments for the rotation settings. With rotation='quantum' the
    'rotor' entry reports thermal moments and convergence diagnostics.
    'centrifugal_error' bounds only the effect of the J cutoff, in the
    same units as the input observable. With spin statistics, rotor_error
    also accounts for thermal mixing of the odd oscillator's parity.
    """
    q = moments(ff, temperature, rotation=rotation, rotor_options=rotor_options)
    return _contract(q, equilibrium, first, second)


def average_surfaces(ff, properties, temperature=0., *, rotation=False, rotor_options=None):
    """Contract all diagonal property surfaces with one set of thermal moments.

    properties is a mapping returned by surfaces or scf_surfaces with
    mixed=False. Each returned entry has the same format as average().
    Quantum calculations share the nested rotor diagnostics.
    """
    _values(properties)
    for prop in properties.values():
        if not isinstance(prop, Mapping) or set(prop) != {'equilibrium', 'first', 'second'}:
            raise ValueError('each property must provide equilibrium, first and second')
    q = moments(ff, temperature, rotation=rotation, rotor_options=rotor_options)
    return {name: _contract(q, **prop) for name, prop in properties.items()}


def _contract(q, equilibrium, first, second):
    p = _array(equilibrium, 'equilibrium')
    shape = (q['mean'].shape[-1],)+p.shape
    p1 = _array(first, 'first', shape)
    p2 = _array(second, 'second', shape)
    axes = (...,)+(None,)*p.ndim
    electrical = .5*q['square'][axes]*p2
    mechanical = q['vibrational'][axes]*p1
    centrifugal = q['centrifugal'][axes]*p1
    by_mode = electrical+mechanical+centrifugal
    mode_axis = q['temperature'].ndim
    correction = by_mode.sum(axis=mode_axis)
    out = dict(temperature=q['temperature'], equilibrium=p, by_mode=by_mode,
               electrical=electrical.sum(axis=mode_axis), mechanical=mechanical.sum(axis=mode_axis),
               centrifugal=centrifugal.sum(axis=mode_axis), correction=correction, value=p+correction)
    if 'rotor' in q:
        out['rotor'] = q['rotor']
        out['centrifugal_error'] = (q['rotor']['centrifugal_error'][axes]*abs(p1)).sum(
            axis=mode_axis)
        if 'spin' in q['rotor']:
            out['rotor_error'] = out['centrifugal_error']
            if 'mean_error' in q:
                out['rotor_error'] = (q['mean_error'][axes]*abs(p1)
                                      + .5*q['square_error'][axes]*abs(p2)).sum(axis=mode_axis)
    return out


def dipole(ff, equilibrium, temperature=0., *, rotation=False, rotor_options=None):
    """Reuse an existing anharmonic.force_field dipole surface, in e bohr."""
    if not ff.get('has_dipole', False):
        raise ValueError('the force field has no dipole surface')
    m = len(_omega(ff))
    d2 = _array(ff['dipole2'], 'dipole2', (m, m, 3))
    return average(ff, _array(equilibrium, 'equilibrium', (3,)), ff['dipole1'],
                   np.einsum('iix->ix', d2), temperature, rotation=rotation,
                   rotor_options=rotor_options)


def _directions(ff, coords):
    w = _omega(ff)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError('expected Cartesian coordinates in (atom, xyz) order')
    if 'coords' in ff and not np.allclose(
            _array(ff['coords'], 'coords', coords.shape), coords, atol=1e-8, rtol=0):
        raise ValueError('equilibrium coordinates differ from the force field')
    d = _array(ff.get('displacement'), 'displacement', (len(w),)+coords.shape)
    if 'mass' in ff:
        mass = _array(ff['mass'], 'mass', (len(coords),))
        if np.any(mass <= 0):
            raise ValueError('expected positive masses in amu')
        # Older full force fields omit equilibrium coordinates. Check mode
        # normalization and Eckart constraints in the supplied molecular frame.
        modes = (d*np.sqrt(w[:, None, None]*nist.AMU2AU*mass[:, None])).reshape(len(w), -1)
        v = _internal(coords, mass)
        if (len(v) != len(w)
                or not np.allclose(modes @ modes.T, np.eye(len(w)), rtol=0, atol=1e-7)
                or not np.allclose(modes @ v.T @ v, modes, rtol=0, atol=1e-7)):
            raise ValueError('inconsistent normal modes, masses or equilibrium frame')
    return d


def _stencil(step, extrapolate):
    if not isinstance(extrapolate, (bool, np.bool_)):
        raise ValueError('extrapolate must be a boolean')
    return an._number(step, 'step', 1e-4)


def _values(values):
    if (not isinstance(values, Mapping) or not values or
            not all(isinstance(k, str) and k for k in values)):
        raise ValueError('expected a nonempty mapping of names to real properties')
    return values


def _sample(coords, d, measure, step, extrapolate, mixed):
    # A single evaluation supplies every property at each geometry, including
    # in the five-point stencil. Copy before a callback can reuse its buffers.
    center = {k: _array(v, k).copy() for k, v in measure(coords.copy()).items()}
    zero = np.concatenate([v.ravel() for v in center.values()])

    def sample(q):
        values = measure(coords+q*direction)
        if values.keys() != center.keys():
            raise ValueError('property names changed at a displaced geometry')
        return np.concatenate([_array(values[k], k, v.shape).ravel() for k, v in center.items()])

    first = np.empty((len(d), len(zero)))
    second = np.empty_like(first)
    for i, direction in enumerate(d):
        first[i], second[i] = an._differences(sample, zero, step, extrapolate)
    if mixed:
        # Equal lengths on (i+j)/sqrt(2) and (i-j)/sqrt(2) keep the
        # finite-step mixed derivatives covariant under either mode flip.
        full = np.empty((len(d),)+second.shape)
        for i, di in enumerate(d):
            full[i, i] = second[i]
            for j in range(i):
                direction = (di+d[j])/np.sqrt(2)
                plus = an._differences(sample, zero, step, extrapolate)[1]
                direction = (di-d[j])/np.sqrt(2)
                minus = an._differences(sample, zero, step, extrapolate)[1]
                full[i, j] = full[j, i] = .5*(plus-minus)
        second = full
    out, begin = {}, 0
    for k, v in center.items():
        shape = (len(d),)+v.shape
        end = begin+v.size
        out[k] = dict(equilibrium=v, first=first[:, begin:end].reshape(shape),
                      second=second[..., begin:end].reshape(second.shape[:-1]+v.shape))
        begin = end
    return out


def surfaces(ff, coords, evaluate, *, step=.05, extrapolate=False, mixed=False):
    """Sample several properties along existing modes without building a new force field.

    evaluate(coords in bohr) must return a mapping of names to real arrays
    or scalars in one fixed frame. Returns a mapping of names to keyword
    arguments for average(ff, **surface). step is dimensionless. Extrapolate
    adds ±2*step to eliminate the leading second-order truncation error.
    mixed=True returns the full (mode, mode, ...) Hessian needed for
    vibrational_resonance, using additional mode-pair displacements.
    """
    step = _stencil(step, extrapolate)
    if not isinstance(mixed, (bool, np.bool_)):
        raise ValueError('mixed must be a boolean')
    coords = _array(coords, 'coords')
    d = _directions(ff, coords)
    return _sample(coords, d, lambda x: _values(evaluate(x)), step, extrapolate, mixed)


def _property_function(properties, options):
    if callable(properties):
        if options is not None:
            raise ValueError('options only apply to built-in properties')
        return properties
    names = (properties,) if isinstance(properties, str) else tuple(properties)
    if not names or any(k not in _PROPERTIES for k in names) or len(names) != len(set(names)):
        raise ValueError(f'choose distinct properties from {_PROPERTIES}')
    if options is None:
        options = {}
    if (not isinstance(options, Mapping) or not set(options).issubset(names)
            or not all(isinstance(v, Mapping) and 'dm' not in v for v in options.values())):
        raise ValueError('options must map requested names to keyword arguments without fixed dm')

    def evaluate(mf):
        from . import efg_hfc, epr_response, multipole, nmr

        values = {}
        for name in names:
            kw = options.get(name, {})
            if name == 'dipole':
                values[name] = multipole.moments(mf, **kw)['dipole']
            elif name == 'efg':
                values[name] = [site['V'] for site in efg_hfc.efg(mf, **kw)]
            elif name == 'hfc':
                values[name] = [site['A'] for site in efg_hfc.hfc(mf, **kw)]
            elif name == 'shielding':
                values[name] = nmr.shielding(mf, **kw)['total']
            elif name == 'spin_spin':
                values[name] = nmr.spin_spin(mf, **kw)['J']['total']
            elif name == 'g_tensor':
                values[name] = epr_response.g_tensor(mf, **kw).g
            elif name == 'polarizability':
                kw = {'velocity': False, **kw}
                values[name] = multipole.polarizability(mf, **kw)['dipole_dipole']
        return values

    return evaluate


def _gradient(mf):
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    return _array(grad.kernel(), 'gradient', (mf.mol.natm, 3)).ravel()


def _compact_field(mf, mass, gradient, gradient_tol):
    mol = mf.mol
    coords = mol.atom_coords()
    n = mol.natm
    mass = _array(an._mass(mol, mass), 'mass', (n,))
    if np.any(mass <= 0):
        raise ValueError('expected one positive mass per atom')
    v = _internal(coords, np.ones(n))
    force = abs(gradient @ v.T @ v).max()
    if force > gradient_tol:
        raise ValueError(f'optimize the geometry first (maximum force {force:.2g} Eh/bohr)')
    h = an._cartesian(mf.Hessian().kernel(), n, 'Hessian')
    w, modes = _normal_modes(coords, mass, h)
    if np.any(w <= an.DEGENERATE):
        raise ValueError(f'not a minimum: lowest frequency {w.min()*an.CM:.1f} cm^-1')
    modes = modes.reshape(len(w), n, 3)
    d = modes/np.sqrt(nist.AMU2AU*mass[:, None]*w[:, None, None])
    # Only d log(det I)/dq is needed. Avoid all pairwise Coriolis tensors.
    r = coords-mass @ coords/mass.sum()
    rr = (mass[:, None]*r).T @ r
    inertia = np.trace(rr)*np.eye(3)-rr
    eig = np.linalg.eigvalsh(inertia)
    linear = eig[0] < 1e-6*eig[1]
    if len(w) != 3*n-(5 if linear else 6):
        raise ValueError('ambiguous linear geometry')
    ff = dict(omega=w, frequency=w*an.CM, mass=mass.copy(), coords=coords,
              atoms=mol.atom_charges(), displacement=d, modes=modes,
              rotor='linear' if linear else 'nonlinear')
    if not linear:
        inv = np.linalg.inv(inertia)
        grad = 2*mass[:, None]*(np.trace(inv)*r-r @ inv)
        ff['log_inertia1'] = np.einsum('ax,iax->i', grad, d)
    return ff


def scf_surfaces(mf, properties=('dipole',), *, options=None, ff=None, mass=None, step=.05,
                 extrapolate=False, gradient_tol=1e-5, mixed=False):
    """Return (field, surfaces) from one shared set of displaced SCFs.

    Use a converged molecular RHF/RKS or UHF/UKS reference at a minimum.
    With ff=None one harmonic Hessian and 2*m+1 gradients (4*m+1 with
    extrapolation) give a compact field. Passing an existing force field
    skips all gradients and Hessians and allows a different property level
    at the same coordinates. The field determines the isotopic masses.

    properties may be a name, a sequence of names ('dipole', 'efg',
    'shielding', 'spin_spin', 'hfc', 'g_tensor', 'polarizability'), or a
    callable mf -> mapping. options maps built-in names to keyword arguments
    for the respective electronic property functions. See surfaces for the
    step convention and average for contraction of each returned surface.
    With an existing force field, mixed=True also samples mode pairs and
    returns full property Hessians for vibrational_resonance.
    """
    from .multipole import _reference

    step = _stencil(step, extrapolate)
    if not isinstance(mixed, (bool, np.bool_)):
        raise ValueError('mixed must be a boolean')
    if mixed and ff is None:
        raise ValueError('mixed derivatives require a supplied force field')
    gradient_tol = an._number(gradient_tol, 'gradient_tol')
    evaluate = _property_function(properties, options)
    _reference(mf, 1e-10, 80)
    mol = mf.mol
    if (mol.natm < 2 or mol.symmetry or hasattr(mf, 'field_components')
            or getattr(mf, 'with_df', None) is not None):
        raise NotImplementedError('use a molecule without symmetry, external fields or density fitting')
    if mf.istype('UHF') and tuple(host(mf.mo_occ).sum(axis=1)) != tuple(mol.nelec):
        raise ValueError('set the molecular spin to match the unrestricted occupations')
    coords = mol.atom_coords()
    build = ff is None
    if not build:
        if mass is not None:
            raise ValueError('a supplied force field fixes the masses')
        if 'atoms' in ff and not np.array_equal(ff['atoms'], mol.atom_charges()):
            raise ValueError('atom identities differ from the force field')
        d = _directions(ff, coords)
    dm = mf.make_rdm1()

    def solve(x):
        obj = an._displaced(mf, x)
        obj.conv_tol_grad = min(obj.conv_tol_grad, 1e-9)
        obj.direct_scf_tol = min(obj.direct_scf_tol, 1e-15)
        obj.kernel(dm0=dm)
        if not obj.converged:
            raise RuntimeError('SCF did not converge while sampling the property surface')
        return obj

    # A common SCF tolerance at the center and ±h is particularly important
    # for second differences. No new SCF is run for another observable.
    center = solve(coords)
    if build:
        g0 = _gradient(center)
        ff = _compact_field(center, mass, g0, gradient_tol)
        d = ff['displacement']
        project = d.reshape(len(d), -1)

    energy, force = object(), object()

    def measure(x):
        obj = center if np.array_equal(x, coords) else solve(x)
        values = dict(_values(evaluate(obj)))
        if build:
            values[energy] = obj.e_tot
            values[force] = project @ (g0 if obj is center else _gradient(obj))
        return values

    out = _sample(coords, d, measure, step, extrapolate, mixed)
    if build:
        # Differentiating g_i twice along j gives phi_ijj. This matrix
        # generally is not symmetric in i and j.
        curvature = out.pop(energy)['second']/ff['omega']
        if np.any(abs(curvature-1) > .2):
            raise RuntimeError('energies and Hessian disagree along a mode: check the SCF state')
        grad = out.pop(force)
        gc = np.diag(grad['first'])/ff['omega']
        if np.any(abs(gc-1) > .2):
            raise RuntimeError('gradients and Hessian disagree along a mode: check the SCF state')
        ff.update(cubic_ijj=grad['second'].T.copy(), curvature=curvature,
                  gradient_curvature=gc, step=step, extrapolate=extrapolate)
    return ff, out
