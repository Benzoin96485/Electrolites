"""Anharmonic vibrations from displaced analytic Hessians: VPT2, GVPT2, NEARIR (I13).

Force constants belong to dimensionless normal coordinates and are stored in
hartree. Dipole derivatives use the same coordinates and e bohr. Frequencies,
anharmonic constants and rotational constants of the public results are in
cm^-1, intensities in km/mol. See docs/M3_VPT2.md.
"""
from copy import copy
from itertools import combinations, permutations
from numbers import Integral, Real

import numpy as np
from pyscf.data import elements, nist

from ._anharmonic_states import CM, Transformed
from ._harmonic_modes import _internal, _normal_modes
from ._population import array_module, host, real_array
from ._vpt2_checkpoint import ForceFieldIncomplete, checkpoint as _checkpoint

__all__ = ['force_field', 'nearir', 'relax', 'resonances', 'scf_evaluator', 'vpt2', 'zero_point',
           'ForceFieldIncomplete']

DEGENERATE = 1/CM


def _number(x, name, minimum=0.):
    if not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x) or x < minimum:
        raise ValueError(f'{name} must be finite and at least {minimum}')
    return float(x)


def _mass(mol, mass):
    """Masses of the most abundant isotopes unless specified, in amu."""
    if mass is None:
        z = [elements.charge(mol.atom_pure_symbol(i)) for i in range(mol.natm)]
        mass = np.array([elements.COMMON_ISOTOPE_MASSES[i] for i in z])
    return mass


def _displaced(mf, coords):
    """Fresh SCF state at one geometry, preserving the original integration grids."""
    obj = mf.copy()
    obj.chkfile = None
    obj.scf_summary = {}
    # KS reset() clears grid data in place. SCF.copy() alone aliases these
    # objects, including the GPU integration cache and CPHF grids.
    for name in ('grids', 'nlcgrids', 'cphf_grids', '_numint'):
        if hasattr(mf, name):
            setattr(obj, name, copy(getattr(mf, name)))
    obj.reset(mf.mol.set_geom_(coords, unit='Bohr', inplace=False))
    obj.conv_tol = min(mf.conv_tol, 1e-11)
    obj.conv_tol_grad = min(mf.conv_tol_grad or 1e-8, 1e-8)
    obj.max_cycle = max(mf.max_cycle, 100)
    if array_module(mf.mo_coeff) is not np:
        # Tighten integral screening for GPU incremental builds. Otherwise
        # the energy may drift above 1e-12 Eh even with tiny orbital gradients.
        obj.direct_scf_tol = min(obj.direct_scf_tol, 1e-15)
    return obj


def scf_evaluator(mf, *, tol=1e-11, max_cycle=80):
    """Return coords -> (Hessian, atomic polar tensor, energy) for one SCF reference.

    The calls share the settings of mf and start from its density. Supports
    the references of the analytic VCD response: real RHF/RKS or UHF/UKS on
    the CPU or GPU, with LDA, GGA or global hybrid functionals.
    """
    from . import _vcd

    if not mf.converged:
        raise ValueError('a converged SCF reference is required')
    dm0 = mf.make_rdm1()

    def evaluate(coords):
        obj = _displaced(mf, coords)
        obj.kernel(dm0=dm0)
        if not obj.converged:
            raise RuntimeError('the SCF did not converge at a displaced geometry')
        tensors, h = _vcd.response(obj, True, tol, max_cycle)
        return h, tensors['apt'], float(obj.e_tot)

    return evaluate


def relax(mf, *, tol=1e-6, max_cycle=20):
    """Newton optimization with analytic Hessians. Returns a converged reference.

    Start near a minimum. The step excludes translations and rotations.
    """
    if not mf.converged or mf.mol.natm < 2:
        raise ValueError('a converged molecular reference with at least two atoms is required')
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    tol = _number(tol, 'tol', np.finfo(float).eps)
    mass = _mass(mf.mol, None)
    obj = mf
    for cycle in range(max_cycle+1):
        g = _force(obj)
        if abs(g).max() < tol:
            return obj
        if cycle == max_cycle:
            break
        mol = obj.mol
        h = host(obj.Hessian().kernel())
        w, c = _normal_modes(mol.atom_coords(), mass, _cartesian(h, mol.natm, 'Hessian'))
        if np.any(w <= 0):
            raise ValueError('the starting structure is not close to a minimum')
        c = c/np.repeat(np.sqrt(mass*nist.AMU2AU), 3)
        step = -((c @ g)/w**2) @ c
        step /= max(1., abs(step).max()/.2)
        dm = obj.make_rdm1()
        obj = _displaced(obj, mol.atom_coords()+step.reshape(-1, 3))
        obj.kernel(dm0=dm)
        if not obj.converged:
            raise RuntimeError('the SCF did not converge during the optimization')
    raise RuntimeError(f'maximum force {abs(g).max():.2g} after {max_cycle} steps')


def _cartesian(values, n, name):
    h = real_array(np, host(values), name)
    if h.shape == (n, n, 3, 3):
        h = h.transpose(0, 2, 1, 3).reshape(3*n, 3*n)
    if h.shape != (3*n, 3*n):
        raise ValueError(f'expected {name} in (atom,atom,xyz,xyz) or (3N,3N) order')
    if abs(h-h.T).max() > max(1e-6, 1e-3*abs(h).max()):
        raise ValueError(f'{name} must be symmetric')
    return .5*(h+h.T)


def _polar(values, n):
    """Coordinate index first, dipole component last, in atomic units."""
    p = real_array(np, host(values), 'polar tensor')
    if p.shape not in ((n, 3, 3), (3*n, 3)):
        raise ValueError('expected a polar tensor in (atom,xyz,xyz) or (3N,3) order')
    return p.reshape(3*n, 3)


def _force(mf):
    """Gradient (3N) without its rigid-body part, which only a grid can cause."""
    vib = _internal(mf.mol.atom_coords(), np.ones(mf.mol.natm))
    return host(mf.nuc_grad_method().kernel()).ravel() @ vib.T @ vib


def _rotor(coords, mass, modes, omega):
    """Coriolis constants and the inertia expansion in principal axes.

    modes holds orthonormal mass-weighted displacements (mode, atom, xyz).
    """
    m = mass*nist.AMU2AU
    r = coords-m @ coords/m.sum()
    inertia = np.einsum('a,ax,ax->', m, r, r)*np.eye(3)-np.einsum('a,ax,ay->xy', m, r, r)
    moment, axes = np.linalg.eigh(inertia)
    linear = moment[0] < 1e-6*moment[1]
    r, modes = r @ axes, modes @ axes
    zeta = np.cross(modes[:, None], modes[None]).sum(axis=2).transpose(2, 0, 1)
    # dI/dq, with Q = q / sqrt(omega).
    d = np.einsum('a,iax->iax', np.sqrt(m), modes)/np.sqrt(omega)[:, None, None]
    dot = 2*np.einsum('ax,iax->i', r, d)
    mix = np.einsum('ax,iay->xyi', r, d)
    di = dot*np.eye(3)[:, :, None]-mix-mix.transpose(1, 0, 2)
    use = [1, 2] if linear else [0, 1, 2]
    inv = np.zeros(3)
    inv[use] = 1/moment[use]
    # mu/2 through second order: 1/2I - dI/2I^2 + 3/8 dI I^-1 dI / I^2.
    first = np.array([-.5*di[x, x]*inv[x]**2 for x in use])
    second = np.array([.75*np.einsum('yi,yj,y->ij', di[x], di[x], inv)*inv[x]**2 for x in use])
    b = .5*inv[use]
    return dict(rotor='linear' if linear else 'nonlinear', axes=axes, moments=moment, zeta=zeta[use],
                rotational=b, inverse_inertia1=first, inverse_inertia2=second,
                watson=0. if linear else -.25*b.sum())


def _differences(sample, zero, step, extrapolate):
    """First and second central differences of a pair-valued displacement function."""
    def pair(h):
        plus, minus = sample(h), sample(-h)
        return (plus-minus)/(2*h), (plus+minus-2*zero)/h**2

    first, second = pair(step)
    if extrapolate:
        f2, s2 = pair(2*step)
        first, second = (4*first-f2)/3, (4*second-s2)/3
    return first, second


def force_field(ref, evaluate=None, *, mass=None, step=.05, extrapolate=False, pairs='degenerate',
                harmonic=None, gradient_tol=1e-5, checkpoint=None, max_new_points=None,
                evaluator_id=None):
    """Cubic and semiquartic force field and dipole surface around a minimum.

    ref is a converged SCF object, or a Mole with a custom evaluate function
    coords (bohr) -> (Hessian, atomic polar tensor or None, energy or None).
    The displacement step refers to dimensionless normal coordinates. Set
    extrapolate for a second step of twice the size. Constants with four
    different indices need extra Hessians for each pair of modes: pairs is
    'degenerate' (default), 'all', or a list of mode pairs. harmonic=(Hessian,
    polar tensor) takes the harmonic part from another level of theory.

    checkpoint points to a dedicated directory. Repeat a call with the
    same electronic model and reference to reuse completed Hessians.
    Increasing the pair set or enabling extrapolate adds just the missing
    points. max_new_points limits the number of new electronic evaluations
    and raises ForceFieldIncomplete if more are needed. Custom evaluate
    callbacks require an evaluator_id naming all model and state settings
    when checkpointing. See docs/M3_VPT2_RESTART.md.
    """
    mol = getattr(ref, 'mol', ref)
    n = mol.natm
    if hasattr(mol, 'lattice_vectors') or n < 2:
        raise ValueError('expected a molecule with at least two atoms')
    step = _number(step, 'step', 1e-4)
    gradient_tol = _number(gradient_tol, 'gradient_tol')
    if checkpoint is None and (max_new_points is not None or evaluator_id is not None):
        raise ValueError('max_new_points and evaluator_id require a checkpoint directory')
    custom = evaluate is not None
    if evaluate is None:
        if ref is mol:
            raise ValueError('pass a converged SCF object or an evaluate function')
        evaluate = scf_evaluator(ref)
        force = abs(_force(ref)).max()
        if harmonic is None and force > gradient_tol:
            raise ValueError(f'optimize the geometry first (maximum force {force:.2g} Eh/bohr)')
    mass = real_array(np, _mass(mol, mass), 'mass')
    if mass.shape != (n,) or np.any(mass <= 0):
        raise ValueError('expected one positive mass per atom')
    if harmonic is not None:
        harmonic = (_cartesian(harmonic[0], n, 'harmonic Hessian'), _polar(harmonic[1], n))
    args = mol, evaluate, mass, step, extrapolate, pairs, harmonic
    if checkpoint is None:
        return _build_field(*args, store=None)
    with _checkpoint(checkpoint, max_new_points, ref=ref, custom=custom, evaluator_id=evaluator_id,
                     mass=mass, step=step, harmonic=harmonic) as store:
        field = _build_field(*args, store=store)
        field['checkpoint'] = dict(path=str(store.root), new_points=store.new,
                                   reused_points=store.reused)
        return field


def _build_field(mol, evaluate, mass, step, extrapolate, pairs, harmonic, store):
    n = mol.natm
    coords = mol.atom_coords()

    def tensors(x):
        h, p, e = evaluate(x)
        if e is not None and (not isinstance(e, Real) or not np.isfinite(e)):
            raise ValueError('expected a finite energy or None')
        p = np.full((3*n, 3), np.nan) if p is None else _polar(p, n)
        return _cartesian(h, n, 'Hessian'), p, np.nan if e is None else e

    h0, p0, e0 = tensors(coords) if store is None else store.sample('centre', coords, tensors)
    href, pref = (h0, p0) if harmonic is None else harmonic
    has_dipole = np.isfinite(p0).all()
    if store is None:
        omega, modes = _normal_modes(coords, mass, href)
    else:
        omega, modes = store.modes(lambda: _normal_modes(coords, mass, href))
    if np.any(omega <= DEGENERATE):
        raise ValueError(f'not a minimum: lowest frequency {omega.min()*CM:.1f} cm^-1')
    m = len(omega)
    modes = modes.reshape(m, n, 3)
    rotor = _rotor(coords, mass, modes, omega)
    if m != 3*n-(5 if rotor['rotor'] == 'linear' else 6):
        raise ValueError('ambiguous linear geometry')
    # Cartesian displacement per unit of the dimensionless coordinate.
    d = (modes/np.sqrt(nist.AMU2AU*mass[:, None]*omega[:, None, None])).reshape(m, -1)

    def check_displaced(x):
        h, p, e = tensors(x)
        if np.isfinite(p).all() != has_dipole or np.isfinite(e) != np.isfinite(e0):
            raise ValueError('polar tensor and energy availability must be consistent')
        return h, p, e

    def displaced(direction, label):
        def sample(q):
            x = coords+q*(direction @ d).reshape(n, 3)
            if store is None:
                h, p, e = check_displaced(x)
            else:
                key = f'{label}_{round(q/step):+d}'
                h, p, e = store.sample(key, x, check_displaced)
            return np.concatenate([(d @ h @ d.T).ravel(), (d @ p).ravel(), [e]])
        return sample

    zero = np.concatenate([(d @ h0 @ d.T).ravel(), (d @ p0).ravel(), [e0]])
    unit = np.eye(m)
    first = np.empty((m, len(zero)))
    second = np.empty_like(first)
    for i in range(m):
        first[i], second[i] = _differences(displaced(unit[i], f'mode_{i}'), zero, step, extrapolate)
    curvature = second[:, -1]/omega
    if harmonic is None and np.any(abs(curvature-1) > .2):
        raise RuntimeError('energies and Hessians disagree along a mode: check the SCF state')

    def split(values):
        return values[:, :m*m].reshape(-1, m, m), values[:, m*m:-1].reshape(-1, m, 3)

    f3, mu2 = split(first)
    f4, mu3 = split(second)
    perm = [(0, 1, 2), (1, 0, 2), (2, 1, 0)]
    spread3 = max(abs(f3-f3.transpose(p)).max() for p in perm)
    cubic = sum(f3.transpose(p) for p in perm)/3
    # f4[i] = phi_iijk. Average the two estimates of phi_iijj.
    diag = np.einsum('ijj->ij', f4).copy()
    spread4 = abs(diag-diag.T).max()
    quartic = np.zeros((m,)*4)
    dipole3 = np.zeros((m, m, m, 3))

    def store4(*idx, value):
        for p in set(permutations(idx)):
            quartic[p] = value

    def store3(*idx, value):
        for p in set(permutations(idx)):
            dipole3[p] = value

    for i in range(m):
        for j in range(m):
            for k in range(j, m):
                store4(i, i, j, k, value=.5*(diag[i, j]+diag[j, i]) if j == k else f4[i, j, k])
            store3(i, i, j, value=mu3[i, j])
    if isinstance(pairs, str):
        if pairs not in ('degenerate', 'all'):
            raise ValueError("pairs is 'degenerate', 'all' or a list of mode pairs")
        pairs = [(i, j) for i, j in combinations(range(m), 2)
                 if pairs == 'all' or omega[j]-omega[i] < DEGENERATE]
    parsed = set()
    for pair in pairs:
        if (len(pair) != 2 or any(not isinstance(i, Integral) or isinstance(i, bool)
                                  or i < 0 or i >= m for i in pair) or pair[0] == pair[1]):
            raise ValueError('expected integer pairs of different modes')
        parsed.add(tuple(sorted(pair)))
    pairs = sorted(parsed)
    mixed4, mixed3 = {}, {}
    for i, j in pairs:
        # The second difference along (i+j)/sqrt(2) contains phi_ij.. once.
        sample = displaced((unit[i]+unit[j])/np.sqrt(2), f'pair_{i}_{j}')
        s = _differences(sample, zero, step, extrapolate)[1]
        a, b = split((s-.5*(second[i]+second[j]))[None])
        for k in range(m):
            if k not in (i, j):
                mixed3.setdefault(tuple(sorted((i, j, k))), []).append(b[0, k])
            for n4 in range(k+1, m):
                if len({i, j, k, n4}) == 4:
                    mixed4.setdefault(tuple(sorted((i, j, k, n4))), []).append(a[0, k, n4])
    for idx, value in mixed4.items():
        store4(*idx, value=np.mean(value))
    for idx, value in mixed3.items():
        store3(*idx, value=np.mean(value, axis=0))
    mu2 = .5*(mu2+mu2.transpose(1, 0, 2))
    return dict(omega=omega, frequency=omega*CM, cubic=cubic, quartic=quartic,
                coords=coords.copy(), atoms=mol.atom_charges(),
                dipole1=d @ pref, dipole2=mu2, dipole3=dipole3, displacement=d.reshape(m, n, 3),
                modes=modes, mass=mass, step=step, pairs=pairs, curvature=curvature,
                extrapolate=extrapolate, has_dipole=bool(has_dipole),
                cubic_spread=spread3*CM, quartic_spread=spread4*CM, **rotor)


def resonances(ff, window=200., martin=1.):
    """Fermi resonances w_i + w_j ~ w_k, including i = j.

    A term counts if the gap is below window and the fourth-order shift of a
    two-level model, W^4/gap^3, is at least martin (both in cm^-1). Gaps
    below 1 cm^-1 always count for nonzero force constants. Degenerate modes
    share W^2 summed over their set, so the choice of their axes is irrelevant.
    """
    window, martin = _number(window, 'window')/CM, _number(martin, 'martin')/CM
    w, f = ff['omega'], ff['cubic']
    order = np.argsort(w, kind='stable')
    label = np.empty(len(w), int)
    label[order] = np.r_[0, np.cumsum(np.diff(w[order]) > DEGENERATE)]
    size = np.bincount(label)
    terms, block = [], {}
    m = len(w)
    for i in range(m):
        for j in range(i, m):
            for k in range(m):
                if k in (i, j):
                    continue
                coupling = f[i, j, k]/(4 if i == j else np.sqrt(8))
                key = min(label[i], label[j]), max(label[i], label[j]), label[k]
                terms.append((i, j, k, coupling, key))
                block[key] = block.get(key, 0)+coupling**2/size[label[k]]
    out = []
    for i, j, k, coupling, key in terms:
        gap = w[i]+w[j]-w[k]
        strong = block[key]**2 >= martin*abs(gap)**3
        # At exact degeneracy even a tiny retained matrix element cannot
        # enter a zero denominator. Match the oscillator polynomial cutoff.
        degenerate = abs(gap) < DEGENERATE and abs(f[i, j, k]) > 1e-14
        if degenerate or (abs(coupling) > 1e-9 and abs(gap) < window and strong):
            out.append(dict(modes=(i, j, k), gap=gap*CM, coupling=coupling*CM))
    return out


def _ground_terms(ff, f2, total):
    """Vacuum corrections in Eh. Piccardo et al. (2015), Eq. 32 at a minimum."""
    w = ff['omega']
    # V3 acting on the vacuum creates one or three quanta. All permutations
    # contributing to the same one-quantum state add coherently.
    trace = np.einsum('iik->k', ff['cubic'])
    single = -(trace**2/w).sum()/32
    triple = -(f2/total).sum()/48
    weight = (w[:, None]-w)**2/(w[:, None]*w)
    coriolis = np.einsum('a,aij,ij->', ff['rotational'], ff['zeta']**2, weight)/8
    return dict(quartic=np.einsum('iijj->', ff['quartic'])/32, cubic=single+triple,
                coriolis=coriolis, watson=ff['watson'])


def _ground_result(w, parts):
    harmonic, shift = .5*w.sum()*CM, sum(parts.values())*CM
    return dict(zpe_harmonic=harmonic, zpe_shift=shift, zpe=harmonic+shift,
                zpe_terms={k: v*CM for k, v in parts.items()})


def zero_point(ff):
    """Resonance-free VPT2 zero-point energy of a force field in cm^-1.

    Return the harmonic energy, the anharmonic shift and its components,
    and their total. No excited-state matrix or dipole surface is needed.
    The inputs follow the conventions of ``force_field``.
    """
    data = {k: real_array(np, host(ff[k]), k)
            for k in ('omega', 'rotational', 'watson', 'zeta', 'cubic', 'quartic')}
    w = data['omega']
    if w.ndim != 1 or not len(w) or np.any(w <= 0):
        raise ValueError('zero_point needs a minimum with positive frequencies')
    m, b = len(w), data['rotational']
    if (b.ndim != 1 or data['zeta'].shape != (b.size, m, m) or data['watson'].ndim != 0
            or data['cubic'].shape != (m,)*3 or data['quartic'].shape != (m,)*4):
        raise ValueError('incompatible force-field or rotational tensor dimensions')
    total = w[:, None, None]+w[:, None]+w
    return _ground_result(w, _ground_terms(data, data['cubic']**2, total))


def _constants(ff, flagged):
    """x_ij and the resonance-free zero-point energy by the closed formulas.

    Partial fractions separate the denominators w_i + w_j - w_k, so a
    flagged term drops out alone.
    """
    w, f, q = ff['omega'], ff['cubic'], ff['quartic']
    m = len(w)
    keep = np.ones((m, m, m), bool)
    for r in flagged:
        i, j, k = r['modes']
        keep[i, j, k] = keep[j, i, k] = False
    total = w[:, None, None]+w[:, None]+w
    diff = w[:, None, None]+w[:, None]-w       # w_i + w_j - w_k
    inv = np.divide(1, diff, out=np.zeros_like(diff), where=keep & (abs(diff) > 1e-12))
    f2 = f**2
    # Sum over ordered roles of the third mode.
    x = np.einsum('iijj->ij', q)-np.einsum('iik,jjk,k->ij', f, f, 1/w)
    roles = 1/total-inv+inv.transpose(0, 2, 1)+inv.transpose(2, 0, 1)
    x -= .5*np.einsum('ijk,ijk->ij', f2, roles)
    ratio = w[:, None]/w
    x = .25*x + np.einsum('a,aij,ij->ij', ff['rotational'], ff['zeta']**2, ratio+ratio.T)
    c = np.einsum('iik->ik', f)
    own = np.array([2/w+.5*(1/(2*w[i]+w)-inv[i, i]) for i in range(m)])
    x[np.diag_indices(m)] = (np.einsum('iiii->i', q)-(c**2*own).sum(axis=1))/16
    return x, _ground_terms(ff, f2, total)


def _intensity(energy, moment):
    """Integrated molar absorption in km/mol from hartree and e bohr."""
    unit = np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/3000
    return 2*unit*energy*np.einsum('...x,...x->...', moment, moment)


def _label(occ):
    return ' + '.join(f'{c if c > 1 else ""}v{i}' for i, c in enumerate(occ) if c) or 'ground'


def _eigenstates(t):
    """Energies above the vacuum in hartree and labelled GVPT2 columns."""
    e, c = np.linalg.eigh(t.h[1:, 1:])
    # Order the levels by their dominant harmonic state.
    rank = np.argsort(-(c**2).max(axis=0))
    owner = -np.ones(len(e), int)
    free = np.ones(len(e), bool)
    for s in rank:
        owner[s] = np.argmax(np.where(free, c[:, s]**2, -1))
        free[owner[s]] = False
    order = np.argsort(owner)
    e, c = e[order]-t.h[0, 0], c[:, order]
    c *= np.sign(np.diag(c)+1e-300)
    return e, c


def vpt2(ff, *, window=200., martin=1., shift=1., quanta=2):
    """Second-order vibrational levels, intensities and rotational constants.

    With window=0 this is VPT2 without resonance treatment, apart from exact
    degeneracies. Otherwise the flagged Fermi terms leave the perturbation
    sums and enter an effective Hamiltonian over all states with at most
    quanta (2 or 3) quanta (GVPT2). It also keeps second-order couplings K
    between levels within window if K^2/gap reaches shift (cm^-1). The
    couplings of degenerate levels are always kept.
    """
    if not isinstance(quanta, Integral) or quanta not in (2, 3):
        raise ValueError('quanta must be 2 or 3')
    shift = _number(shift, 'shift')/CM
    flagged = resonances(ff, window, martin)
    x, parts = _constants(ff, flagged)
    t = Transformed(ff, flagged, int(quanta), window/CM, shift)
    w, occ = ff['omega'], t.basis.occ[:t.basis.nf]
    level = t.h.diagonal()-t.h[0, 0]
    moment = t.moments() if ff.get('has_dipole', True) else np.full((len(occ), 3), np.nan)
    e, c = _eigenstates(t)
    mu = c.T @ np.nan_to_num(moment[1:])
    mixed = np.isnan(moment[1:, 0]).astype(float) @ c**2
    mu[mixed > .5] = np.nan
    deperturbed = dict(energy=level[1:]*CM, moment=moment[1:],
                       intensity=_intensity(level[1:], moment[1:]))
    n = len(w)
    b0 = t.rotational(0)
    trace = np.einsum('iik->k', ff['cubic'])
    coupling = [(tuple(occ[i]), tuple(occ[j]), (t.h[i, j])*CM)
                for i, j in zip(*np.nonzero(np.triu(t.h, 1))) if abs(t.h[i, j])*CM > 1e-3]
    return dict(harmonic=w*CM, x=x*CM, resonances=flagged, couplings=coupling,
                **_ground_result(w, parts),
                states=occ[1:], labels=[_label(s) for s in occ[1:]], energy=e*CM, vectors=c,
                moment=mu, intensity=_intensity(e, mu), fundamentals=e[:n]*CM,
                deperturbed=deperturbed, incomplete=[_label(occ[i]) for i in t.incomplete],
                harmonic_intensity=_intensity(w, ff['dipole1']/np.sqrt(2)),
                rotational_e=ff['rotational']*CM, rotational_0=b0*CM,
                alpha=np.array([b0-t.rotational(i+1) for i in range(n)])*CM,
                mean_q=-trace/(4*w))


def nearir(ff, *, all_modes=False):
    """Overtone and combination intensities with semidiagonal cubic constants.

    Frequencies stay harmonic. The moments include the second dipole
    derivatives and first-order mechanical anharmonicity from cubic constants
    with at most two different modes: every phi_iik for the overtone of i,
    and phi_iij, phi_ijj for a combination. This follows the semidiagonal
    approximation with a separate small-denominator guard.
    all_modes=True adds phi_ijk with three different modes. Compact fields
    from nearir_xtb.force_field store only cubic_ijj[k,i] = phi_kii.
    """
    if not ff.get('has_dipole', True):
        raise ValueError('NEARIR requires displaced polar tensors')
    w, f = ff['omega'], ff.get('cubic')
    if f is None:
        if all_modes and len(w) > 2:
            raise ValueError('all_modes requires a full cubic force field')
        semi = real_array(np, host(ff['cubic_ijj']), 'cubic_ijj')
        if semi.shape != (len(w), len(w)):
            raise ValueError('expected a square cubic_ijj indexed by the normal modes')
    rows = []
    for i in range(len(w)):
        for j in range(i, len(w)):
            third = np.arange(len(w)) if all_modes or i == j else np.array([i, j])
            gap = w[i]+w[j]-w[third]
            if f is not None:
                force = f[i, j, third]
            elif i == j:
                force = semi[:, i]
            else:
                force = np.array([semi[j, i], semi[i, j]])
            if np.any((abs(gap) < 10/CM) & (abs(force) > 1e-9)):
                raise ValueError(f'resonant denominator for modes {i} and {j}: use vpt2')
            safe = np.where(abs(gap) < 10/CM, np.inf, gap)
            scale = .5*force*(1/safe-1/(w[i]+w[j]+w[third]))
            mu = .5*(ff['dipole2'][i, j]+scale @ ff['dipole1'][third])
            rows.append((i, j, mu/np.sqrt(2) if i == j else mu))
    energy = np.array([w[i]+w[j] for i, j, _ in rows])
    mu = np.array([r[2] for r in rows])
    return dict(modes=[r[:2] for r in rows], energy=energy*CM, moment=mu, intensity=_intensity(energy, mu))
