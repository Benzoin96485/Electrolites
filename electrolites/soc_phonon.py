"""Spin–phonon vertices of spin-projected unrestricted TDA multiplets.

The trial basis moves with the nuclei. Parallel transport the selected
mixed manifold using actual many-electron overlaps before differencing.
See docs/M3_PROJECTED_SPIN_PHONON.md.
"""
from dataclasses import dataclass, field, replace
from numbers import Integral

import numpy as np
from pyscf import gto
from pyscf.data import nist

from . import _soc_multiplets as sm
from . import magrelax
from ._magrelax_kinetics import _scalar
from ._magrelax_derivatives import differentiate
from ._population import array_module, host
from ._soc_projection import _flat, _inputs, _spinor_coeff
from .soc_magnetism import MagneticMultiplets, _backend

__all__ = ['Frame', 'Alignment', 'Derivatives', 'frame', 'from_space',
           'wavefunction_overlap', 'align', 'derivatives']

_CM = nist.HARTREE2WAVENUMBER


@dataclass(frozen=True)
class Frame:
    """Electronic snapshot with packed orbital and CIS coefficients.

    Each spin-free output root stores its linear combination of *input*
    columns. The projector is applied inside the overlap integral.
    """
    result: MagneticMultiplets
    mol: object = field(repr=False)
    _coeff: tuple = field(repr=False)
    _c0: object = field(repr=False)
    _x: object = field(repr=False)
    _somf_spec: object = field(default=None, repr=False)
    _xc: str | None = field(default=None, repr=False)

    def with_interactions(self, interactions):
        """Change the zero-field state interaction on this geometry."""
        return replace(self, result=self.result.with_interactions(interactions))


def from_space(space, states=(), *, lower=(), higher=(), **options):
    """Project selected states from a solved MultipletSpace, retaining a snapshot."""
    if not isinstance(space, sm.MultipletSpace):
        raise TypeError('expected a solved multiplet space')
    if options.pop('magnetic', True) is not True:
        raise ValueError('a spin-phonon frame requires magnetic=True')
    q = space.project(states, lower=lower, higher=higher, magnetic=True, **options)
    *_, c0, x = _inputs(space, states, lower, higher, q.metadata['degeneracy_tol'],
                        q.metadata['energy_model'], allow_reference=True)
    b = array_module(x).asarray(q.transform.T)
    spec = None
    if q.metadata['method'] == 'zeff':
        charges = options['zeff']
        if isinstance(charges, dict):
            charges = [charges[space._mol.atom_pure_symbol(i)] for i in range(space._mol.natm)]
        spec = tuple(map(float, charges))
    elif q.metadata['method'].startswith('ri'):
        spec = repr(options.get('auxbasis', 'def2-universal-jfit'))
    return Frame(q, space._mol.copy(), tuple(c.copy() for c in space._coeff),
                 b @ c0, (b @ _flat(x)).reshape(len(q.roots), *x.shape[1:]), spec)


def frame(mf, states=(), *, lower=(), higher=(), collinear='col', samples=20,
          root_tol=1.e-7, canonical_tol=1.e-5, **options):
    """Build a magnetic projection from a converged real UHF or UKS reference.

    The options follow soc_response.projected_multiplets. Only selected
    generators are kept after solving the requested TDA sectors.
    """
    changes = [k for k, roots in ((0, states), (-1, lower), (1, higher)) if np.size(roots)]
    if not changes and options.get('spin_spin') is None:
        raise ValueError('select excited roots or request spin_spin for an isolated reference')
    space = sm._snapshot(mf, changes, collinear, samples, root_tol, canonical_tol)
    result = from_space(space, states, lower=lower, higher=higher, **options)
    return replace(result, _xc=getattr(mf, 'xc', None))


def _svd(a, xp):
    if xp is np:
        return xp.linalg.svd(a, full_matrices=False)
    import cupyx
    with cupyx.errstate(linalg='raise'):
        return xp.linalg.svd(a, full_matrices=False)


def _minors(s, xp):
    """Products omitting one and two singular values, with no divisions."""
    n = len(s)
    omit = xp.broadcast_to(s, (n, n)).copy()
    ii = xp.arange(n)
    omit[ii, ii] = 1.
    ones = xp.ones((n, 1))
    prefix = xp.concatenate((ones, xp.cumprod(omit[:, :-1], axis=1)), axis=1)
    suffix = xp.concatenate((xp.cumprod(omit[:, :0:-1], axis=1)[:, ::-1], ones), axis=1)
    two = prefix*suffix
    two[ii, ii] = 0.
    return omit.prod(axis=1), two


def _cis(f, a, x, b, y, xp):
    """Overlap between singles expansions in two nonorthogonal spinor bases.

    The occupied overlap U diag(s) V^T is diagonalized first. A single
    row and column replacement can repair up to two zero singular values.
    In the paired basis all surviving minors are products of the remaining
    singular values. Retain the sign of the occupied orbital rotations.
    """
    o = x.shape[1]
    u, s, vh = _svd(f[:o, :o], xp)
    sign = xp.linalg.slogdet(u @ vh)[0]
    p, pairs = _minors(s, xp)
    x, y = u.T @ x, vh @ y
    xc = x @ (f[o:, :o] @ vh.T)
    yb = y @ (u.T @ f[:o, o:]).T
    dx, dy = xc.diagonal(axis1=1, axis2=2), yb.diagonal(axis1=1, axis2=2)
    val = s.prod()*a[:, None]*b
    val += (dx @ p)[:, None]*b + a[:, None]*(dy @ p)
    val += _flat(x*p[:, None]) @ _flat(y @ f[o:, o:].T).T
    val += (dx @ pairs) @ dy.T - _flat(xc*pairs) @ _flat(yb).T
    return sign*val


def _spins(frame):
    return np.array([frame.result.labels[i][1] for i in frame.result._starts])


def _check(frame):
    if not isinstance(frame, Frame) or not isinstance(frame.result, MagneticMultiplets):
        raise TypeError('expected a projected spin-phonon Frame')


def _overlap(reference, displaced, device, rows):
    """Spin-scalar, one-angle SU(2) projection at unequal geometries."""
    _check(reference)
    _check(displaced)
    a, b = reference, displaced
    if a.mol.nelec != b.mol.nelec:
        raise ValueError('cross-geometry electron numbers or reference spins differ')
    xp = _backend(device, a.result.metadata.get('backend', 'cpu'))
    convert = host if xp is np else xp.asarray

    def columns(frame):
        return _spinor_coeff(tuple(map(convert, frame._coeff)), frame.mol.nelec, xp)

    ca, cb = columns(a), columns(b)
    ao = xp.asarray(gto.intor_cross('int1e_ovlp', a.mol, b.mol))
    # Rotating only the right spinors also keeps the determinant sign of
    # independent occupied orbital rephasings in the two SCF calculations.
    diag = ca.T @ xp.kron(xp.eye(2), ao) @ cb
    flip = ca.T @ xp.kron(xp.asarray([[0., -1.], [1., 0.]]), ao) @ cb
    a0, x, b0, y = map(convert, (a._c0, a._x, b._c0, b._x))
    sa, sb = _spins(a), _spins(b)
    same = xp.asarray(sa[:, None] == sb)
    top = xp.zeros(same.shape)
    points = max(a.result.metadata['points'], b.result.metadata['points'])
    for node, weight in zip(*np.polynomial.legendre.leggauss(points)):
        c, s = np.sqrt(.5*(1+node)), np.sqrt(.5*(1-node))
        kernel = _cis(c*diag+s*flip, a0, x, b0, y, xp)
        top += same*kernel*xp.asarray(.5*weight*(2*sb+1)*c**(2*sb))

    def indices(q):
        _, spin, m = np.asarray(q.labels).T
        return np.cumsum(spin == m)-1, m

    i, ma = indices(a.result)
    j, mb = indices(b.result)
    block = top[xp.asarray(i[:, None]), xp.asarray(j)]*xp.asarray(ma[:, None] == mb)
    mixed = xp.asarray(a.result.vectors[:, rows]).conj().T @ block @ xp.asarray(b.result.vectors)
    return host(top), host(mixed)


def wavefunction_overlap(reference, displaced, *, device='auto'):
    """Full mixed-state overlap <reference|displaced>, returned on the host."""
    return _overlap(reference, displaced, device, slice(None))[1]


def _window(q, first, levels, tol):
    if (not isinstance(first, Integral) or isinstance(first, bool)
            or not 0 <= first < len(q.energies)):
        raise ValueError('first must be a zero-based mixed level')
    if levels is None:
        levels = len(q.energies)-first
    if (not isinstance(levels, Integral) or isinstance(levels, bool) or levels < 2
            or first+levels > len(q.energies)):
        raise ValueError('levels must select at least two available mixed states')
    stop, e = first+levels, q.levels_cm
    if (first and e[first]-e[first-1] <= tol) or (stop < len(e) and e[stop]-e[stop-1] <= tol):
        raise ValueError('reference window splits a degenerate group')
    return np.arange(first, stop)


def _select(q, overlap, tol):
    """Track the whole manifold, retaining complete displaced degeneracies."""
    n = len(overlap)
    if overlap.shape[1] < n:
        raise ValueError('displaced manifold has too few levels')
    order = np.argsort(q.energies, kind='stable')
    scores = (abs(overlap[:, order])**2).sum(axis=0)
    e = q.levels_cm[order]
    starts = np.r_[0, 1+np.flatnonzero(np.diff(e) > tol)]
    counts = np.diff(np.r_[starts, len(e)])
    # The trace of the projector on a group is invariant to any unitary
    # rotation of its eigenstates. Individual scores need not be.
    weights = np.repeat(np.add.reduceat(scores, starts)/counts, counts)
    rank = np.argsort(-weights, kind='stable')
    if n < len(order) and weights[rank[n-1]]-weights[rank[n]] < 1.e-12:
        raise ValueError('ambiguous tracking or a split displaced degenerate group')
    return order[np.sort(rank[:n])]


def _positive_cosine(value, name):
    if _scalar(value, name) > 1.:
        raise ValueError(f'{name} cannot exceed one')


def _validate(reference, levels, first, minimum_overlap, minimum_root_overlap, degenerate_cm):
    _check(reference)
    _positive_cosine(minimum_overlap, 'minimum_overlap')
    if minimum_root_overlap is not None:
        _positive_cosine(minimum_root_overlap, 'minimum_root_overlap')
    _scalar(degenerate_cm, 'degenerate_cm', zero=True)
    rows = _window(reference.result, first, levels, degenerate_cm)
    if reference.mol.nelectron % 2 and (first % 2 or len(rows) % 2):
        raise ValueError('reference window must contain complete Kramers pairs')
    return rows


def _compatible(a, b):
    if not np.array_equal(a.mol.atom_charges(), b.mol.atom_charges()):
        raise ValueError('displaced frame must preserve atomic numbers and order')
    if a._xc != b._xc:
        raise ValueError('displaced frame changed XC functional or its specification')
    if a._somf_spec != b._somf_spec:
        raise ValueError('displaced frame changed effective charges or SOMF auxiliary basis')
    x, y = a.mol, b.mol
    if (x.cart != y.cart or x.nbas != y.nbas or any(
            x.bas_atom(i) != y.bas_atom(i) or x.bas_angular(i) != y.bas_angular(i)
            or not np.array_equal(x.bas_exp(i), y.bas_exp(i))
            or not np.array_equal(x.bas_ctr_coeff(i), y.bas_ctr_coeff(i))
            for i in range(x.nbas))):
        raise ValueError('displaced frame changed the orbital basis')
    for key in ('method', 'reference_model', 'density_fit', 'collinear', 'samples',
                'energy_model', 'spin_spin', 'ssc_g_factor', 'interactions'):
        left = a.result.metadata.get(key, 'soc' if key == 'interactions' else None)
        right = b.result.metadata.get(key, 'soc' if key == 'interactions' else None)
        if left != right:
            raise ValueError(f'displaced electronic model changed {key}')


def _adjoint_average(x):
    return .5*(x+x.conj().swapaxes(-1, -2))


def _stationary(frame, indices):
    """Offset-free Rayleigh quotients reduce noise in small ZFS differences."""
    q = frame.result
    u = q.vectors[:, indices]
    hu = q.hamiltonian @ u
    if not np.allclose(hu, u*q.energies[indices], atol=1.e-9, rtol=0.):
        raise ValueError('inconsistent eigensystem in the projected frame')
    e = (u.conj()*hu).sum(axis=0).real
    e = (e-e[0])*_CM
    if frame.mol.nelectron % 2:
        if len(e) % 2 or np.any(abs(e[1::2]-e[::2]) > 1.e-7):
            raise ValueError('retained manifold must contain complete Kramers pairs')
        e = np.repeat(e.reshape(-1, 2).mean(axis=1), 2)
    if np.any(np.diff(e) < -1.e-7):
        raise ValueError('inconsistent eigenvalues in the projected frame')
    return np.maximum.accumulate(e-e[0])


def _moment(q, u, origin):
    z = q.angular_momentum(origin)+nist.G_ELECTRON*q.spin
    return _adjoint_average(u.conj().T @ z @ u)


def _term(op, u):
    part = u.conj().T @ op @ u
    part -= np.eye(len(part))*np.trace(part)/len(part)
    return _adjoint_average(part)*_CM


def _interaction_terms(frame, vectors, h):
    q = frame.result
    mode = q.metadata.get('interactions', 'soc')
    so = _term(q.soc, vectors) if mode != 'ssc' else np.zeros_like(h)
    ss = _term(q.ssc, vectors) if mode != 'soc' else np.zeros_like(h)
    # Each time-even component on an isolated Kramers pair is scalar.
    # Remove only roundoff left by centering this two-state block.
    if frame.mol.nelectron % 2 and len(h) == 2:
        if max(abs(so).max(), abs(ss).max()) > 1.e-7:
            raise ValueError('time-even operator splits an isolated Kramers pair')
        so.fill(0.)
        ss.fill(0.)
    return so, ss


@dataclass(frozen=True)
class Alignment:
    """One trial expressed in the selected mixed reference basis.

    Energy terms are traceless in cm^-1, moment is L+g_e S. indices are
    zero-based displaced levels in increasing energy order. rotation is
    the polar factor of the selected reference-to-trial overlap.
    """
    hamiltonian_cm: np.ndarray
    spin_free_cm: np.ndarray
    soc_cm: np.ndarray
    ssc_cm: np.ndarray
    moment: np.ndarray
    indices: np.ndarray
    rotation: np.ndarray
    singular_values: np.ndarray
    root_singular_values: np.ndarray


def align(reference, displaced, *, levels=None, first=0, minimum_overlap=.9,
          minimum_root_overlap=.9, degenerate_cm=1.e-6, origin=None, device='auto'):
    """Parallel transport a complete group of magnetic sublevels.

    first and levels select a contiguous reference window. Displaced
    levels are selected by projection onto that whole window. By default
    the spin-free root spaces are also required to retain their ranks
    and principal cosines. See docs/M3_PROJECTED_SPIN_PHONON.md.
    """
    rows = _validate(reference, levels, first, minimum_overlap, minimum_root_overlap, degenerate_cm)
    _check(displaced)
    _compatible(reference, displaced)
    q = displaced.result
    top, mixed = _overlap(reference, displaced, device, rows)
    roots = np.zeros(len(top))
    roots[:min(top.shape)] = np.linalg.svd(top, compute_uv=False)
    if roots[0] > 1.+1.e-7:
        raise ValueError('noncontractive spin-free overlap, check frame conditioning')
    if minimum_root_overlap is not None:
        if not np.array_equal(np.sort(_spins(reference)), np.sort(_spins(displaced))):
            raise ValueError('displaced spin-free ranks changed')
        if roots[-1] < minimum_root_overlap*(1.-1.e-12):
            raise ValueError(f'lost spin-free root space (minimum overlap {roots[-1]:.8g})')
    columns = _select(q, mixed, degenerate_cm)
    u, cos, vh = np.linalg.svd(mixed[:, columns])
    if cos[-1] < minimum_overlap*(1.-1.e-12) or cos[0] > 1.+1.e-7:
        raise ValueError(f'lost mixed subspace (minimum overlap {cos[-1]:.8g})')
    rotation = u @ vh
    e = _stationary(displaced, columns)
    h = _adjoint_average((rotation*(e-e.mean())) @ rotation.conj().T)
    vectors = q.vectors[:, columns] @ rotation.conj().T
    so, ss = _interaction_terms(displaced, vectors, h)
    return Alignment(h, h-so-ss, so, ss, _moment(q, vectors, origin), columns, rotation, cos, roots)


@dataclass(frozen=True)
class Derivatives:
    """Magnetic relaxation model, contributions and tracking diagnostics.

    spin_free_cm + soc_cm + ssc_cm gives model.coupling_cm. All terms
    include the zero-point amplitude. correction_cm and moment_correction
    give the change from central to extrapolated derivatives, if used.
    With quadratic=True, the three curvatures sum to model.quadratic_cm.
    The pair diagnostics follow pair_modes and pair_samples, retaining
    both overlap checks and the selected levels at every mixed corner.
    """
    model: magrelax.SpinPhononModel
    spin_free_cm: np.ndarray
    soc_cm: np.ndarray
    ssc_cm: np.ndarray
    modes: np.ndarray
    zero_point_bohr: np.ndarray
    samples: np.ndarray
    overlaps: np.ndarray
    root_overlaps: np.ndarray
    indices: np.ndarray
    correction_cm: np.ndarray | None
    moment_correction: np.ndarray | None
    spin_free_curvature_cm: np.ndarray | None = None
    soc_curvature_cm: np.ndarray | None = None
    ssc_curvature_cm: np.ndarray | None = None
    pair_modes: np.ndarray | None = None
    pair_samples: np.ndarray | None = None
    pair_overlaps: np.ndarray | None = None
    pair_root_overlaps: np.ndarray | None = None
    pair_indices: np.ndarray | None = None


def derivatives(reference, hessian, evaluate, *, levels=None, first=0, modes=None, mass=None,
                step=.01, extrapolate=False, minimum_overlap=.9, minimum_root_overlap=.9,
                degenerate_cm=1.e-6, origin=None, device='auto', quadratic=False):
    """Differentiate H and L+g_e S along molecular zero-point displacements.

    Supply a Frame, a Hessian in Hartree/bohr^2 and a callback evaluate(mol)
    returning a new Frame at the displaced geometry. Modes are zero-based,
    after rigid projection. step is a fraction of the zero-point amplitude.
    extrapolate=True uses a five-point stencil. origin is fixed in bohr if
    supplied, otherwise it follows the center of nuclear charge.
    quadratic=True computes diagonal and mixed second derivatives
    over the selected modes and retains the same tracking checks.
    """
    rows = _validate(reference, levels, first, minimum_overlap, minimum_root_overlap, degenerate_cm)
    if not isinstance(extrapolate, bool):
        raise ValueError('extrapolate must be a boolean')
    if not callable(evaluate):
        raise TypeError('evaluate must be a callable returning a Frame')
    h = _scalar(step, 'step')
    q = reference.result
    _backend(device, q.metadata.get('backend', 'cpu'))
    e = _stationary(reference, rows)
    op = _moment(q, q.vectors[:, rows], origin)
    nu, z = magrelax.displacements(reference.mol, hessian, mass=mass)
    xyz = reference.mol.atom_coords()
    center = None
    if quadratic:
        h0 = np.diag(e-e.mean()).astype(complex)
        so, ss = _interaction_terms(reference, q.vectors[:, rows], h0)
        center = np.concatenate(([h0, so, ss], op))

    def evaluate_at(delta):
        coords = xyz+delta
        mol = reference.mol.set_geom_(coords, unit='Bohr', inplace=False)
        trial = evaluate(mol)
        _check(trial)
        if (trial.mol.natm != reference.mol.natm
                or not np.allclose(trial.mol.atom_coords(), coords, atol=1.e-9, rtol=0.)):
            raise ValueError('the callback must preserve displaced geometries and orientation')
        p = align(reference, trial, levels=len(rows), first=first, origin=origin,
                  minimum_overlap=minimum_overlap, minimum_root_overlap=minimum_root_overlap,
                  degenerate_cm=degenerate_cm, device=device)
        data = np.concatenate(([p.hamiltonian_cm, p.soc_cm, p.ssc_cm], p.moment))
        return data, p.singular_values, p.root_singular_values, p.indices

    st = differentiate(z, modes, h, extrapolate, quadratic, center, evaluate_at)
    dh, so, ss = st.derivative[:, 0], st.derivative[:, 1], st.derivative[:, 2]
    w = ddm = sf2 = so2 = ss2 = None
    checks = (None, None, None)
    if quadratic:
        d2 = st.curvature
        w, so2, ss2, ddm = d2[:, :, 0], d2[:, :, 1], d2[:, :, 2], d2[:, :, 3:]
        sf2 = w-so2-ss2
        checks = st.pair_diagnostics
    model = magrelax.SpinPhononModel(e, nu[st.modes], dh, op, st.derivative[:, 3:], w, ddm)
    return Derivatives(model, dh-so-ss, so, ss, st.modes, z[st.modes], st.samples,
                       *st.diagnostics, st.correction[:, 0] if extrapolate else None,
                       st.correction[:, 3:] if extrapolate else None, sf2, so2, ss2,
                       st.pair_modes, st.pair_samples, *checks)
