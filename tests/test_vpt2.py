"""VPT2/GVPT2: exact oscillator matrices, exact triatomic levels, limits and stored references."""
import json
from itertools import permutations

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation
from scipy.special import eval_jacobi, roots_jacobi

from benchmarks.vpt2 import DATA, reference, sign_diagnostic
from benchmarks.vpt2_zpe import ARCHIVE, band_control, decode, vacuum, x_control
from electrolites import anharmonic as an
from electrolites._anharmonic_states import (CM, Basis, Transformed, _quartic, angular_momentum,
                                             polynomial)

REF = json.loads(DATA.read_text())
AMU = 1822.888486


# Random polynomial Hamiltonians

def _symmetric(rng, m, n, scale):
    t = rng.normal(size=(m,)*n)*scale
    return np.mean([t.transpose(p) for p in permutations(range(n))], axis=0)


def _random(omega, seed=5):
    rng = np.random.default_rng(seed)
    m = len(omega)
    z = rng.normal(size=(3, m, m))*.4
    b = np.array([1e-4, 5e-5, 3e-5])
    axis = np.array([1, .5, -.3])
    return dict(omega=np.array(omega), cubic=_symmetric(rng, m, 3, 1e-3),
                quartic=_symmetric(rng, m, 4, 3e-4), zeta=z-z.transpose(0, 2, 1),
                rotational=b, watson=-.25*b.sum(), dipole1=rng.normal(size=(m, 3))*.1,
                dipole2=_symmetric(rng, m, 2, .02)[..., None]*axis,
                dipole3=_symmetric(rng, m, 3, .004)[..., None]*axis,
                inverse_inertia1=np.zeros((3, m)), inverse_inertia2=np.zeros((3, m, m)))


def _scaled(ff, s):
    order = dict(cubic=1, quartic=2, rotational=2, watson=2, dipole2=1, dipole3=2)
    return {k: v*s**order.get(k, 0) for k, v in ff.items()}


def _exact(ff, quanta=9):
    b = Basis(len(ff['omega']), quanta)
    n = b.nf
    h = np.diag((b.occ[:n]+.5) @ ff['omega']) + polynomial(b, ff['cubic'])[:n].toarray()
    h += _quartic(b, ff['quartic']) + ff['watson']*np.eye(n)
    for be, z in zip(ff['rotational'], ff['zeta']):
        p = angular_momentum(b, z, ff['omega'])
        h += be*(p.T @ p).toarray()
    e, c = np.linalg.eigh(h)
    mu = [sum(polynomial(b, ff[k][..., x]) for k in ('dipole1', 'dipole2', 'dipole3'))[:n]
          for x in range(3)]
    return e*CM, np.array([c.T @ (m @ c[:, 0]) for m in mu]).T


def test_closed_formulas_match_matrix_elements():
    ff = _random([.005, .0093, .0121, .017])
    for window in (0, 3000.):
        flagged = an.resonances(ff, window, 0.)
        assert bool(flagged) == bool(window)
        x, parts = an._constants(ff, flagged)
        t = Transformed(ff, flagged, 3, window/CM, 1.)
        n = t.basis.occ[:t.basis.nf]
        level = n @ ff['omega'] + np.einsum('si,ii->s', n**2+n, x)
        for i in range(4):
            for j in range(i):
                level += x[i, j]*(n[:, i]*n[:, j]+.5*(n[:, i]+n[:, j]))
        np.testing.assert_allclose(t.h.diagonal()-t.h[0, 0], level, atol=1e-14, rtol=0.)
        assert t.h[0, 0] == pytest.approx(sum(parts.values()), abs=1e-14)


@pytest.mark.parametrize('detuning', [-2.e-4, 0., 2.e-4])
def test_zero_point_single_type_ii(detuning):
    """Only the state |111> can be reached by a pure q0 q1 q2 perturbation."""
    a, b = .0052, .0089
    c = a+b+detuning
    ff = _random([a, b, c])
    for key in ('cubic', 'quartic', 'zeta', 'rotational'):
        ff[key].fill(0.)
    ff['watson'] = 0.
    f = .00071
    for perm in permutations(range(3)):
        ff['cubic'][perm] = f
    expected = -f*f/(8*(a+b+c))
    bare = {k: ff[k] for k in ('omega', 'cubic', 'quartic', 'zeta', 'rotational', 'watson')}
    assert an.zero_point(bare)['zpe_shift'] == pytest.approx(expected*CM, abs=1.e-12)
    # At exact resonance both treatments must omit the pole. The ground
    # state is unaffected on both sides and at the point of degeneracy.
    for window in (0., 200.):
        result = an.vpt2(ff, window=window, martin=0.)
        assert np.isfinite(result['energy']).all()
        assert result['zpe_shift'] == pytest.approx(expected*CM, abs=1.e-12)
        assert len(result['resonances']) == int(bool(window) or not detuning)
        matrix = Transformed(ff, result['resonances'], 2, window/CM, 1/CM)
        assert matrix.h[0, 0] == pytest.approx(expected, abs=1.e-16)
        if result['resonances']:
            chi0 = f*f/32*(-1/(a+b+c)+1/(a-b+c)+1/(b-a+c))
            rebuilt = chi0+np.triu(result['x']).sum()/(4*CM)
            assert rebuilt == pytest.approx(expected, abs=1.e-16)
    if detuning == 0:
        for perm in permutations(range(3)):
            ff['cubic'][perm] = 2.e-12
        with np.errstate(divide='raise', invalid='raise'):
            assert np.isfinite(an.vpt2(ff, window=0)['energy']).all()


def test_ground_mixing_below_resonance_window():
    """The vacuum admixture of |2> contributes to the fundamental even for 2w < window."""
    w = 80./CM
    ff = _random([w])
    for k in ('cubic', 'dipole2', 'dipole3'):
        ff[k].fill(0.)
    phi = .12*w
    ff['quartic'].fill(phi)
    # <2|q^4|0> = 3/sqrt(2), <1|q|2> = 1, E0-E2 = -2 w.
    expected = ff['dipole1'][0]*(1-phi/(16*w))/np.sqrt(2)
    for window in (0, 200):
        result = an.vpt2(ff, window=window, shift=0.)
        np.testing.assert_allclose(result['moment'][0], expected, atol=1.e-13, rtol=0.)
        assert not result['couplings']


def test_fermi_degenerate_pair_and_mode_order():
    # Each individual W^4/gap^3 is 0.512 cm^-1. The combined value is 2.048.
    w = np.array([500., 500., 750., 1230.])/CM
    f = np.zeros((4,)*3)
    for i in (0, 1):
        for p in permutations((i, 2, 3)):
            f[p] = np.sqrt(8)*8/CM
    for order in permutations(range(4)):
        modes = np.array(order)
        flags = an.resonances(dict(omega=w[modes], cubic=f[np.ix_(modes, modes, modes)]))
        physical = {tuple(sorted(modes[[i, j]]))+(modes[k],)
                    for i, j, k in (flag['modes'] for flag in flags)}
        assert physical == {(0, 2, 3), (1, 2, 3)}


def test_nearir_semidiagonal_and_full_moments():
    """Combination moments from the independent transformed dipole."""
    ff = _random([.0053, .0078, .0172])
    r = an.vpt2(ff, window=0)
    full = an.nearir(ff, all_modes=True)
    semi = an.nearir(ff)
    difference = False
    for row, (i, j) in enumerate(full['modes']):
        occ = np.bincount([i, j], minlength=3)
        pos, = np.flatnonzero((r['states'] == occ).all(axis=1))
        np.testing.assert_allclose(full['moment'][row], r['deperturbed']['moment'][pos],
                                   rtol=0., atol=1.e-14)
        if i == j:
            np.testing.assert_allclose(full['moment'][row], semi['moment'][row], atol=1.e-14)
        else:
            difference |= np.max(abs(full['moment'][row]-semi['moment'][row])) > 1.e-6
    assert difference


def _errors(ff, count, **kw):
    r = an.vpt2(ff, **kw)
    e, mu = _exact(ff)
    k = [np.argmin(abs(e-e[0]-v)) for v in r['energy'][:count]]
    return (abs(e[0]-r['zpe']), abs(e[k]-e[0]-r['energy'][:count]),
            abs(abs(mu[k])-abs(r['moment'][:count])).max(axis=1))


def test_orders_against_exact_diagonalization():
    base = _random([.0062, .0090, .0170], 3)
    a, b = (_errors(_scaled(base, s), 9, window=0) for s in (.2, .1))
    assert b[0] < a[0]/12                         # energies: fourth order
    assert b[1].max() < a[1].max()/12 < .02
    assert b[2][:3].max() < a[2][:3].max()/12     # fundamentals: fourth order
    assert b[2][3:].max() < a[2][3:].max()/6      # two quanta: third order


def test_fermi_resonance():
    # v2 is close to v0 + v1, which is close to 3 v0.
    base = _random([.0050, .0101, .0152])
    kw = dict(window=400, martin=0, shift=0.)
    for s, tol in ((.2, .05), (.1, .004), (.05, .0004)):
        ff = _scaled(base, s)
        r = an.vpt2(ff, **kw)
        assert {f['modes'] for f in r['resonances']} == {(0, 0, 1), (0, 1, 2)}
        assert set(r['incomplete']) >= {'v0 + v1'}
        # Three-quanta states complete the polyads of v2, 2 v0 and v0 + v1.
        full, small = _errors(ff, 5, quanta=3, **kw), _errors(ff, 5, **kw)
        assert full[1].max() < tol < small[1].max() and full[2][:3].max() < 1e-4
    assert np.isnan(an.vpt2(ff, quanta=3)['intensity']).any()


# Analytic potentials

def _gradient(v, x):
    g = np.empty(x.size)
    for i in range(x.size):
        y = x.astype(complex)
        y[i] += 1e-30j
        g[i] = v(y).imag/1e-30
    return g


def _evaluator(v, dipole=None, h=2e-3):
    def evaluate(coords):
        x = coords.ravel()
        hess = np.empty((x.size, x.size))
        for i, e in enumerate(np.eye(x.size)*h):
            hess[i] = (8*(_gradient(v, x+e)-_gradient(v, x-e))
                       - _gradient(v, x+2*e)+_gradient(v, x-2*e))/(12*h)
        p = None if dipole is None else np.array([_gradient(lambda y: dipole(y)[c], x)
                                                  for c in range(3)]).T
        return hess, p, float(v(x).real)
    return evaluate


def _dist(x, i, j):
    d = x[3*i:3*i+3]-x[3*j:3*j+3]
    return np.sqrt(d @ d)


def test_morse_oscillator():
    depth, a, r0, mass = .17, 1.1, 1.8, np.array([1., 19.])
    mol = gto.M(atom=[('H', (0, 0, 0)), ('F', (0, 0, r0))], unit='B', verbose=0)
    v = _evaluator(lambda x: depth*(1-np.exp(-a*(_dist(x, 0, 1)-r0)))**2)
    r = an.vpt2(an.force_field(mol, v, mass=mass, step=.02, extrapolate=True))
    mu = mass.prod()/mass.sum()*AMU
    w = a*np.sqrt(2*depth/mu)
    wx, b = w*w/(4*depth), .5/(mu*r0**2)
    np.testing.assert_allclose(r['energy'], [(w-2*wx)*CM, (2*w-6*wx)*CM], atol=2e-3)
    assert r['zpe'] == pytest.approx((w/2-wx/4)*CM, abs=1e-3)
    alpha = 6*np.sqrt(wx*b**3)/w-6*b*b/w          # Pekeris
    np.testing.assert_allclose(r['alpha'], alpha*CM, rtol=2e-4)


def test_finite_difference_orders_and_missing_dipoles():
    """Exact Cartesian evaluator for a polynomial stretch of a diatomic."""
    mol = gto.M(atom='He 0 0 0; He 0 0 3', unit='Bohr', verbose=0)
    mass = np.array([4., 4.])
    w = .009
    # q = sqrt(mu * w) * delta(z1-z0). The harmonic mode sign is arbitrary.
    direction = np.array([0., 0., -1., 0., 0., 1.])*np.sqrt(2*an.nist.AMU2AU*w)
    r0 = mol.atom_coords()

    def evaluate(x):
        q = direction @ (x-r0).ravel()
        k = w+.002*q+.0003*q**2+.001*q**3+.0007*q**4
        return k*np.outer(direction, direction), None, None

    def errors(ff):
        return np.array([abs(ff['cubic'].item())-.002, ff['quartic'].item()-.0006])

    f1, f2 = [an.force_field(mol, evaluate, mass=mass, step=h) for h in (.1, .05)]
    np.testing.assert_allclose(errors(f1)/errors(f2), 4., atol=2.e-8)
    ff = an.force_field(mol, evaluate, mass=mass, step=.05, extrapolate=True)
    np.testing.assert_allclose(errors(ff), 0., atol=1.e-13)
    r = an.vpt2(ff)
    assert np.isfinite(r['zpe']) and np.isfinite(r['energy']).all()
    assert np.isnan(r['moment']).all() and np.isnan(r['intensity']).all()
    with pytest.raises(ValueError, match='polar tensor'):
        an.nearir(ff)
    with pytest.raises(ValueError, match='consistent'):
        an.force_field(mol, lambda x: (evaluate(x)[0], None,
                                       None if np.array_equal(x, r0) else -1.))
    with pytest.raises(ValueError, match='finite'):
        an.force_field(mol, lambda x: (evaluate(x)[0], None, np.nan))
    with pytest.raises(NotImplementedError, match='real'):
        an.force_field(mol, lambda x: (evaluate(x)[0], 1j*np.ones((6, 3)), None))
    with pytest.raises(ValueError, match='positive'):
        an.zero_point(dict(ff, omega=np.array([-.1])))


BENT = dict(r=(1.8, 1.9), c0=-.25, depth=(.18, .2), a=(1.2, 1.15), kb=.16, g=-.3, k12=-.01, k3=.02)
LINEAR = dict(r=(2.1, 2.3), c0=-1., depth=(.3, .4), a=(1.1, 1.), kb=.12, g=-.2, k12=.02, k3=.03)


def _surface(r1, r2, cos, p):
    d1, d2, c = r1-p['r'][0], r2-p['r'][1], cos-p['c0']
    v = sum(q*(1-np.exp(-a*d))**2 for q, a, d in zip(p['depth'], p['a'], (d1, d2)))
    linear = p['c0'] == -1
    bend = p['kb']*c if linear else .5*p['kb']*c*c
    return v + bend*(1+p['g']*(d1+d2)) + p['k12']*d1*d2 + p['k3']*c**(2 if linear else 3)


def _triatomic(p, mass):
    c, (r1, r2) = p['c0'], p['r']
    x = np.array([[r1*c, r1*np.sqrt(1-c*c), 0], [0, 0, 0], [r2, 0, 0]])

    def v(y):
        a, b = y[:3]-y[3:6], y[6:]-y[3:6]
        l1, l2 = np.sqrt(a @ a), np.sqrt(b @ b)
        return _surface(l1, l2, (a @ b)/(l1*l2), p)

    mol = gto.M(atom=[('He', q) for q in x], unit='B', verbose=0)
    return an.vpt2(an.force_field(mol, _evaluator(v), mass=np.array(mass), extrapolate=True)), x


def _sinc(x, mu):
    d = np.subtract.outer(np.arange(len(x)), np.arange(len(x)))
    t = 2*(-1.)**d/np.where(d == 0, 1, d)**2
    t[d == 0] = np.pi**2/3
    return t/(2*mu*(x[1]-x[0])**2)


def _dvr(p, x, mass, cut, k, count):
    """Rotationally exact levels in Jacobi coordinates, r = B->C and R = com(BC)->A.

    k = 0 gives J = 0. k = 1 gives the J = 1 levels with one parity-allowed
    helicity block, where the centrifugal term J(J+1) - 2k^2 vanishes.
    """
    m = np.array(mass)*AMU
    mr, mR = m[1]*m[2]/(m[1]+m[2]), m[0]*(m[1]+m[2])/m.sum()
    f = m[2]/(m[1]+m[2])
    width = [(2*p['depth'][i]*p['a'][i]**2*mu)**-.25 for i, mu in ((1, mr), (0, mR))]
    grid = np.linspace(-6, 7.2, 24)
    r = p['r'][1]+grid*width[0]
    big = np.linalg.norm(x[0]-f*x[2])+grid*width[1]
    cos, weight = roots_jacobi(84, k, k)
    ell = np.arange(84)+k
    leg = np.array([eval_jacobi(n, k, k, cos) for n in range(84)])*np.sqrt(weight)
    leg /= np.linalg.norm(leg, axis=1)[:, None]
    spin = (leg.T*(ell*(ell+1))) @ leg
    rr, bb, cc = np.meshgrid(r, big, cos, indexing='ij')
    r1 = np.sqrt(bb**2+(f*rr)**2+2*f*rr*bb*cc)
    v = _surface(r1, rr, (f*rr+bb*cc)/r1, p)
    i, j, t = np.nonzero(v < cut)

    def same(q):
        return q[:, None] == q

    h = _sinc(r, mr)[i[:, None], i]*(same(j) & same(t))
    h += _sinc(big, mR)[j[:, None], j]*(same(i) & same(t))
    h += spin[t[:, None], t]*(same(i) & same(j))*(1/(2*mr*r[i]**2)+1/(2*mR*big[j]**2))
    h[np.diag_indices(len(i))] += v[i, j, t]
    return eigh(h, eigvals_only=True, subset_by_index=[0, count-1], overwrite_a=True)*CM


def test_exact_bent_triatomic():
    """Coriolis and Watson terms against exact J=0 levels at large mass."""
    mass = 16*np.array([1., 16., 2.])
    r, x = _triatomic(BENT, mass)
    e = _dvr(BENT, x, mass, 7*r['zpe_harmonic']/CM, 0, 2)
    assert abs(r['zpe']-r['zpe_harmonic']) > 4 and abs(r['zpe_terms']['watson']) > .3
    assert e[0] == pytest.approx(r['zpe'], abs=.015)
    assert e[1]-e[0] == pytest.approx(r['energy'][0], abs=.05)


def test_exact_linear_triatomic():
    """J=0 stretches and the bending fundamental from the J=1 level."""
    mass = 16*np.array([1., 12., 14.])
    r, x = _triatomic(LINEAR, mass)
    cut = 8.5*r['zpe_harmonic']/CM
    e, bend = _dvr(LINEAR, x, mass, cut, 0, 3), _dvr(LINEAR, x, mass, cut, 1, 1)
    assert e[0] == pytest.approx(r['zpe'], abs=.02)
    names = dict(zip(r['labels'], r['energy']))
    assert e[1]-e[0] == pytest.approx(names['v2'], abs=.02)
    # The l=0 bending overtone is a mixture of both doubly excited states.
    overtone = min(abs(e[2]-e[0]-names[k]) for k in ('2v0', 'v0 + v1', '2v1'))
    assert overtone < .03
    # F(J) = B [J(J+1) - l^2] with J = l = 1.
    assert bend[0]-e[0] == pytest.approx(r['fundamentals'][0]+r['rotational_e'][0], abs=.02)


def _pair_model(symbols, coords, charge=.3):
    n = len(symbols)
    x0 = np.asarray(coords, float).ravel()
    pairs = [(i, j, _dist(x0, i, j)) for i in range(n) for j in range(i)]

    def v(x):
        return sum((.15 if j == 0 else .012)*(1-np.exp(-(1.1 if j == 0 else .8)*(_dist(x, i, j)-r)))**2
                   for i, j, r in pairs)

    def dipole(x):
        return sum(charge*(1+.4*(_dist(x, i, 0)-r)-.1*(_dist(x, i, 0)-r)**2)*(x[3*i:3*i+3]-x[:3])
                   for i, j, r in pairs if j == 0)

    mol = gto.M(atom=list(zip(symbols, x0.reshape(-1, 3))), unit='B', spin=None, verbose=0)
    return mol, _evaluator(v, dipole)


def _grouped(r, tol=.02):
    """Total intensity of each set of degenerate levels."""
    order = np.argsort(r['energy'])
    e, s = r['energy'][order], r['intensity'][order]
    cuts = np.flatnonzero(np.diff(e) > tol)+1
    return [(g.mean(), h.sum()) for g, h in zip(np.split(e, cuts), np.split(s, cuts))]


def test_symmetric_and_spherical_tops():
    """Degenerate levels do not depend on the orientation of their modes."""
    theta = 2*np.pi*np.arange(3)/3
    ring = np.stack([1.9*np.cos(theta), 1.9*np.sin(theta), np.full(3, .9)], 1)
    tetra = 1.2*np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    for symbols, h, count in (('NHHH', ring, (4, 1)), ('CHHHH', tetra, (4, 0))):
        xyz = np.vstack([np.zeros(3), h])
        out = []
        for rot in (Rotation.identity(), Rotation.from_rotvec([.3, -.7, 1.1])):
            mol, v = _pair_model(symbols, xyz @ rot.as_matrix().T+[.2, 0, -.4])
            r = an.vpt2(an.force_field(mol, v, extrapolate=True))
            out.append(np.array(_grouped(r)))
            assert len(np.unique(r['fundamentals'].round(2))) == count[0]
            b = r['rotational_0']
            assert abs(b[0]-b[1]) < 1e-5 and (abs(b[1]-b[2]) < 1e-5) == (count[1] == 0)
        assert out[0].shape == out[1].shape
        np.testing.assert_allclose(out[0][:, 0], out[1][:, 0], atol=2e-3)
        np.testing.assert_allclose(out[0][:, 1], out[1][:, 1], atol=2e-3)


def test_mass_scaling_phases_and_full_quartic():
    xyz = np.array([[0, 0, 0], [1.8, 0, .1], [-.5, 1.7, 0], [-.3, -.6, 1.9]])
    mol, v = _pair_model('CHFH', xyz)
    mass = np.array([12., 1., 19., 2.])
    ff = an.force_field(mol, v, mass=mass, step=.02, extrapolate=True)
    r = an.vpt2(ff, window=0)
    heavy = an.vpt2(an.force_field(mol, v, mass=4*mass, step=.02, extrapolate=True), window=0)
    np.testing.assert_allclose(2*heavy['harmonic'], r['harmonic'], rtol=1e-9)
    np.testing.assert_allclose(4*heavy['x'], r['x'], atol=.02)
    # Reverse three normal coordinates.
    s = np.array([1, -1, 1, -1, -1, 1.])
    g = dict(ff, cubic=np.einsum('i,j,k,ijk->ijk', s, s, s, ff['cubic']),
             quartic=np.einsum('i,j,k,l,ijkl->ijkl', s, s, s, s, ff['quartic']),
             zeta=ff['zeta']*np.outer(s, s), dipole1=s[:, None]*ff['dipole1'],
             dipole2=np.outer(s, s)[..., None]*ff['dipole2'],
             dipole3=np.einsum('i,j,k,ijkx->ijkx', s, s, s, ff['dipole3']),
             inverse_inertia1=ff['inverse_inertia1']*s,
             inverse_inertia2=ff['inverse_inertia2']*np.outer(s, s))
    t = an.vpt2(g, window=0)
    for k in ('energy', 'intensity', 'rotational_0', 'alpha'):
        np.testing.assert_allclose(t[k], r[k], atol=1e-8)
    # Constants with four different indices never enter x or the fundamentals.
    full = an.force_field(mol, v, mass=mass, step=.02, extrapolate=True, pairs='all')
    assert abs(full['quartic'][0, 1, 2, 3]) > 1e-9 and ff['quartic'][0, 1, 2, 3] == 0
    np.testing.assert_allclose(an.vpt2(full, window=0)['fundamentals'], r['fundamentals'], atol=1e-6)


# Electronic structure

@pytest.mark.parametrize('key', ['py', 'svp'])
def test_orca_force_field_zpe(key):
    """Replay only the tensors, without fitting any ORCA level or mode phase."""
    data = json.loads(ARCHIVE.read_text())
    ff = decode(data['fields'][key])
    closed = an.zero_point(ff)
    assert vacuum(ff) == pytest.approx(closed['zpe_shift'], abs=1.e-10)
    for threshold in (10, 200):
        native = data['runs'][f'{key}-{threshold}']
        for k, value in native.items():
            assert closed[k] == pytest.approx(value, abs=4.e-6)
        actual, reversed_sign = x_control(ff, threshold, data['x_lower_cm'][f'{key}-{threshold}'])
        assert abs(reversed_sign).max() < 5.1e-6
        if threshold == 10:
            assert abs(actual).max() < 5.1e-6
        else:
            assert abs(actual).max() > 3.


@pytest.mark.parametrize('key', ['py', 'svp'])
def test_orca_transition_moment_control(key):
    """Infer signs from the harmonic moments alone and predict all 21 printed values."""
    data = json.loads(ARCHIVE.read_text())
    ff = decode(data['fields'][key])
    signs, (full, semi, mixed) = band_control(ff, data['dipoles'][key])
    assert len(full) == 21
    assert abs(full).max() > .015
    assert abs(mixed).max() < 5.1e-7
    if key == 'py':
        np.testing.assert_array_equal(signs, [-1]*6)
        assert abs(semi).max() < 5.1e-7
    else:
        np.testing.assert_array_equal(signs, [-1, -1, 1, 1, -1, -1])
        assert abs(semi).max() > .005


def test_orca_linear_field():
    data = json.loads(ARCHIVE.read_text())
    ff = decode(data['fields']['hcn'])
    assert ff['rotor'] == 'linear'
    assert len(ff['omega']) == 4
    assert ff['watson'] == 0.
    r = an.zero_point(ff)
    assert abs(x_control(ff, 10., data['x_lower_cm']['hcn-vpt2'])).max() < 5.1e-6
    assert vacuum(ff) == pytest.approx(r['zpe_shift'], abs=1.e-10)
    for k, value in data['runs']['hcn-vpt2'].items():
        assert r[k] == pytest.approx(value, abs=.0005)


def test_published_formaldehyde():
    row = REF['pyvpt2']['cases']['h2co']
    ff = an.force_field(reference(row), gradient_tol=1.e-3)
    r = an.vpt2(ff)
    assert [v['modes'] for v in r['resonances']] == [(1, 2, 5)]
    w = r['harmonic']
    np.testing.assert_allclose(w, row['harmonic'], atol=.002, rtol=0)
    np.testing.assert_allclose(r['deperturbed']['energy'][:len(w)]-w, row['deperturbed'], atol=.003)
    np.testing.assert_allclose(r['fundamentals']-w, row['shift'], atol=.003)
    assert r['zpe_shift'] == pytest.approx(-76.106770, abs=.003)
    assert vacuum(ff) == pytest.approx(r['zpe_shift'], abs=1.e-10)
    assert an.vpt2(ff, window=0)['zpe_shift'] == pytest.approx(r['zpe_shift'], abs=1.e-10)
    # Reproduce the discrepancy without changing the force field or production result.
    offset = sign_diagnostic(ff, r)
    assert offset == pytest.approx(-1.111517, abs=.001)
    assert r['zpe_shift']+offset == pytest.approx(row['zpe_shift'], abs=.003)


@pytest.mark.parametrize('name', ['h2o', 'nh2'])
def test_orca(name):
    row = REF['cases'][name]
    ref = row['vpt2']
    ff = an.force_field(reference(row))
    assert abs(ff['curvature']-1).max() < 1e-4
    r = an.vpt2(ff, window=0)
    np.testing.assert_allclose(r['harmonic'], ref['harmonic'], atol=2e-3)
    np.testing.assert_allclose(r['fundamentals'], ref['fundamentals'], atol=3e-3)
    assert r['zpe'] == pytest.approx(ref['zpe'][0], abs=2e-3)
    np.testing.assert_allclose(r['rotational_0'], ref['b_0'], atol=2e-5)
    np.testing.assert_allclose(r['alpha'].T.ravel(), ref['alpha'], atol=2e-5)
    for i, j, x in ref['x']:
        assert r['x'][i, j] == pytest.approx(x, abs=2e-3)
    # ORCA keeps no coupling between the overtones of the stretches.
    level = r['deperturbed']
    index = {tuple(np.repeat(np.arange(3), s)): k for k, s in enumerate(r['states'])}
    for i, j, e, mu in ref['overtones']:
        assert level['energy'][index[i, j]] == pytest.approx(e, abs=.01)
        assert np.linalg.norm(level['moment'][index[i, j]]) == pytest.approx(mu, abs=2e-6)
    if name == 'h2o':
        near = an.nearir(ff)
        mine = {k: np.linalg.norm(m) for k, m in zip(near['modes'], near['moment'])}
        for i, j, _, mu in row['nearir_0.1']:
            if (i, j) != (0, 0):              # see docs/M3_VPT2.md
                assert mine[tuple(sorted((i, j)))] == pytest.approx(mu, abs=3e-6)


def test_published_hydrogen_fluoride_and_hybrid():
    row = REF['pyvpt2']['cases']['hf']
    mf = reference(row)
    r = an.vpt2(an.force_field(mf))
    np.testing.assert_allclose(r['fundamentals']-r['harmonic'], row['shift'], atol=.005)
    assert r['zpe']-r['zpe_harmonic'] == pytest.approx(row['zpe_shift'], abs=.005)
    h, p, _ = an.scf_evaluator(mf)(mf.mol.atom_coords())
    same = an.vpt2(an.force_field(mf, harmonic=(h, p)))
    np.testing.assert_allclose(same['energy'], r['energy'], atol=1e-4)
    np.testing.assert_allclose(same['intensity'], r['intensity'], atol=1e-5)


def test_kohn_sham():
    mol = gto.M(atom='H 0 0 0; F 0 0 .93', basis='sto-3g', verbose=0)
    r = []
    for cls in (dft.RKS, dft.UKS):
        mf = cls(mol, xc='pbe0')
        mf.grids.level = 3
        obj = an.relax(mf.run(conv_tol=1e-11))
        grid = obj.grids.coords.copy()
        ff = an.force_field(obj)
        np.testing.assert_array_equal(obj.grids.coords, grid)
        np.testing.assert_array_equal(obj.grids.mol.atom_coords(), obj.mol.atom_coords())
        assert abs(ff['curvature']-1).max() < 1e-3
        r.append(an.vpt2(ff))
    np.testing.assert_allclose(r[0]['energy'], r[1]['energy'], atol=.01)
    np.testing.assert_allclose(r[0]['intensity'], r[1]['intensity'], atol=1e-4)


def test_input_checks():
    mol = gto.M(atom='O 0 0 0; H 0 .8 .6; H 0 -.8 .6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    with pytest.raises(ValueError, match='optimize the geometry'):
        an.force_field(mf)
    with pytest.raises(ValueError, match='evaluate function'):
        an.force_field(mol)
    linear = gto.M(atom='O 0 0 0; H 0 0 .95; H 0 0 -.95', basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='not a minimum'):
        an.force_field(scf.RHF(linear).run(), gradient_tol=1.)
    ff = _random([.005, .01, .017])
    for kw in (dict(omega=[0., .01, .017]), dict(watson=np.nan),
               dict(cubic=ff['cubic'][:, :, :1]), dict(zeta=ff['zeta'][:1])):
        with pytest.raises(ValueError):
            an.zero_point({**ff, **kw})
    for kw in (dict(quanta=4), dict(window=-1), dict(martin=np.nan)):
        with pytest.raises(ValueError):
            an.vpt2(ff, **kw)
    with pytest.raises(ValueError, match='resonant'):
        an.nearir(_random([.005, .01, .017]))


@pytest.mark.parametrize('name', ['h2o', 'h2co', 'nh2'])
def test_gpu_reference(name):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    row = REF['pyvpt2']['cases'][name] if name == 'h2co' else REF['cases'][name]
    fields = []
    for use_gpu in (False, True):
        mf = reference(row, gpu=use_gpu)
        settings = (mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol)
        if use_gpu:
            assert isinstance(mf.mo_coeff, cp.ndarray)
        fields.append(an.force_field(mf, gradient_tol=1.e-3 if name == 'h2co' else 1.e-5))
        assert settings == (mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol)
    cpu, gpu = map(an.vpt2, fields)
    for k, tol in (('energy', .01), ('intensity', .002), ('rotational_0', 1e-5),
                   ('zpe_shift', .005), ('x', .005)):
        np.testing.assert_allclose(gpu[k], cpu[k], atol=tol, rtol=0)
    cpu_near, gpu_near = map(an.nearir, fields)
    np.testing.assert_allclose(gpu_near['intensity'], cpu_near['intensity'], atol=1.e-4, rtol=0)
