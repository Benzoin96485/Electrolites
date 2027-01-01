"""Moving spin-projected TDA subspaces and finite-field phonon vertices."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.magrelax import FIELD
from benchmarks.soc_magnetism import reference
from benchmarks.soc_phonon import adaptive_generator, direct_rate, explicit, field_check, molecule
from electrolites import magrelax, soc_response, somf
from electrolites import soc_phonon as sp

GPU = pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')


@pytest.mark.parametrize('zeros', [0, 1, 2, 3])
def test_occupied_minors_without_inversion(zeros):
    """Enumerate all row and column replacements, even at zero overlap."""
    o, left, right = 4, 3, 5
    rng = np.random.default_rng(182+zeros)
    f = rng.normal(size=(o+left, o+right))
    u, v = (np.linalg.qr(rng.normal(size=(o, o)))[0] for _ in range(2))
    d = np.linspace(.7, .95, o)
    d[:zeros] = 0.
    f[:o, :o] = (u*d) @ v.T
    x, y = rng.normal(size=(3, o, left)), rng.normal(size=(7, o, right))
    a, b = rng.normal(size=3), rng.normal(size=7)

    def columns(n):
        k = np.arange(o)
        return np.array([k]+[np.where(k == i, o+j, k) for i in range(o) for j in range(n)])

    i, j = columns(left), columns(right)
    determinants = np.linalg.det(f[i[:, None, :, None], j[None, :, None, :]])
    expected = np.c_[a, x.reshape(len(a), -1)] @ determinants @ np.c_[b, y.reshape(len(b), -1)].T
    assert_allclose(sp._cis(f, a, x, b, y, np), expected, atol=1.e-12, rtol=1.e-13)
    if zeros == 2:
        assert abs(expected).max() > .1
    if zeros > 2:
        assert_allclose(expected, 0., atol=1.e-12)


@pytest.fixture(scope='module')
def ch2():
    return molecule()


@pytest.fixture(scope='module')
def water():
    return molecule('H2O+')


@pytest.mark.parametrize('name', ['ch2', 'water'])
def test_signed_moving_overlap(ch2, water, name):
    a, h, solve = ch2 if name == 'ch2' else water
    _, z = magrelax.displacements(a.mol, h)
    xyz = a.mol.atom_coords()+.04*z[0]-.016*z[1]
    b = solve(a.mol.set_geom_(xyz, unit='Bohr', inplace=False))
    ab = sp.wavefunction_overlap(a, b)
    assert_allclose(ab, explicit(a, b), atol=2.e-12, rtol=0.)
    assert_allclose(sp.wavefunction_overlap(b, a), ab.conj().T, atol=2.e-12, rtol=0.)
    assert_allclose(sp.wavefunction_overlap(a, a), np.eye(len(ab)), atol=2.e-12)
    n = a.mol.spin+1
    p = sp.align(a, b, levels=n)
    assert p.singular_values[-1] > .999
    assert p.root_singular_values[-1] > .99
    rng = np.random.default_rng(17)
    phase = np.exp(1j*rng.normal(size=len(ab)))
    v = b.result.vectors*phase
    if name == 'water':
        u = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
        v[:, :2] = v[:, :2] @ u
    changed = replace(b, result=replace(b.result, vectors=v))
    rotated = sp.align(a, changed, levels=n)
    for key in ('hamiltonian_cm', 'soc_cm', 'ssc_cm', 'spin_free_cm', 'moment'):
        assert_allclose(getattr(rotated, key), getattr(p, key), atol=1.e-10)
    # Rephase one occupied alpha orbital and transform its singles.
    # The whole determinant expansion acquires a common minus sign.
    ca = b._coeff[0].copy()
    ca[:, 0] *= -1
    x = b._x.copy()
    x[:, 0] *= -1
    phase = replace(b, _coeff=(ca, b._coeff[1]), _x=x)
    assert_allclose(sp.wavefunction_overlap(a, phase), -ab, atol=1.e-12)
    assert_allclose(sp.align(a, phase, levels=n).moment, p.moment, atol=1.e-14)
    assert_allclose(p.rotation @ p.rotation.conj().T, np.eye(n), atol=2.e-14)
    assert_allclose(p.hamiltonian_cm, p.spin_free_cm+p.soc_cm+p.ssc_cm, atol=1.e-13)
    with pytest.raises(ValueError, match='lost spin-free root'):
        sp.align(a, b, levels=n, minimum_root_overlap=1.)
    with pytest.raises(ValueError, match='lost mixed'):
        sp.align(a, b, levels=n, minimum_overlap=1.)


def test_complete_group_tracking_and_permutation():
    mf = reference(True)
    space = soc_response.multiplet_space(mf, changes=[0])
    opts = dict(method='zeff', zeff=[0.]*3)
    a = sp.from_space(space, states=[1, 2], **opts)
    b = sp.from_space(space, states=[2, 1], **opts)
    # A level crossing moves the original ground doublet to the top.
    free = b.result.spin_free.copy()
    free[:2] = free.max()+.1
    b = replace(b, result=replace(b.result, spin_free=free)).with_interactions('soc')
    p = sp.align(a, b, levels=2)
    assert p.indices.tolist() == [4, 5]
    assert_allclose(p.moment, a.result.zeeman()[:, :2, :2], atol=2.e-13)
    q = sp.align(a, b, first=2, levels=2)
    assert q.indices.tolist() == [0, 1]
    with pytest.raises(ValueError, match='degenerate'):
        sp.align(a, b, levels=3)
    with pytest.raises(ValueError, match='degenerate'):
        sp.align(a, b, first=1, levels=2)
    # The reference window cannot be isolated at the displaced point.
    deg = replace(b.result, spin_free=0.*free).with_interactions('soc')
    with pytest.raises(ValueError, match='ambiguous'):
        sp.align(a, replace(b, result=deg), levels=2)
    smaller = sp.from_space(space, states=1, **opts)
    with pytest.raises(ValueError, match='ranks changed'):
        sp.align(a, smaller, levels=2)
    with pytest.raises(ValueError, match='too few'):
        sp.align(a, smaller, minimum_root_overlap=None)
    # A lost excited root can be nearly invisible in the mixed ground doublet.
    lost = sp.from_space(space, states=[1, 5], **opts)
    with pytest.raises(ValueError, match='lost spin-free'):
        sp.align(a, lost, levels=2)
    assert sp.align(a, lost, levels=2, minimum_root_overlap=None).singular_values[-1] > .99


def _differentiate(data, **options):
    a, h, solve = data
    trials = []

    def evaluate(mol):
        b = solve(mol)
        trials.append(b)
        return b

    out = sp.derivatives(a, h, evaluate, levels=1+a.mol.spin, **options)
    return out, trials


def test_moving_vertices_and_finite_field(ch2):
    out, trials = _differentiate(ch2, step=.02, extrapolate=True)
    model = out.model
    assert out.overlaps.shape == (3, 4, 3)
    assert out.root_overlaps.shape == (3, 4, len(ch2[0].result.roots))
    assert out.overlaps.min() > .999
    assert_allclose(out.samples, [.02, -.02, .04, -.04])
    assert_allclose(out.spin_free_cm+out.soc_cm+out.ssc_cm, model.coupling_cm, atol=1.e-14)
    assert np.linalg.norm(out.soc_cm) > 1.e-6
    assert np.linalg.norm(out.ssc_cm) > 1.e-4
    for term in (out.spin_free_cm, out.soc_cm, out.ssc_cm, model.coupling_cm):
        assert_allclose(term, term.conj().swapaxes(-1, -2), atol=1.e-14)
        assert_allclose(term.trace(axis1=1, axis2=2), 0., atol=1.e-11)
    # Field slopes from direct, unaligned finite-field eigenvalues.
    assert field_check(out, trials) < 2.e-7
    central, _ = _differentiate(ch2, step=.02, modes=[2, 0])
    assert central.correction_cm is None
    assert_allclose(central.model.coupling_cm, (model.coupling_cm-out.correction_cm)[[2, 0]],
                    atol=2.e-10)
    assert_allclose(central.model.moment_derivative,
                    (model.moment_derivative-out.moment_correction)[[2, 0]], atol=1.e-10)
    # Include the field derivative of the Zeeman term before diagonalization.
    for shape in ('damped', 'lorentzian'):
        r = model.rates(20., field=FIELD, min_gap=.001, shape=shape)
        generator, gap = direct_rate(model, 20., FIELD, shape=shape)
        assert_allclose(generator, r.total.generator, rtol=2.e-10, atol=1.e-12)
        assert_allclose(r.gap_rate, gap, rtol=2.e-10)
        assert r.magnetic_correlation().integral_time > 0.


def test_kramers_and_moment(water):
    out, trials = _differentiate(water, step=.02, extrapolate=True)
    m = out.model
    assert np.linalg.norm(m.moment_derivative) > 1.e-5
    assert_allclose(m.energies_cm, 0.)
    assert_allclose(m.coupling_cm, 0.)
    assert_allclose(out.soc_cm, 0.)
    assert_allclose(out.ssc_cm, 0.)
    assert field_check(out, trials) < 2.e-8
    assert m.rates(20.).gap_rate == 0.
    assert replace(m, moment_derivative=None).rates(20., field=FIELD).gap_rate == 0.
    r = m.rates(20., field=FIELD, min_gap=.001, shape='damped')
    assert r.gap_rate > 0.
    assert_allclose(r.gap_rate, direct_rate(m, 20., FIELD)[1], rtol=1.e-10)
    rev = m.rates(20., field=-np.array(FIELD), min_gap=.001, shape='damped')
    assert_allclose(rev.gap_rate, r.gap_rate, rtol=1.e-9)


def test_mismatches_and_bad_windows(ch2, water):
    a, h, solve = ch2
    with pytest.raises(TypeError, match='Frame'):
        sp.wavefunction_overlap(a, a.result)
    with pytest.raises(ValueError, match='electron numbers'):
        sp.wavefunction_overlap(a, water[0])
    with pytest.raises(ValueError, match='changed interactions'):
        sp.align(a, a.with_interactions('ssc'), levels=3)
    with pytest.raises(ValueError, match='geometries'):
        sp.derivatives(a, h, lambda mol: a, levels=3)
    with pytest.raises(ValueError, match='mode 0.*lost'):
        sp.derivatives(a, h, solve, levels=3, modes=[0], minimum_overlap=1.)
    for opts, pattern in [
        (dict(first=-1), 'first'), (dict(levels=1), 'levels'),
        (dict(levels=True), 'levels'), (dict(step=0), 'step'),
        (dict(extrapolate=1), 'boolean'), (dict(modes=[2, 2]), 'mode indices'),
        (dict(modes=[3]), 'mode indices'), (dict(modes=[0.]), 'mode indices'),
        (dict(minimum_overlap=1.2), 'minimum_overlap'),
        (dict(minimum_root_overlap=0.), 'minimum_root_overlap'),
        (dict(degenerate_cm=-2.), 'degenerate_cm'), (dict(device='other'), 'device')
    ]:
        with pytest.raises(ValueError, match=pattern):
            sp.derivatives(a, h, solve, **opts)
    with pytest.raises(ValueError, match='degenerate|Kramers'):
        sp.align(water[0], water[0], levels=3)
    for mode in ('soc', 'ssc'):
        state = a.with_interactions(mode)
        p = sp.align(state, state, levels=3)
        assert_allclose(p.ssc_cm if mode == 'soc' else p.soc_cm, 0.)


@GPU
@pytest.mark.parametrize('species', ['CH2', 'H2O+'])
def test_a100_and_mixed_backend(ch2, water, species):
    cpu = ch2 if species == 'CH2' else water
    gpu = molecule(species, device='gpu')
    overlap = sp.wavefunction_overlap(cpu[0], gpu[0], device='gpu')
    assert_allclose(overlap, sp.wavefunction_overlap(cpu[0], gpu[0], device='cpu'), atol=1.e-11)
    assert_allclose(overlap, explicit(cpu[0], gpu[0]), atol=1.e-11)
    a, _ = _differentiate(cpu, step=.02, modes=[0], extrapolate=True)
    b, trials = _differentiate(gpu, step=.02, modes=[0], extrapolate=True)
    assert_allclose(sp.wavefunction_overlap(gpu[0], trials[0]), explicit(gpu[0], trials[0]), atol=1.e-11)
    assert_allclose(a.overlaps, b.overlaps, atol=1.e-8)
    assert field_check(b, trials) < 2.e-7
    # Independent solves can differ by phases and full Kramers rotations.
    r = sp.align(cpu[0], gpu[0], levels=1+cpu[0].mol.spin).rotation
    for name in ('coupling_cm', 'moment_derivative'):
        transformed = r @ getattr(b.model, name) @ r.conj().T
        assert_allclose(getattr(a.model, name), transformed, atol=1.e-8, rtol=1.e-5)
    kw = dict(field=FIELD, min_gap=.001, shape='damped')
    assert_allclose(a.model.rates(20., **kw).gap_rate, b.model.rates(20., **kw).gap_rate, rtol=1.e-4)


def test_analytic_stretched_gaussian_derivative():
    """Spin-one Gaussian pair. Compare with dD/dR from a complex-step Hessian."""
    from pyscf import gto
    from pyscf.data import nist
    from scipy.special import erf
    from electrolites import _soc_multiplets as sm

    a, distance = .71, 2.
    direction = np.array([2., -3., 6.])/7.
    mol = gto.M(atom=[('H', np.zeros(3)), ('H', distance*direction)], unit='Bohr',
                basis={'H': [[0, [a, 1.]]]}, spin=2, verbose=0)

    def solve(m):
        # Analytic two-electron fixture, bypassing the public orbital solver.
        c = np.linalg.inv(np.linalg.cholesky(m.intor_symmetric('int1e_ovlp')).T)
        plus = sm._operator(None, None, np.eye(2)[None], m.nelec)
        space = sm.MultipletSpace({}, 2., dict(reference_spin=1., backend='cpu'), m, (c, c), plus)
        return sp.from_space(space, spin_spin='full', method='1e')

    def axial(r):
        # Traceless negative Hessian of erf(sqrt(a) R)/R for two s densities.
        x = np.sqrt(a)*r
        k = (erf(x)-2*x*np.exp(-x*x)*(1+2*x*x/3)/np.sqrt(np.pi))/(1-np.exp(-x*x))
        return -1.5*(nist.ALPHA*nist.G_ELECTRON/2)**2*k/r**3*nist.HARTREE2WAVENUMBER

    g = np.array([-direction, direction])
    h = .4*np.outer(g, g)
    out = sp.derivatives(solve(mol), h, solve, step=.01, extrapolate=True, quadratic=True)
    derivative = np.imag(axial(distance+1.e-20j))/1.e-20
    expected = np.diag([1., 1., -2.])*derivative*np.vdot(g, out.zero_point_bohr[0])/3.
    assert_allclose(out.model.coupling_cm[0], expected, atol=2.e-10, rtol=0.)
    assert_allclose(out.ssc_cm[0], expected, atol=2.e-10, rtol=0.)
    assert_allclose(out.model.moment_derivative, 0., atol=2.e-12)
    assert_allclose(out.soc_cm, 0., atol=1.e-13)
    assert_allclose(out.spin_free_cm, 0., atol=1.e-12)
    assert np.linalg.norm(out.correction_cm) > 1.e-10
    # Differentiate the analytic scalar Gaussian expression using a
    # complex first derivative and a separate bond-distance increment.
    def slope(r):
        return np.imag(axial(r+1.e-20j))/1.e-20

    eps = 2.e-5
    d2 = (slope(distance+eps)-slope(distance-eps))/(2*eps)
    expected = np.diag([1., 1., -2.])*d2*np.vdot(g, out.zero_point_bohr[0])**2/3.
    assert_allclose(out.model.quadratic_cm[0, 0], expected, atol=3.e-9, rtol=0.)
    assert_allclose(out.ssc_curvature_cm[0, 0], expected, atol=3.e-9, rtol=0.)
    assert_allclose(out.spin_free_curvature_cm, 0., atol=1.e-10)
    assert_allclose(out.soc_curvature_cm, 0., atol=1.e-11)
    assert out.pair_overlaps.shape == (0, 8, 3)


def test_independent_transport_components_and_fixed_origin(ch2):
    """Löwdin alignment of all-determinant overlap, including an excited state."""
    from pyscf.data import nist

    a, h, solve = ch2
    n = 4
    origin = [.55, -.12, .31]
    derivatives = []

    def trial(mol):
        b = solve(mol)
        # No production projected overlap, polar SVD or Rayleigh quotient.
        o = explicit(a, b)[:n, :n]
        e, u = np.linalg.eigh(o @ o.conj().T)
        rot = (u/np.sqrt(e)) @ u.conj().T @ o
        q = b.result
        w = q.vectors[:, :n] @ rot.conj().T
        pieces = []
        for matrix in (np.diag(q.spin_free), q.soc, q.ssc):
            value = w.conj().T @ matrix @ w
            value -= np.eye(n)*np.trace(value)/n
            pieces.append(value*nist.HARTREE2WAVENUMBER)
        z = rot @ q.zeeman(origin)[:, :n, :n] @ rot.conj().T
        derivatives.append(np.concatenate((pieces, z)))
        return b

    out = sp.derivatives(a, h, trial, levels=n, modes=[1], step=.02, origin=origin)
    check = (derivatives[0]-derivatives[1])/.04
    for k, matrix in enumerate((out.spin_free_cm, out.soc_cm, out.ssc_cm)):
        assert_allclose(matrix[0], check[k], atol=1.e-8, rtol=1.e-10)
    assert_allclose(out.model.moment_derivative[0], check[3:], atol=1.e-11, rtol=1.e-10)


def test_uks_and_changed_model(ch2):
    from pyscf import dft

    a, h, _ = ch2
    _, z = magrelax.displacements(a.mol, h)

    def solve(mol, xc):
        mf = dft.UKS(mol, xc=xc)
        mf.grids.level = 0
        mf.run(conv_tol=1.e-12)
        return sp.frame(mf, states=2, lower=2, higher=1, collinear='mcol',
                        somf_device='cpu', spin_spin='full')

    b = solve(a.mol, 'pbe0')
    d = a.mol.set_geom_(a.mol.atom_coords()+.015*z[0], unit='Bohr', inplace=False)
    c = solve(d, 'pbe0')
    assert b.result.metadata['energy_model'] == 'tda'
    assert_allclose(sp.wavefunction_overlap(b, c), explicit(b, c), atol=1.e-12, rtol=0.)
    assert sp.align(b, c, levels=3).singular_values[-1] > .99
    with pytest.raises(ValueError, match='XC functional'):
        sp.align(b, replace(c, _xc='b3lyp'), levels=3)
    other = d.copy()
    other.basis = 'def2-svp'
    other.build()
    with pytest.raises(ValueError, match='orbital basis'):
        sp.align(b, replace(c, mol=other), levels=3)


def test_two_vertex_integral(ch2):
    out, _ = _differentiate(ch2, step=.02)
    grid = magrelax.RamanGrid(0., 4800., 19200, width=1.)
    r = out.model.rates(300., field=FIELD, min_gap=.001, shape='damped', raman=grid)
    independent, error = adaptive_generator(r)
    assert np.all(independent[~np.eye(3, dtype=bool)] > 0.)
    assert np.all(error < abs(independent)*1.e-8)
    flux = independent*r.total.equilibrium
    assert_allclose(flux, flux.T, rtol=1.e-9, atol=0.)
    assert_allclose(r.two_phonon.generator, independent, rtol=1.e-7, atol=0.)
    gap = np.sort(-np.linalg.eigvals(independent).real)[1]
    assert_allclose(r.two_phonon.gap_rate, gap, rtol=1.e-7, atol=0.)


def test_mixed_curvature_tracking(ch2, water):
    from pyscf.data import nist

    result, trials = _differentiate(ch2, modes=[1, 0], step=.025, quadratic=True)
    assert len(trials) == 8
    assert_allclose(result.pair_modes, [[1, 0]])
    assert result.pair_overlaps.shape == result.pair_indices.shape == (1, 4, 3)
    assert result.pair_root_overlaps.shape == (1, 4, len(ch2[0].result.roots))
    assert result.pair_root_overlaps.min() > .999
    assert result.pair_overlaps.min() > .999
    w = result.model.quadratic_cm
    assert_allclose(result.spin_free_curvature_cm+result.soc_curvature_cm+result.ssc_curvature_cm,
                    w, atol=1.e-14)
    assert np.linalg.norm(w[0, 1]) > 1.e-6
    assert np.linalg.norm(result.soc_curvature_cm) > 1.e-7
    assert np.linalg.norm(result.ssc_curvature_cm) > 1.e-6
    # Explicit spin determinants and inverse square root give an
    # independent transformation for each pair of displacements.
    def energy_terms(frame):
        o = explicit(ch2[0], frame)[:3, :3]
        e, u = np.linalg.eigh(o @ o.conj().T)
        rot = (u/np.sqrt(e)) @ u.conj().T @ o
        q = frame.result
        vectors = q.vectors[:, :3] @ rot.conj().T
        parts = []
        for term in (q.hamiltonian, q.soc, q.ssc):
            value = vectors.conj().T @ term @ vectors
            value -= np.eye(3)*np.trace(value)/3
            parts.append(value*nist.HARTREE2WAVENUMBER)
        return np.stack(parts)

    projected = np.stack([energy_terms(t) for t in trials[4:]])
    diff = np.einsum('a,akij->kij', [1., -1., -1., 1.], projected)/(4*.025**2)
    # Directly projecting the entire H retains the off-diagonal
    # eigensolver residual discarded by the stationary energy formula.
    # Bound its amplification at the four corners instead of folding
    # a machine-dependent residual into the test tolerance.
    bound = 0.
    for trial in trials[4:]:
        u = trial.result.vectors[:, :3]
        p = u.conj().T @ trial.result.hamiltonian @ u
        bound += np.linalg.norm(p-np.diag(p.diagonal()))*nist.HARTREE2WAVENUMBER/(4*.025**2)
    assert bound < 1.e-6
    assert_allclose(w[0, 1], diff[0], atol=bound+1.e-10, rtol=0.)
    assert_allclose(result.soc_curvature_cm[0, 1], diff[1], atol=1.e-10)
    assert_allclose(result.ssc_curvature_cm[0, 1], diff[2], atol=1.e-10)
    # A Kramers ground doublet has no zero-field spin curvature, but
    # its Zeeman operator may depend on two coordinates.
    result, _ = _differentiate(water, modes=[0, 2], step=.025, quadratic=True)
    assert_allclose(result.model.quadratic_cm, 0., atol=1.e-13)
    assert_allclose(result.soc_curvature_cm, 0., atol=1.e-13)
    assert_allclose(result.ssc_curvature_cm, 0., atol=1.e-13)
    assert np.linalg.norm(result.model.moment_curvature) > 1.e-6
    opts = dict(raman=magrelax.RamanGrid(0., 800., 200, vertices='quadratic'),
                shape='damped')
    assert result.model.rates(20., **opts).two_phonon.gap_rate == 0.
    assert result.model.rates(20., field=FIELD, **opts).two_phonon.gap_rate > 0.
