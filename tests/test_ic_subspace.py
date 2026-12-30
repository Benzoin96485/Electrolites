"""Projected derivatives, local transport and basis-invariant grouped IC."""
from copy import copy

import numpy as np
import pytest
from pyscf.data import nist
from scipy.special import voigt_profile

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.ic_subspace import OPTIONS, difference, direct, groups, rotate, solve, transform
from benchmarks.excited_ic import KT, WN, water
from electrolites import nonradiative as nr
from electrolites._ic_subspace import _singles

MODEL = dict(frequency=[750., 1100.], displacement=[.36, -.74], e00=1550.,
             temperature=250., gamma=80., sigma=42.)
ROOTS = groups('h3-s')


@pytest.fixture(scope='module')
def h3():
    return solve('h3-s')


@pytest.mark.parametrize('temp', [None, 0., 300.])
@pytest.mark.parametrize('mixed', [False, True])
def test_unitary_changes_of_nearly_degenerate_bases(temp, mixed, spectral_backend):
    rng = np.random.default_rng(943)
    a = rng.normal(size=(3, 2, 2))+1j*rng.normal(size=(3, 2, 2))
    ui, uf = [np.linalg.qr(rng.normal(size=(n, n))+1j*rng.normal(size=(n, n)))[0] for n in (2, 3)]
    ei, ef = np.array([-31., 31.]), np.array([-30., -30., 60.])
    kw = MODEL.copy()
    if mixed:
        kw.update(duschinsky=[[.8, .6], [-.6, .8]], initial_frequency=[690., 1220.])
    b = transform(a, uf.conj(), ui)
    r = nr.ic_subspace(**kw, nac=b, electronic_temperature=temp, backend=spectral_backend,
                       initial_offsets=ui.conj().T @ np.diag(ei) @ ui,
                       final_offsets=uf.conj().T @ np.diag(ef) @ uf)
    expected = np.empty((3, 2))
    for f, i in np.ndindex(3, 2):
        gap = kw['e00']+ei[i]-ef[f]
        expected[f, i] = nr.ic(**dict(kw, e00=gap), nac=a[f, i])['rate']
    p = np.ones(2) if temp is None else np.array([1., np.exp(-62/(KT*temp)) if temp else 0.])
    np.testing.assert_allclose(r['weights'], p/p.sum())
    np.testing.assert_allclose(r['pair_rates'].sum(axis=0), expected.sum(axis=0), rtol=1e-10)
    np.testing.assert_allclose(r['rate'], expected.sum(axis=0) @ p/p.sum(), rtol=1e-10)


def test_zero_temperature_ground_multiplet_and_analytic_limit(spectral_backend):
    d = np.arange(1., 7.).reshape(2, 3, 1)*.001
    r = nr.ic_subspace([800.], [0.], 820., d, initial_offsets=np.diag([0., 0., 70.]),
                       final_offsets=np.diag([-20., 20.]), temperature=0., electronic_temperature=0.,
                       gamma=50., sigma=65., backend=spectral_backend)
    np.testing.assert_array_equal(r['weights'], [.5, .5, 0.])
    factor = 4*np.pi**2*nist.LIGHT_SPEED_SI*100
    y = factor*(800.*WN/2)*d[:, :, 0]**2*voigt_profile(r['pair_gaps']-800., 65., 50.)
    np.testing.assert_allclose(r['pair_rates'], y, rtol=1e-10)
    assert r['rate'] == pytest.approx(y[:, :2].sum()/2, rel=1e-10)


def test_exact_degeneracy_transfers_strength_between_channels(spectral_backend):
    # Rotate a single bright path into four equal contributions.
    d = np.zeros((2, 2, 2))
    d[0, 0] = [.003, -.005]
    u = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
    before = nr.ic_subspace(**MODEL, nac=d, backend=spectral_backend)
    after = nr.ic_subspace(**MODEL, nac=transform(d, u, u), backend=spectral_backend)
    assert np.count_nonzero(before['pair_rates']) == 1
    np.testing.assert_allclose(after['pair_rates'], before['pair_rates'][0, 0]/4, rtol=1e-11)
    assert before['rate'] == pytest.approx(after['rate'], rel=1e-11)


def test_distinct_diagonal_slopes_against_independent_surfaces(spectral_backend):
    freq = 810.
    gi, gf = np.array([470., -390.]), np.array([-210., 600.])
    ei, ef = np.array([2450., 2390.]), np.array([25., -25.])
    d = np.array([[.007, .003], [-.001, .006]])
    opt = dict(temperature=380., gamma=42., sigma=80.)
    r = nr.ic_vibronic([freq], d[..., None], levels=28, initial_hamiltonian=np.diag(ei),
                        final_hamiltonian=np.diag(ef), initial_slopes=np.diag(gi)[..., None],
                        final_slopes=np.diag(gf)[..., None], backend=spectral_backend, **opt)
    # Four separate displaced harmonic pairs. Use the two *relaxed*
    # initial energies for electronic populations in this separable case.
    mi, mf = ei-.5*gi**2/freq, ef-.5*gf**2/freq
    p = np.exp(-(mi-mi.min())/(KT*opt['temperature']))
    expected = 0.
    for f, i in np.ndindex(2, 2):
        y = nr.ic([freq], [(gf[f]-gi[i])/freq], mi[i]-mf[f], [d[f, i]], **opt)
        expected += y['rate']*p[i]/p.sum()
    assert r['rate'] == pytest.approx(expected, rel=1e-10)


def test_noncommuting_vibronic_slopes_and_basis_changes(spectral_backend):
    rng = np.random.default_rng(53)
    a = rng.normal(size=(2, 2, 2))+1j*rng.normal(size=(2, 2, 2))
    g = 120.*(a+a.swapaxes(0, 1).conj())
    d = .001*rng.normal(size=(2, 2, 2))
    ei, ef = np.diag([2190., 2170.]), np.diag([30., -30.])
    ui = np.array([[.8, .6j], [.6j, .8]])
    uf = np.array([[.6, .8], [.8, -.6]])
    r = nr.ic_vibronic([750., 1030.], d, levels=[7, 8], initial_hamiltonian=ei,
                        final_hamiltonian=ef, initial_slopes=g, final_slopes=-g, backend=spectral_backend)
    # Exchange the two modes and reverse the first original axis.
    def change(t, left, right):
        return transform(t, left.conj(), right)[:, :, ::-1]*[1, -1]

    b = nr.ic_vibronic([1030., 750.], change(d, uf, ui), levels=[8, 7],
                        initial_hamiltonian=ui.conj().T @ ei @ ui, final_hamiltonian=uf.T @ ef @ uf,
                        initial_slopes=change(g, ui, ui), final_slopes=change(-g, uf, uf),
                        backend=spectral_backend)
    assert b['rate'] == pytest.approx(r['rate'], rel=1e-11)
    np.testing.assert_allclose(b['boundary_population'][::-1], r['boundary_population'], rtol=1e-10)


def test_final_ladder_convergence(spectral_backend):
    f, a, b = np.array([830., 1050.]), np.array([100., -200.]), np.array([-70., 600.])
    d = np.array([-.002, .003])
    kw = dict(temperature=400., gamma=100., sigma=60.)
    target = nr.ic(f, (b-a)/f, 3100.-.5*((a*a-b*b)/f).sum(), d, **kw)

    def evaluate(levels):
        return nr.ic_vibronic(f, d[None, None], levels=levels, initial_hamiltonian=[[3100.]],
                               final_hamiltonian=[[0.]], initial_slopes=a[None, None],
                               final_slopes=b[None, None], backend=spectral_backend, **kw)

    coarse = evaluate(6)
    assert coarse['boundary_population'].max() < 1e-6
    assert abs(coarse['rate']/target['rate']-1) > .1
    assert evaluate(14)['rate'] == pytest.approx(target['rate'], rel=2e-9)


@pytest.mark.parametrize('change', [
    dict(levels=1), dict(levels=[4, 3]), dict(levels=5.5), dict(levels=1000000),
    dict(max_dimension=0), dict(initial_hamiltonian=[[0., 2.], [1., 0.]]),
    dict(final_slopes=[[[np.nan]]]), dict(initial_slopes=[[0., 0.], [1., 0.]]),
])
def test_vibronic_guards(change):
    kw = dict(frequency=[700.], nac=np.ones((1, 2, 1)), levels=5, initial_hamiltonian=np.eye(2),
              final_hamiltonian=[[0.]], initial_slopes=np.zeros((2, 2, 1)), final_slopes=[[[0.]]])
    with pytest.raises(ValueError):
        nr.ic_vibronic(**dict(kw, **change))


@pytest.mark.parametrize('kwargs', [
    dict(nac=[0., 0.]), dict(nac=np.empty((2, 0, 2))), dict(nac=np.ones((2, 3, 1))),
    dict(nac=np.full((2, 3, 2), np.nan)), dict(initial_offsets=np.eye(2)),
    dict(final_offsets=[[1., 2.], [0., 1.]]), dict(final_offsets=np.diag([np.inf, 1.])),
    dict(electronic_temperature=-1.), dict(electronic_temperature=True),
])
def test_bad_mode_blocks(kwargs):
    with pytest.raises(ValueError):
        nr.ic_subspace(**MODEL, **dict({'nac': np.ones((2, 3, 2))}, **kwargs))


@pytest.mark.parametrize('singlet', [True, False])
def test_spin_adapted_cross_overlap(singlet):
    # Explicit determinants, independent of the Schur complement.
    rng = np.random.default_rng(827)
    s = np.eye(5)+rng.normal(size=(5, 5))*.15
    x = rng.normal(size=(2, 3))
    value = np.zeros_like(x)
    for i, a, j, b in np.ndindex(2, 3, 2, 3):
        left, right = [0, 1], [0, 1]
        left[i], right[j] = a+2, b+2
        same = np.linalg.det(s[np.ix_(left, right)])*np.linalg.det(s[:2, :2])
        opposite = np.linalg.det(s[left, :2])*np.linalg.det(s[:2, right])
        value[i, a] += 2*x[j, b]*(same+opposite if singlet else same-opposite)
    np.testing.assert_allclose(_singles(s, 2, singlet)(x), value, atol=1e-13)
    with pytest.raises(ValueError, match='singular occupied'):
        _singles(np.zeros_like(s), 2, singlet)


@pytest.mark.parametrize('etf', [True, False])
def test_two_independent_rotations_and_reciprocity(h3, etf):
    i, f = ROOTS
    ui, uf = np.array([[.6, -.8], [.8, .6]]), np.array([[.8, .6], [.6, -.8]])
    other = rotate(rotate(h3, i, ui), f, uf)
    before = nr.ic_subspace_from_td(h3, i, f, etf=etf, **OPTIONS)
    after = nr.ic_subspace_from_td(other, i, f, etf=etf, **OPTIONS)
    for key, left, right in (('initial_gradient_matrix', ui, ui), ('final_gradient_matrix', uf, uf),
                             ('cartesian_nac', uf, ui), ('transition_gradient', uf, ui)):
        np.testing.assert_allclose(transform(before[key], left, right), after[key], atol=1e-10)
    tr = nr.ic_transport(h3, other, i, f, etf=etf)
    np.testing.assert_allclose(tr['initial_rotation'], ui.T, atol=1e-11)
    np.testing.assert_allclose(tr['final_rotation'], uf.T, atol=1e-11)
    np.testing.assert_allclose(tr['transported_overlap'], np.eye(4), atol=1e-11)
    rev = nr.ic_blocks(h3, f, i, etf=etf)
    np.testing.assert_allclose(rev['cartesian_nac'], -before['cartesian_nac'].swapaxes(0, 1), atol=1e-10)
    assert before['rate'] == pytest.approx(after['rate'], rel=2.e-8)
    assert max(before['initial_slope_rms']) > 1000.
    np.testing.assert_allclose(before['initial_slope_rms'], after['initial_slope_rms'], atol=1.e-8)


@pytest.mark.parametrize('name', ['h3-s', 'h3-t', 'h3-split'])
def test_two_group_differences_and_ladder_sums(name):
    td = solve(name)
    i, f = groups(name)
    direction = np.array([[.3, .1, .5], [.1, -.4, -.31], [-.1, .2, .4]])
    a, b = [difference(name, td, direction, h) for h in (8.e-4, 4.e-4)]
    estimate = (4*b-a)/3
    for k, etf in enumerate([True, False]):
        blocks = nr.ic_blocks(td, i, f, etf=etf)
        for j, key in enumerate(('cartesian_nac', 'initial_gradient_matrix', 'final_gradient_matrix')):
            np.testing.assert_allclose(np.einsum('ijab,ab->ij', blocks[key], direction),
                                       estimate[k, j], rtol=0., atol=2.e-8)
    r = nr.ic_subspace_from_td(td, i, f, **OPTIONS)
    np.testing.assert_allclose(r['cartesian_nac'].sum(axis=2), 0., atol=1.e-9)
    assert r['rate'] == pytest.approx(direct(r, 28), rel=1e-8)
    if name.endswith('split'):
        assert np.ptp(r['pair_gaps']) > 15. and r['weights'][0] > .8


def test_singleton_reduces_to_isolated_ic():
    td = water('rhf-tda-s')
    kw = dict(hessian=td._scf.Hessian().kernel(), cutoff=2000., gamma=220., e00=4500.)
    isolated = nr.ic_from_td(td, 2, final=1, **kw)
    block = nr.ic_subspace_from_td(td, [2], [1], **kw)
    assert block['curvature_source'] == 'supplied' and block['e00'] == 4500.
    assert block['rate'] == pytest.approx(isolated['rate'], rel=1e-11)
    np.testing.assert_allclose(block['cartesian_nac'][0, 0], isolated['cartesian_nac'], atol=1e-11)
    np.testing.assert_allclose(block['initial_slope_rms'], 0., atol=1e-14)
    assert block['predicted_e00'] == pytest.approx(isolated['predicted_e00'])


def test_run_and_permuted_roots(h3, spectral_backend):
    r = nr.run(h3._scf, 'ic_subspace', nroots=6, initial=[5, 4], final=[2, 1],
               etf=True, solver='dense', spectral_backend=spectral_backend, **OPTIONS)
    assert r['backend'] == 'cpu' and r['spectral_backend'] == spectral_backend
    assert r['spin'] == 'singlet' and r['response']['solver'] == 'dense'
    assert r['process'] == 'ic_subspace' and r['surface_model'] == 'centroid_gradients'
    assert r['rate'] == pytest.approx(2.5528544e7, rel=2e-6)
    tr = nr.ic_transport(h3, h3, *ROOTS, other_initial=[5, 4], other_final=[2, 1])
    np.testing.assert_allclose(tr['transported_overlap'], np.eye(4), atol=1e-11)


def test_scalar_to_doublet_and_projected_slopes(h3):
    r = nr.ic_subspace_from_td(h3, 3, [1, 2], **OPTIONS)
    assert r['cartesian_nac'].shape == (2, 1, 3, 3)
    assert r['pair_rates'].shape == (2, 1)
    assert r['rate'] == pytest.approx(r['pair_rates'].sum())
    for label, count in (('initial', 1), ('final', 2)):
        g = r[label+'_slopes']
        assert g.shape == (count, count, 3)
        np.testing.assert_allclose(g.trace()/count, -r[label+'_displacement']*r['frequency'],
                                   rtol=1e-10, atol=1e-10)
    opt = dict(initial_hamiltonian=np.diag(r['initial_energies']),
               final_hamiltonian=np.diag(r['final_energies']), levels=6)
    vib = nr.ic_vibronic(r['frequency'], r['nac'], initial_slopes=r['initial_slopes'],
                         final_slopes=r['final_slopes'], **opt)
    assert vib['rate'] > 0. and len(vib['final_levels']) == 432


@pytest.mark.parametrize('initial,final', [
    (4, [1, 2]), ([4, 5], 1), ([4, 5], [5, 4]), ([4, 4], [1, 2]),
    ([], [1]), ([True, 2], [4, 5]), ([1.2, 2], [4, 5]), ([6], [1, 2]),
    ([7], [1, 2]), (0, [4, 5]), ([[4, 5]], [1, 2]),
])
def test_group_boundaries(h3, initial, final):
    with pytest.raises(ValueError):
        nr.ic_blocks(h3, initial, final)


def test_isolation_and_metric_checks(h3):
    with pytest.raises(NotImplementedError, match='degenerate'):
        nr.nacme(h3, 4, final=1)
    with pytest.raises(ValueError, match='not isolated'):
        nr.ic_blocks(h3, *ROOTS, min_gap=60000.)
    with pytest.raises(ValueError, match='not isolated'):
        nr.ic_blocks(h3, [1, 4], [2, 5])
    with pytest.raises(ValueError, match='orthogonality'):
        bad = copy(h3)
        bad.xy = list(h3.xy)
        bad.xy[3] = bad.xy[4]
        nr.ic_blocks(bad, *ROOTS)
    with pytest.raises(ValueError, match='lost overlap'):
        nr.ic_transport(h3, h3, *ROOTS, other_initial=[1, 2], other_final=[4, 5])
    with pytest.raises(ValueError, match='dimensions'):
        nr.ic_transport(h3, h3, *ROOTS, other_initial=3)
    with pytest.raises(ValueError, match='min_overlap'):
        nr.ic_transport(h3, h3, *ROOTS, min_overlap=1.1)
