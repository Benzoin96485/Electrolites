"""Zeeman energy selections, thermal response and virtual-state controls."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import block_diag, expm

from electrolites import aniso, aniso_data, aniso_zeeman as az
from electrolites.aniso import KB_CM, MOLAR, MUB_CM


def system(energies, seed=3):
    rng = np.random.default_rng(seed)
    shape = (3, len(energies), len(energies))
    x = rng.normal(size=shape)+1j*rng.normal(size=shape)
    a = .5*(x+x.conj().swapaxes(1, 2))
    return aniso.SpinOrbitModel(np.asarray(energies), np.zeros_like(a), a)


def test_cutoff_precedence_energy_fractions_and_multiplets():
    m = system([1., 1., 6., 6.+1e-6, 8., 11.])
    opt = dict(temperature=[4., 8.], field=[-3., 2.])
    assert az.select(m, **opt).states == 6
    assert az.select(m, **opt, ncut=30).states == 6
    split = az.select(m, **opt, ncut=1, encu=(2, 3), erat=1.)
    assert split.states == 2 and split.expanded and split.criterion == 'ncut'
    assert_allclose([split.cutoff_cm, split.gap_cm], [0., 5.])
    half = az.select(m, **opt, erat=.5)
    assert half.requested == 3 and half.expanded and half.states == 4
    assert half.cutoff_cm == 5. and az.select(m, **opt, erat=.6).states == 4
    assert az.select(m, **opt, erat=0.).states == 2
    e = az.select(m, **opt, encu=[1, 1], erat=1.)
    assert e.states == 4 and e.criterion == 'encu'
    assert_allclose(e.cutoff_cm, 8*KB_CM+3*MUB_CM)
    assert az.select(m, **opt, encu=np.array([0, 0])).states == 2
    assert az.select(system([1, 1]), **opt, ncut=1).states == 2


def test_singlets_virtual_thermal_and_cubic_error():
    # (0, d) coupled only by a transition moment along z.
    a, d, t = 1.6, 5., 12.
    op = np.zeros((3, 2, 2))
    op[2, 0, 1] = op[2, 1, 0] = a
    m = aniso.SpinOrbitModel([0., d], np.zeros_like(op), op)
    b = np.array([0., -.02, .01, .02, .2])
    f = MUB_CM*b
    kt = KB_CM*t
    result = az.magnetization(m, t, b, orientation=[0, 0, 1], ncut=1)
    exact = az.magnetization(m, t, b, orientation=[0, 0, 1])
    scale = np.sqrt(d*d+4*(a*f)**2)
    assert_allclose(exact.moment_mu_b, 2*f*a*a*np.tanh(.5*scale/kt)/scale, atol=1.e-15)
    assert_allclose(result.moment_mu_b, 2*f*a*a*np.tanh(.5*d/kt)/d, atol=1.e-15)
    assert_allclose(result.virtual_mu_b, 2*f*a*a/(d*(1+np.exp(-d/kt))), atol=1.e-15)
    assert_allclose(result.projected_mu_b, 0.)
    assert_allclose(result.omitted_population, 1/(1+np.exp(d/kt)))
    error = result.moment_mu_b-exact.moment_mu_b
    assert_allclose(error[3]/error[2], 8., rtol=1e-5)
    powder = az.magnetization(m, t, b, order=5, ncut=1)
    assert_allclose(powder.moment_mu_b, result.moment_mu_b/3, atol=1.e-15)


def reference(model, count, direction, temp, field):
    """Differentiate an exact matrix exponential only in the excluded coupling."""
    n = np.asarray(direction)/np.linalg.norm(direction)
    op = np.tensordot(n, model.moment, axes=1)
    low = np.zeros_like(op)
    low[:count, :count] = op[:count, :count]

    def moment(scale):
        h = np.diag(model.energies_cm)+MUB_CM*field*(low+scale*(op-low))
        rho = expm(-h/(KB_CM*temp))
        return -np.trace(rho @ op).real/np.trace(rho).real
    h = .00025
    delta = sum(c*moment(k*h) for k, c in zip([-2, -1, 1, 2], [1, -8, 8, -1]))/(12*h)
    return moment(0.)+delta


@pytest.mark.parametrize('n', [1, 3, 5])
def test_directional_response_against_matrix_exponential(n):
    m = system([0., .8, .8, 2.2, 2.2, 8.7])
    u = [3., .2, -.4]
    t, b = np.array([[2.5], [50.]]), np.array([-.7, .24, 0., .12])
    result = az.magnetization(m, t, b, ncut=n, orientation=u)
    ref = np.array([[reference(m, n, u, v, f) for f in b] for v in t.ravel()])
    assert_allclose(result.moment_mu_b, ref, rtol=0., atol=3.e-11)
    assert result.moment_mu_b.shape == (2, 4)
    assert np.all((result.omitted_population >= 0.) & (result.omitted_population <= 1.))
    # The reference and its derivative at B=0 include all states.
    h = .00003
    diff = az.magnetization(m, 2.5, [-h, h], ncut=n, orientation=u)
    target = m.field_susceptibility(2.5, 0., orientation=u).zero_cm3_mol
    assert_allclose(MOLAR*np.diff(diff.moment_mu_b)/(2*h), target, rtol=2e-9)


def test_boundary_crossing_has_no_thermal_pole():
    m = system([0., 1.])
    # Force the highest retained level to cross the omitted one.
    op = m.moment.copy()
    op[2, 0, 0] = 1.
    m = aniso.SpinOrbitModel(m.energies_cm, m.spin, op)
    u = [0., 0., 1.]
    b = np.array([.5, 1.-1e-8, 1., 1.+1e-8, 1.2])/MUB_CM
    result = az.magnetization(m, 3., b, ncut=1, orientation=u)
    assert_allclose(result.min_gap_cm, 1.-MUB_CM*b, atol=1.e-14)
    assert np.isnan(result.virtual_mu_b[1:]).all()
    assert np.isfinite(result.virtual_mu_b[0])
    assert_allclose(result.moment_mu_b, [reference(m, 1, u, 3., f) for f in b], atol=5e-11)


def test_gauge_rotations_in_both_blocks():
    m = system([0., 0., 3., 3., 7., 7.])
    rng = np.random.default_rng(84)
    q = block_diag(*(np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
                     for _ in range(3)))
    rotated = aniso.SpinOrbitModel(m.energies_cm, m.spin, q.conj().T @ m.orbital @ q)
    b = [-.07, .07, 0., .07]
    results = [az.magnetization(x, 2., b, ncut=3, order=17) for x in [m, rotated]]
    for key in ('moment_mu_b', 'virtual_mu_b', 'projected_mu_b', 'omitted_population',
                'min_gap_cm'):
        a, c = [getattr(x, key) for x in results]
        assert_allclose(a, c, atol=2e-14)
        if key.endswith('mu_b'):
            assert_allclose(a, [-a[1], a[1], 0., a[1]], atol=1e-14)
    assert all(x.selection.expanded and x.selection.states == 4 for x in results)


def test_full_is_ordinary_magnetization():
    m = system([0., 0., 12., 12.])
    for opt in [{}, {'ncut': 4}, {'ncut': 3}, {'erat': 1.}, {'encu': (100, 100)}]:
        result = az.magnetization(m, 10., 3., order=5, **opt)
        target = aniso_data.magnetization(m, 10., 3., order=5)
        assert_allclose(result.moment_mu_b, target)
        assert_allclose(result.virtual_mu_b, target)
        assert_allclose(result.projected_mu_b, target)
        assert result.omitted_population == 0 and result.min_gap_cm == np.inf
    pair = aniso.couple([aniso.Center(m, 2)]*2)
    with pytest.raises(ValueError, match='single ensemble'):
        az.magnetization(pair, 10., 3., ncut=2)


@pytest.mark.parametrize('request_', [dict(ncut=0), dict(ncut=-1), dict(ncut=True), dict(ncut=1.2),
                                     dict(erat=-.12), dict(erat=1.2), dict(erat=np.nan),
                                     dict(erat=[.5]), dict(encu=(2, -1)), dict(encu=(1., 1.)),
                                     dict(encu=3), dict(orientation=[0, 0, 0])])
def test_invalid(request_):
    with pytest.raises(ValueError):
        az.magnetization(system([0., 4.]), 2., 1., **request_)


def test_orca7_priorities_and_cutoff_conventions():
    from benchmarks import aniso_zeeman as bench

    archive, co = bench.replay()
    cases = archive['cases']
    assert set(bench.DRIVERS) == {k for k, v in cases.items() if 'driver_input' in v}
    assert cases['default']['moment'] == cases['elow']['moment']
    assert cases['default']['states'] == 2 and cases['emanual']['states'] == 10
    assert cases['all']['moment'] == cases['n4']['moment']
    assert cases['both']['moment'] == cases['bothrev']['moment'] == cases['emanual']['moment']
    assert cases['n1']['moment'][0][0] < 0. < cases['n2']['moment'][0][0]
    assert cases['rhalf']['states'] == 28 and cases['n20']['states'] == 20
    assert cases['rhalf']['moment'] == cases['n28']['moment']
    systems = [bench.model(co), bench.model(archive['cobalt'])]
    expanded = set()
    for name, row in cases.items():
        m = systems[int(name.startswith('cl_'))]
        sel = az.select(m, np.array(row['temperature'])[:, None], row['field'],
                        **bench.keywords(row['input']))
        if sel.expanded:
            expanded.add(name)
        assert sel.requested == row['header']
        if name.startswith('xf_'):
            assert row['states'] == 40
            assert row['moment'] == cases['n40']['moment']
            assert row['approximate'] == (name != 'xf_n40')
            continue
        assert sel.requested == row['states']
        assert_allclose(sel.cutoff_cm, row['cutoff_cm'], rtol=1e-6, atol=1e-8)
    assert expanded == {'n1', 'n3', 'n5', 'cl_n1'}


@pytest.mark.parametrize('key', ['n2', 'hot2', 'cl_n2', 'cl_n4', 'strong4'])
def test_native_virtual_moments_and_full_diagonalization(key):
    from benchmarks import aniso_zeeman as bench

    archive, co = bench.replay()
    cases = archive['cases']
    m = bench.model(archive['cobalt'] if key.startswith('cl_') else co)
    row = cases[key]
    out = az.magnetization(m, np.array(row['temperature'])[:, None], row['field'],
                           **bench.keywords(row['input']), order=31)
    assert_allclose(out.virtual_mu_b, row['moment'], rtol=0., atol=7.e-7)
    full = {'n2': 'n40', 'hot2': 'hotall', 'cl_n2': 'cl_n40', 'cl_n4': 'cl_n40',
            'strong4': 'strongall'}[key]
    exact = np.array(cases[full]['moment'])
    if key == 'hot2':
        assert out.omitted_population.max() > .34
        assert abs(out.moment_mu_b[-1, -1]-exact[-1, -1]) < 3.3e-5
        assert abs(out.virtual_mu_b[-1, -1]-exact[-1, -1]) > .02
    if key == 'cl_n4':
        assert np.max(abs(out.moment_mu_b-exact)) < 6.e-5
    if key == 'cl_n2':
        assert np.max(abs(out.moment_mu_b-exact)) > .06
    assert np.max(abs(out.moment_mu_b-exact)) < np.max(abs(out.projected_mu_b-exact))


def test_angular_convergence_low_temperature():
    from benchmarks import aniso_zeeman as bench

    archive, co = bench.replay()
    m = bench.model(co)
    values = []
    for name in ['example', 'example19', 'example23', 'example28']:
        row = archive['cases'][name]
        result = az.magnetization(m, 1.8, 10., encu=(250, 150), order=bench.ORDERS[row['angular']])
        values.append(result.virtual_mu_b.item())
        assert_allclose(values[-1], row['moment'][0][-1], rtol=0., atol=1.5e-7)
    assert abs(values[1]-values[0]) > 6e-4
    assert abs(values[3]-values[2]) < 3e-6
