"""Mixed GVPT2 state properties, from independent oscillators to molecular SCF."""
from itertools import permutations

import numpy as np
import pytest
from pyscf.data import nist

from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_resonance as vr


def _field(*omega):
    m = len(omega)
    return dict(omega=np.array(omega), cubic=np.zeros((m,)*3), quartic=np.zeros((m,)*4),
                rotational=np.zeros(3), zeta=np.zeros((3, m, m)), watson=0.)


def _set(t, idx, value):
    for p in permutations(idx):
        t[p] = value


def _fermi(s=1.):
    ff = _field(.004, .008)
    _set(ff['cubic'], (0, 0, 1), .00048*s)
    _set(ff['cubic'], (0, 0, 0), .00019*s)
    _set(ff['cubic'], (1, 1, 1), -.0003*s)
    _set(ff['quartic'], (0, 0, 0, 0), .00014*s*s)
    _set(ff['quartic'], (0, 0, 1, 1), .00008*s*s)
    _set(ff['quartic'], (1, 1, 1, 1), .00008*s*s)
    p = dict(equilibrium=1.1, first=s*np.array([.8, -.4]),
             second=s*s*np.array([[.15, .03], [.03, -.19]]))
    return ff, p


def _direct(s, size):
    # Dense Cartesian product, independent of the GVPT2 ladder code,
    # screening and transformation. Frequencies form an exact Fermi dyad.
    a = np.diag(np.sqrt(np.arange(1., size)), 1)
    q = (a+a.T)/np.sqrt(2.)
    x = np.kron(q, np.eye(size))
    y = np.kron(np.eye(size), q)
    x2, y2 = x @ x, y @ y
    v3 = .00048/2*x2 @ y + .00019/6*x2 @ x - .0003/6*y2 @ y
    v4 = .00014/24*x2 @ x2 + .00008/4*x2 @ y2 + .00008/24*y2 @ y2
    n = np.arange(size)+.5
    h = np.diag((.004*n[:, None]+.008*n).ravel()) + s*v3+s*s*v4
    p = s*(.8*x-.4*y)+s*s*(.15/2*x2+.03*x @ y-.19/2*y2)
    e, u = np.linalg.eigh(h)
    return e[:4], 1.1+np.diag(u[:, :4].T @ p @ u[:, :4])


def test_fermi_dyad_and_vacuum_converge_to_direct_oscillator_orders():
    err = []
    for s in (.4, .2, .1):
        ff, p = _fermi(s)
        model = vr.Model(ff, quanta=3)
        assert len(model.resonances) == 1
        np.testing.assert_allclose(_direct(s, 11), _direct(s, 14), atol=1e-11, rtol=0.)
        e, value = _direct(s, 14)
        order = np.argsort(model.energy)[:4]
        result = model.average(**p)
        error = abs(value-result['state_value'][order])
        err.append([error[0], max(error[2:]),
                    max(abs((model.energy[order]+model.zpe)/an.CM-e))])
    # Odd powers vanish for the vacuum. A split doublet can retain odd powers.
    ratios = np.array(err[:-1])/err[1:]
    assert np.all((ratios[:, 0] > 14.) & (ratios[:, 0] < 18.))
    assert np.all((ratios[:, 1:] > 6.) & (ratios[:, 1:] < 10.))
    assert np.max(err[-1]) < 1e-5


def test_resonant_first_order_matrix_removes_only_the_pole():
    # H1 = f/2 q0² q1. The commutator for q1 evaluated on |0,0>
    # involves |0,1>, outside the resonance. Its diagonal is -f/(4*w1).
    ff = _field(.004, .008)
    f = .00048
    _set(ff['cubic'], (0, 0, 1), f)
    m = vr.Model(ff, quanta=2, window=0.)
    p = dict(equilibrium=5., first=[0., 1.], second=np.zeros((2, 2)))
    z = m.average(**p)
    assert z['mechanical'] == pytest.approx(-f/(4*.008), abs=1e-14)
    assert z['value'] == pytest.approx(5.-f/(4*.008), abs=1e-14)
    op = m.matrix(**p, basis='product')
    # The bare transition remains. q0² q1 also mixes |0,0> with |2,1>,
    # which lies beyond the two-quantum model and contributes to <2,0|P|0>.
    assert op[2, 0] == pytest.approx(1/np.sqrt(2), abs=1e-14)
    assert op[3, 0] == pytest.approx(-f/4/(.008+.008)/np.sqrt(2), abs=1e-14)
    assert np.isfinite(op).all()
    assert np.max(m.incomplete_weight) > .99
    assert m.ensemble(max_tail=0.)['incomplete_population'] == 0.


def test_darling_dennison_keeps_the_offdiagonal_property_and_trace():
    # <10|q0³ q1|01> = 3/4, so the quartic coupling is phi/8.
    ff = _field(.006, .006)
    f = .00016
    _set(ff['quartic'], (0, 0, 0, 1), f)
    m = vr.Model(ff, quanta=2)
    r = m.average(0., [0., 0.], [[0., 1.], [1., 0.]])
    order = 1+np.argsort(m.energy[1:3])
    np.testing.assert_allclose(m.energy[order]/an.CM, [.006-f/8, .006+f/8], atol=1e-15)
    # The two diagonal product-state values vanish. Rotating the complete
    # matrix generates the observable +/-1/2, with trace preserved.
    np.testing.assert_allclose(r['state_value'][order], [-.5, .5], atol=1e-14)
    weights = np.eye(len(m.energy))[order]
    got = m.average(1., [0., 0.], [[0., 1.], [1., 0.]], populations=weights)
    np.testing.assert_allclose(got['value'], [.5, 1.5], atol=1e-14)
    assert got['harmonic_tail'] is None


def test_state_moments_with_no_mixing_even_on_the_last_shell():
    ff = _field(.00435, .0062, .0099)
    rng = np.random.default_rng(330)
    c = rng.normal(size=(3,)*3)*.0004
    ff['cubic'] = np.mean([c.transpose(i) for i in permutations(range(3))], axis=0)
    model = vr.Model(ff, quanta=4, window=0.)
    assert not model.resonances
    s = model.states+.5
    u = -.5*np.einsum('ijj,nj->ni', ff['cubic'], s)/ff['omega']
    np.testing.assert_allclose(model.moments['square'], s[:, :, None]*np.eye(3), atol=2e-14)
    np.testing.assert_allclose(model.moments['mechanical'], u, atol=2e-14)
    np.testing.assert_allclose(model.moments['linear'], 0., atol=2e-14)
    first = rng.normal(size=(3, 2, 3))
    second = rng.normal(size=(3, 3, 2, 3))
    equilibrium = rng.normal(size=(2, 3))
    a = model.average(equilibrium, first, second+second.swapaxes(0, 1))
    b = va.average(ff, equilibrium, first, 2*np.einsum('iixy->ixy', second))
    for key in ('value', 'mechanical', 'electrical', 'correction'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-14)



def test_shared_levels_dipole_surface_and_rerotation():
    # Force a small resonance network (including a 1:1 interaction) where
    # even the bare linear property has nonzero state expectations.
    ff, _ = _fermi(.025)
    ff['omega'] = np.array([.0003, .00045])
    _set(ff['quartic'], (0, 0, 0, 1), .00002)
    rng = np.random.default_rng(1)
    d2 = rng.normal(size=(2, 2, 3))
    ff.update(has_dipole=True, dipole1=rng.normal(size=(2, 3)), dipole2=d2+d2.swapaxes(0, 1),
              dipole3=np.zeros((2, 2, 2, 3)), inverse_inertia1=np.zeros((3, 2)),
              inverse_inertia2=np.zeros((3, 2, 2)))
    kw = dict(quanta=3, martin=0., shift=0.)
    m = vr.Model(ff, **kw)
    ref = an.vpt2(ff, **kw)
    np.testing.assert_array_equal(m.states[1:], ref['states'])
    np.testing.assert_allclose(m.energy[1:], ref['energy'], atol=1e-12)
    np.testing.assert_allclose(m.vectors[1:, 1:], ref['vectors'], atol=1e-12)
    assert m.zpe == pytest.approx(an.zero_point(ff)['zpe'], abs=1e-12)
    mu = [1., 2., 3.]
    p = m.matrix(mu, ff['dipole1'], ff['dipole2'], basis='product')
    two = m.states[1:].sum(axis=1) == 2
    np.testing.assert_allclose(p[1:, 0][two], ref['deperturbed']['moment'][two], atol=1e-12)
    mixed = m.matrix(mu, ff['dipole1'], ff['dipole2'])
    np.testing.assert_allclose(mixed, np.einsum('ai,abx,bj->ijx', m.vectors, p, m.vectors),
                               atol=1e-13)
    r = m.dipole(mu, [0., 50., 150.])
    assert abs(r['state_linear']).max() > 1e-4
    np.testing.assert_allclose(r['state_value'], np.einsum('iix->ix', mixed), atol=1e-13)
    np.testing.assert_allclose(r['state_correction'], r['state_value']-mu, atol=1e-13)
    np.testing.assert_allclose(r['value'][0], va.dipole(ff, mu)['value'], atol=1e-13)
    # Any orthogonal change of representation of the retained product
    # states must transform both operators and mixing vectors.
    u, _ = np.linalg.qr(rng.normal(size=(len(p),)*2))
    pc = np.einsum('ai,abx,bj->ijx', u, p, u)
    c = u.T @ m.vectors
    rho = np.einsum('as,ts,bs->tab', c, r['populations'], c)
    np.testing.assert_allclose(np.einsum('tab,bax->tx', rho, pc), r['value'], atol=1e-13)
    np.testing.assert_allclose(np.einsum('iix->x', p), r['state_value'].sum(axis=0), atol=1e-13)


def test_mode_rotation_changes_labels_but_preserves_degenerate_thermal_averages():
    ff = _field(.004, .004, .008)
    rng = np.random.default_rng(2)
    z = rng.normal(size=(3, 3, 3))
    ff.update(rotational=np.array([3e-6, 8e-6, 5e-6]), zeta=z-z.swapaxes(1, 2))
    for i in range(2):
        _set(ff['cubic'], (i, i, 2), .00031)
    p1 = rng.normal(size=(3, 2, 2))
    a = rng.normal(size=(3, 3, 2, 2))
    p2 = a+a.swapaxes(0, 1)
    c, s = np.cos(.62), np.sin(.62)
    u = np.array([[c, s, 0.], [0., 0., -1.], [-s, c, 0.]])
    rotated = dict(ff, omega=ff['omega'][[0, 2, 1]],
                   cubic=np.einsum('ai,bj,ck,ijk->abc', u, u, u, ff['cubic']),
                   zeta=np.einsum('ai,bj,kij->kab', u, u, ff['zeta']))
    m, n = vr.Model(ff), vr.Model(rotated)
    np.testing.assert_allclose(np.sort(m.energy), np.sort(n.energy), atol=2e-10)
    p = np.zeros((2, 2))
    t = [0., 250., 1800.]
    r = m.average(p, p1, p2, t)
    a = n.average(p, np.einsum('ai,ixy->axy', u, p1),
                  np.einsum('ai,bj,ijxy->abxy', u, u, p2), t)
    for key in ('electrical', 'mechanical', 'linear', 'value', 'incomplete_population'):
        np.testing.assert_allclose(r[key], a[key], atol=2e-12)


def test_harmonic_geometric_series_truncation_and_population_limits():
    ff = _field(.002)
    p = dict(equilibrium=.3, first=[.27], second=[[.34]])
    small = vr.Model(ff, quanta=2)
    large = vr.Model(ff, quanta=31)
    t = np.array([0., 100., 420., 2000.])
    r = small.average(**p, temperature=t)
    ratio = np.r_[0., np.exp(-.002*nist.HARTREE2J/(nist.BOLTZMANN*t[1:]))]
    exact = ratio[:, None]**np.arange(3)
    np.testing.assert_allclose(r['populations'], exact/exact.sum(axis=1, keepdims=True), atol=1e-14)
    np.testing.assert_allclose(r['harmonic_tail'], ratio**3, atol=1e-14)
    np.testing.assert_allclose(r['top_population'], r['populations'][:, -1], atol=1e-14)
    with pytest.raises(ValueError, match='truncation'):
        small.average(**p, temperature=t, max_tail=.01)
    better = large.average(**p, temperature=t[:3], max_tail=1e-14)
    np.testing.assert_allclose(better['harmonic_tail'], ratio[:3]**32, atol=0., rtol=1.e-12)
    ref = va.average(ff, .3, [.27], [.34], t[:3])
    np.testing.assert_allclose(better['value'], ref['value'], atol=2e-14)
    one = small.average(**p, populations=[0., 0., 1.])
    assert one['value'] == pytest.approx(.3+.17*2.5)
    assert one['temperature'] is None and one['top_population'] == 1.
    assert one['mean_excitation'] == pytest.approx(.004*an.CM)
    np.testing.assert_array_equal(small.ensemble(1e-280)['populations'], [1., 0., 0.])
    np.testing.assert_allclose(small.ensemble(1e220)['populations'], np.ones(3)/3)
    assert small.ensemble(1e220)['harmonic_tail'] == 1.


def test_incomplete_fermi_partner_checked_even_for_specified_state():
    ff, p = _fermi()
    a = vr.Model(ff, quanta=1)
    assert a.incomplete == ['v1']
    with pytest.raises(ValueError, match='truncation'):
        a.average(**p, populations=[0., 0., 1.], max_tail=.1)
    b = vr.Model(ff, quanta=2)
    r = b.average(**p, populations=np.eye(6)[[2, 3]], max_tail=.1)
    np.testing.assert_allclose(r['incomplete_population'], 0., atol=1.e-14)
    assert min(r['top_population']) > .4
    assert max(r['top_population']) < .6



def test_second_order_truncation_exposes_a_missing_one_to_three_partner():
    ff = _field(.003, .009)
    _set(ff['quartic'], (0, 0, 0, 1), .0002)
    a, b = vr.Model(ff, quanta=1), vr.Model(ff, quanta=3)
    assert not a.incomplete and a.possible_second == ['v1']
    assert a.ensemble(populations=[0., 0., 1.])['exposed_population'] == 1.
    with pytest.raises(ValueError, match='increase quanta'):
        a.ensemble(populations=[0., 0., 1.], max_tail=.001)
    z = b.ensemble(populations=np.eye(len(b.energy))[2], max_tail=.001)
    assert z['exposed_population'] == pytest.approx(0., abs=1e-14)
    assert abs(b.energy[2]-a.energy[2]) > 1.


def test_single_stencil_full_hessian_with_mixed_scalar_and_tensor_derivatives():
    ff, surf = _fermi()
    ff['displacement'] = np.eye(3)[:2, None, :]
    count = []
    x0 = np.array([[.1, .2, .3]])
    tensor = np.arange(12.).reshape(2, 2, 3)
    a, b = surf['first']
    c, d, e = surf['second'][0, 0], surf['second'][1, 1], surf['second'][0, 1]

    def sample(coords):
        count.append(1)
        x, y = (coords-x0).ravel()[:2]
        value = 1.1+a*x+b*y+.5*(c*x*x+d*y*y)+e*x*y+3.*x**3-1.2*x*x*y*y
        return {'scalar': value, 'tensor': value*tensor}

    args = va.surfaces(ff, x0, sample, mixed=True, extrapolate=True)
    assert len(count) == 17
    diagonal = va.surfaces(ff, x0, sample, extrapolate=True)
    for key in args:
        np.testing.assert_array_equal(args[key]['first'], diagonal[key]['first'])
        np.testing.assert_array_equal(np.einsum('ii...->i...', args[key]['second']),
                                      diagonal[key]['second'])
    for key in ('equilibrium', 'first', 'second'):
        np.testing.assert_allclose(args['scalar'][key], surf[key], atol=1e-12)
        np.testing.assert_allclose(args['tensor'][key], np.multiply.outer(surf[key], tensor),
                                   atol=2e-11)
    m = vr.Model(ff, quanta=4)
    r = m.average(**args['tensor'], temperature=[0., 300.])
    scalar = m.average(**surf, temperature=[0., 300.])['value']
    np.testing.assert_allclose(r['value'], np.multiply.outer(scalar, tensor), atol=3e-11)
    with pytest.raises(ValueError, match='mixed'):
        va.surfaces(ff, x0, sample, mixed='no')
    with pytest.raises(ValueError, match='supplied'):
        va.scf_surfaces(None, mixed=True)


def test_finite_step_mixed_stencil_obeys_mode_sign_changes():
    ff, _ = _fermi()
    ff['displacement'] = np.eye(3)[:2, None, :]
    sign = np.array([-1., 1.])
    other = dict(ff, displacement=sign[:, None, None]*ff['displacement'])

    def sample(coords):
        x, y = coords[0, :2]
        return {'p': x*y+x**4-1.4*x*x*y*y+np.exp(.6*x-.7*y)}

    def surface(field):
        return va.surfaces(field, np.zeros((1, 3)), sample, step=.25, mixed=True)['p']

    a, b = surface(ff), surface(other)
    np.testing.assert_allclose(b['first'], sign*a['first'], atol=1.e-15, rtol=0.)
    np.testing.assert_allclose(b['second'], np.outer(sign, sign)*a['second'], atol=1.e-15, rtol=0.)


def test_degeneracy_unstable_energies_and_input_guards():
    ff = _field(.006, .006)
    m = vr.Model(ff, quanta=1)
    with pytest.raises(ValueError, match='degenerate'):
        m.ensemble(populations=[0., 1., 0.])
    assert m.ensemble(populations=[0., .5, .5])['mean_excitation'] == pytest.approx(.006*an.CM)
    for bad in ([2., -1., 0.], [0., 1.], [0., .5, .2], [[[]]], 1., [np.nan, 0., 1.]):
        with pytest.raises(ValueError, match='populations'):
            m.ensemble(populations=bad)
    for bad in (-1., [np.inf], [[0.]]):
        with pytest.raises(ValueError, match='temperature'):
            m.ensemble(bad)
    with pytest.raises(ValueError, match='choose'):
        m.ensemble(2., populations=[1., 0., 0.])
    with pytest.raises(ValueError, match='probability'):
        m.ensemble(max_tail=1.5)
    with pytest.raises(ValueError, match='dipole'):
        m.dipole(np.zeros(3))
    with pytest.raises(ValueError, match='basis'):
        m.matrix(0., [1., 1.], np.eye(2), basis='bare')
    with pytest.raises(ValueError, match='shape'):
        m.average(0., [1., 1.], [0., 0.])
    with pytest.raises(ValueError, match='symmetric'):
        m.average(0., [1., 1.], [[0., 1.], [0., 0.]])
    with pytest.raises(ValueError, match='first'):
        m.average(0., [0., np.nan], np.eye(2))
    with pytest.raises(NotImplementedError, match='real'):
        m.average(1j, [1., 0.], np.eye(2))
    for q in (True, .1, 0, -2):
        with pytest.raises(ValueError, match='quanta'):
            vr.Model(ff, quanta=q)
    with pytest.raises(MemoryError, match='max_memory'):
        vr.Model(ff, quanta=1000)
    with pytest.raises(ValueError, match='four-mode'):
        vr.Model(dict(_field(.01, .02, .03, .04), pairs=[]))
    with pytest.raises(ValueError, match='cubic'):
        vr.Model(dict(omega=ff['omega'], cubic_ijj=np.zeros((2, 2))))
    with pytest.raises(ValueError, match='antisymmetric'):
        vr.Model(dict(ff, zeta=np.ones_like(ff['zeta'])))
    with pytest.raises(ValueError, match='minimum'):
        vr.Model(_field(1.e-6))
    ff['cubic'][0, 0, 1] = .1
    with pytest.raises(ValueError, match='symmetric'):
        vr.Model(ff)
    ff = _field(.003)
    ff['quartic'][0, 0, 0, 0] = -.02
    with pytest.raises(ValueError, match='nonpositive excitation'):
        vr.Model(ff).ensemble(0.)



@pytest.fixture(scope='module')
def co2():
    from pyscf import gto, scf

    # Optimized RHF/3-21G geometry. One mixed displacement pair covers
    # the only quartic with four distinct indices of this linear molecule.
    mol = gto.M(atom='C 0 0 0; O 0 0 2.18406940; O 0 0 -2.18406940',
                unit='Bohr', basis='3-21g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, direct_scf_tol=1e-15)
    ff = an.force_field(mf, pairs=[(0, 1)])
    _, p = va.scf_surfaces(mf, ('efg', 'dipole'), ff=ff, mixed=True)
    return mf, ff, p


def test_co2_fermi_components_and_shared_electronic_surfaces(co2):
    _, ff, p = co2
    m = vr.Model(ff)
    assert {(0, 0, 2), (1, 1, 2)} <= {r['modes'] for r in m.resonances}
    stretch = m.labels.index('v2')
    pair = np.flatnonzero(m.vectors[stretch]**2 > .01)
    np.testing.assert_allclose(np.sort(m.energy[pair]), [1304.468, 1438.758], atol=.01, rtol=0.)
    assert .15 < min(m.vectors[stretch, pair]**2) < .35
    r = m.average(**p['efg'], temperature=[0., 298.15, 500.])
    np.testing.assert_allclose(r['value'][0, 0, 2, 2], -.375662, atol=1e-5, rtol=0.)
    assert abs(np.diff(r['state_value'][pair, 0, 2, 2])).item() > .001
    assert r['harmonic_tail'][1] < 2e-5
    assert r['incomplete_population'][2] > 1e-4
    # Use the same electronic samples so differencing noise between two
    # independent sets of SCFs does not enter this zero-point identity.
    diagonal = dict(p['efg'], second=np.einsum('ii...->i...', p['efg']['second']))
    # GVPT2 omits |phi| <= 1e-14 Eh in the cubic oscillator polynomial.
    # Check both identical screening and the bound on the full sum.
    threshold = 1.e-14
    screened = dict(ff, cubic=np.where(abs(ff['cubic']) > threshold, ff['cubic'], 0.))
    np.testing.assert_allclose(va.average(screened, **diagonal)['value'], r['value'][0],
                               atol=1e-13, rtol=0.)
    omitted = len(m.harmonic)*threshold/(4*ff['omega'])
    bound = np.tensordot(omitted, abs(diagonal['first']), axes=1)
    assert np.all(abs(va.average(ff, **diagonal)['value']-r['value'][0]) <= bound+1e-13)
    np.testing.assert_allclose(m.dipole(p['dipole']['equilibrium'])['value'], 0., atol=1.e-7)


def test_gpu_mixed_co2_tensor_on_the_same_modes(co2):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.is_available():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from pyscf import scf

    mf, ff, cpu = co2
    ref = scf.RHF(mf.mol).to_gpu().run(conv_tol=1e-12, direct_scf_tol=1e-15)
    assert isinstance(ref.mo_coeff, cp.ndarray)
    _, gpu = va.scf_surfaces(ref, ('efg', 'dipole'), ff=ff, mixed=True)
    model = vr.Model(ff)
    for name in ('efg', 'dipole'):
        np.testing.assert_allclose(gpu[name]['second'], cpu[name]['second'], atol=2.e-5, rtol=0.)
        host = model.average(**cpu[name], temperature=[0., 298.15, 500.])
        device = model.average(**gpu[name], temperature=[0., 298.15, 500.])
        for key in ('state_value', 'value', 'mechanical', 'electrical'):
            np.testing.assert_allclose(device[key], host[key], atol=2.e-5, rtol=0.)
