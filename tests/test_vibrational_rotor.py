"""Quantum centrifugal shifts against independent angular and radial problems."""
from itertools import permutations

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_rotor as vr

KB = nist.BOLTZMANN/nist.HARTREE2J


def _dense(b, j):
    """Build complex spin matrices in the fixed z basis with no parity split."""
    z = np.arange(-j, j+1, dtype=float)
    plus = np.diag(np.sqrt((j-z[:-1])*(j+z[:-1]+1)), -1)
    components = np.array([.5*(plus+plus.T), (plus-plus.T)/(2j), np.diag(z)])
    square = components @ components
    h = np.einsum('i,iab->ab', b, square)
    e, c = np.linalg.eigh(h)
    return e, np.einsum('ka,ikl,la->ai', c.conj(), square, c).real


def _reference(b, temp, last):
    q = 0.
    moment = np.zeros(len(b))
    for j in range(last+1):
        if len(b) == 2:
            e = np.array([b[0]*j*(j+1)])
            x = np.full((1, 2), j*(j+1)/2)
        else:
            e, x = _dense(b, j)
        weight = (2*j+1)*np.exp(-e/(KB*temp))
        q += weight.sum()
        moment += weight @ x
    return q, moment/q


def test_symmetric_top_limits_and_oblate_sign():
    for a, b, c in [(9., 6., 6.), (9., 9., 6.), (6., 6., 6.), (8., 7., 6.)]:
        e, _ = vr._shell(np.array([a, b, c]), 1)
        np.testing.assert_allclose(np.sort(e), [b+c, a+c, a+b], atol=1e-14)
    # For an oblate top the K != 0 levels lie below K=0.
    for a, b, c in [(9., 6., 6.), (9., 9., 6.), (6., 6., 6.)]:
        for j in (1, 2, 9):
            e, proj = vr._shell(np.array([a, b, c]), j)
            axis = a if b == c else c
            expected = b*j*(j+1)+(axis-b)*np.arange(-j, j+1)**2
            np.testing.assert_allclose(np.sort(e), np.sort(expected), atol=1.e-12)
            np.testing.assert_allclose(proj.sum(axis=1), j*(j+1), atol=1.e-12)


def test_cold_linear_free_energy_resolves_the_first_excited_shell():
    b = 1.4e-4
    t = 2*b/(50*KB)
    r = vr.ensemble([b]*2, t, rtol=1.e-30)
    assert r['last_j'] == 1
    # Z rounds to 1, but the first excited-shell free energy is resolvable.
    np.testing.assert_allclose(r['free_energy'], -KB*t*3*np.exp(-50.), atol=0., rtol=1.e-13)
    np.testing.assert_allclose(r['mean_j2'], [3*np.exp(-50.)]*2, atol=0., rtol=1.e-13)


def test_population_cutoff_bound_propagates_to_the_observable():
    rng = np.random.default_rng(77)
    ff = dict(omega=np.array([.009, .016]), rotor='nonlinear', cubic_ijj=np.zeros((2, 2)),
              rotational=[.00021, .00013, .00011], inverse_inertia1=rng.normal(size=(3, 2))*1.e-5)
    p = dict(equilibrium=np.zeros((3, 3)), first=rng.normal(size=(2, 3, 3)),
             second=np.zeros((2, 3, 3)), temperature=[0., 115., 440.], rotation='quantum')
    tight = va.average(ff, **p, rotor_options={'rtol': 1.e-13})
    loose = va.average(ff, **p, rotor_options={'rtol': .05})
    assert loose['centrifugal_error'].shape == (3, 3, 3)
    delta = abs(tight['centrifugal']-loose['centrifugal'])
    assert delta.max() > 1.e-9
    assert np.all(delta <= loose['centrifugal_error']+tight['centrifugal_error'])


@pytest.mark.parametrize('constants', [[1.1, 1.1], [2.7, 1.8, 1.1], [2.7, 2.7, 1.1],
                                      [2.7, 1.1, 1.1], [1.1, 1.1, 1.1], [1.1+1.e-12, 1.1, .8]])
def test_partition_moments_and_error_bounds(constants):
    b = np.array(constants)*1e-4
    temps = [180., 23., 180., 0.]
    r = vr.ensemble(b, temps, rtol=1e-7)
    assert r['mean_j2'].shape == (len(temps), len(b))
    assert r['last_j'][0] == r['last_j'][2] > r['last_j'][1] > 0
    assert r['partition'][-1] == 1. and r['last_j'][-1] == 0
    np.testing.assert_array_equal(r['mean_j2'][-1], np.zeros(len(b)))
    for i, temp in enumerate(temps[:2]):
        q, x = _reference(b, temp, 23)
        assert abs(1-r['partition'][i]/q) <= r['partition_tail'][i]+2.e-14
        assert max(abs(r['mean_j2'][i]-x)) <= r['j2_error'][i]+2.e-13
        assert r['partition_tail'][i] <= 1.e-7
        assert r['j2_error'][i] <= 1.e-7*max(1., sum(x))
        exact = vr.ensemble(b, temp, rtol=1.e-13)
        np.testing.assert_allclose(exact['mean_j2'], x, atol=2.e-12, rtol=0.)
        assert exact['energy'] == pytest.approx(b @ x, abs=2.e-15)
        assert exact['free_energy'] == pytest.approx(-KB*temp*np.log(q), abs=2.e-16)
        if len(b) == 3:
            for j in (1, 6, 11):
                e, proj = vr._shell(b, j)
                np.testing.assert_allclose(np.sort(e), _dense(b, j)[0], atol=3.e-16, rtol=0.)
                np.testing.assert_allclose(proj @ b, e, atol=2.e-16, rtol=0.)
                assert proj.min() > -1.e-11


def _free_energy(b, t):
    # Dense, explicitly truncated spectra are independent of the adaptive
    # tridiagonal calculation used for the analytic response.
    return -KB*t*np.log(_reference(b, t, 21)[0])


def test_asymmetric_top_free_energy_derivative_and_axis_permutation():
    b = np.array([.00031, .00014, .00012])
    db = np.array([[1., -.3], [1.4, 1.2], [-.7, 2.]])*1.e-5
    ff = dict(rotational=b, inverse_inertia1=db, omega=np.array([.02, .013]), rotor='nonlinear')
    t = 195.
    r = vr.response(ff, t, rtol=1.e-13)
    for h in (.002, .001):
        numeric = [(_free_energy(b+h*x, t)-_free_energy(b-h*x, t))/(2*h) for x in db.T]
        np.testing.assert_allclose(numeric, r['gradient'], atol=4e-12, rtol=0.)
    for order in permutations(range(3)):
        idx = list(order)
        x = vr.response(dict(ff, rotational=b[idx], inverse_inertia1=db[idx]), t)
        np.testing.assert_allclose(x['mean_j2'], r['mean_j2'][idx], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(x['centrifugal'], -r['gradient']/ff['omega'], atol=1.e-12)


def _radial(scale, temp, size, jmax):
    # Unexpanded B(q)=B_e/(1+scale*d*q)^2 in a direct-product basis
    # of radial oscillator functions and quantum rotor states.
    w, b, d = .009, .00014, .045
    a = np.diag(np.sqrt(np.arange(1., size)), 1)
    q = (a+a.T)/np.sqrt(2.)
    x, u = np.linalg.eigh(q)
    rot = (u*(b/(1.+scale*d*x)**2)) @ u.T
    numerator = partition = 0.
    for j in range(jmax+1):
        e, v = np.linalg.eigh(np.diag(w*np.arange(size))+j*(j+1)*rot)
        p = (2*j+1)*np.exp(-e/(KB*temp))
        numerator += p @ np.diag(v.T @ q @ v)
        partition += p.sum()
    return numerator/partition


def test_linear_rotor_compared_to_direct_radial_hamiltonian():
    temp = 320.
    ff = dict(omega=[.009], rotor='linear', rotational=[.00014]*2,
              inverse_inertia1=[[-2*.00014*.045]]*2)
    c = vr.response(ff, temp)['centrifugal'][0]
    assert c > 0.
    errors = []
    for scale in (1., .5, .25):
        x = _radial(scale, temp, 17, 25)
        assert _radial(scale, temp, 22, 32) == pytest.approx(x, abs=2.e-13)
        errors.append(abs(x-scale*c))
    ratio = np.array(errors[:-1])/errors[1:]
    assert np.all((ratio > 7.5) & (ratio < 8.5))
    assert errors[-1] < 1.e-6


def test_zero_temperature_and_classical_high_temperature_tensor_limit():
    # Small rotational constants keep nuclear vibrations cold relative to
    # their spacings while reaching the high rotational temperature limit.
    b = np.array([3., 1.7, 1.1])*1.e-6
    db = np.array([[1., -.4], [1.3, .9], [.6, 2.]])*1.e-8
    ff = dict(omega=[.014, .011], cubic_ijj=[[.0007, .0001], [.0003, -.0001]],
              rotor='nonlinear', rotational=b, inverse_inertia1=db)
    grad = np.arange(12.).reshape(2, 2, 3)
    p = dict(equilibrium=np.ones((2, 3)), first=grad, second=grad*.04)
    t = [0., .001, 298.15]
    a = va.average(ff, **p, temperature=t, rotation='quantum')
    b0 = va.average(ff, **p, temperature=t)
    c = va.average(ff, **p, temperature=t, rotation=True)
    assert 'rotor' not in c and 'rotor' not in b0
    np.testing.assert_array_equal(a['value'][:2], b0['value'][:2])
    np.testing.assert_allclose(a['centrifugal'][-1], c['centrifugal'][-1], rtol=.001, atol=0.)
    assert abs(c['centrifugal'][1]).max() > 0.
    for k in ('mechanical', 'electrical'):
        np.testing.assert_array_equal(a[k], b0[k])
    np.testing.assert_allclose(a['value']-b0['value'], a['centrifugal'], atol=3.e-16)
    assert a['rotor']['last_j'][-1] > 100
    assert a['rotor']['centrifugal_error'].shape == (3, 2)


def _geometry(x, mass, modes, w):
    d = modes/np.sqrt(nist.AMU2AU*mass[:, None]*w[:, None, None])
    ff = dict(omega=w, mass=mass, coords=x, displacement=d)
    full = an._rotor(x, mass, modes, w)
    ff['rotor'] = full['rotor']
    return ff, full


def _constants_at(x, mass, dim):
    # Independent point-mass inertia tensor via cross product operators.
    m = mass*nist.AMU2AU
    r = x-m @ x/m.sum()
    cross = np.cross(r[:, None], np.eye(3))
    inertia = np.einsum('a,aij,aik->jk', m, cross, cross)
    return .5/np.linalg.eigvalsh(inertia)[-dim:]


@pytest.mark.parametrize('x,mass', [
    ([[0., 0., 0.], [0., 0., 1.72]], [1., 19.]),
    ([[0., 0., 0.], [0., .96, 1.12], [0., -1.64, .37]], [16., 1., 2.]),
    ([[0., 0., 0.], [1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]],
     [12., 1., 1., 1., 1.]),
])
def test_compact_geometry_matches_full_field_and_free_energy_on_rotated_axes(x, mass):
    from electrolites._harmonic_modes import _internal

    x, mass = np.array(x), np.array(mass)
    modes = _internal(x, mass).reshape(-1, *x.shape)
    w = np.linspace(.009, .017, len(modes))
    compact, full = _geometry(x, mass, modes, w)
    t = 42.
    a = vr.response(dict(full, omega=w), t, rtol=1e-13)
    b = vr.response(compact, t, rtol=1e-13)
    np.testing.assert_allclose(a['rotational'], b['rotational'], atol=1.e-16)
    np.testing.assert_allclose(a['gradient'], b['gradient'], atol=1.e-16)
    rotation = Rotation.from_rotvec([.39, .46, -.81]).as_matrix()
    rotated, _ = _geometry(x @ rotation+np.array([5., 3., -1.]), mass, modes @ rotation, w)
    c = vr.response(rotated, t)
    np.testing.assert_allclose(a['gradient'], c['gradient'], atol=1.e-14)
    # At a spherical top, individual sorted principal moments have cusps.
    # The free-energy derivative is nevertheless unique.
    for h in (.001, .0005):
        numeric = []
        for d in compact['displacement']:
            energies = [_free_energy(_constants_at(x+i*h*d, mass, len(a['rotational'])), t)
                        for i in (1., -1.)]
            numeric.append((energies[0]-energies[1])/(2*h))
        np.testing.assert_allclose(a['gradient'], numeric, atol=2.e-12, rtol=0.)


def test_bad_constants_bad_options_and_unconverged_cutoff():
    ff = dict(rotor='linear', omega=[.01], cubic_ijj=[[.0007]], rotational=[.00013]*2,
              inverse_inertia1=[[.0001], [.0001]])
    for b in ([.0001], [0., 1.], [.00013, .00014], [[.1, .1]], [.1, .1, .1, .1]):
        with pytest.raises(ValueError, match='rotational'):
            vr.ensemble(b)
    for bad in (-1., np.inf, [np.nan], [[0.]]):
        with pytest.raises(ValueError, match='temperature'):
            vr.response(ff, bad)
    for bad in (1., 0., -1., np.nan, False):
        with pytest.raises(ValueError, match='rtol'):
            vr.response(ff, rtol=bad)
    for bad in (True, .5, -1):
        with pytest.raises(ValueError, match='max_j'):
            vr.response(ff, max_j=bad)
    with pytest.raises(RuntimeError, match='increase max_j'):
        va.moments(ff, 300., rotation='quantum', rotor_options={'max_j': 1})
    assert vr.response(ff, [0., 1.e-50], max_j=0)['partition'].tolist() == [1., 1.]
    with pytest.raises(ValueError, match='rotor_options'):
        va.moments(ff, 300., rotation=False, rotor_options={'rtol': .01})
    with pytest.raises(ValueError, match='rotor_options'):
        va.moments(ff, 300., rotation='quantum', rotor_options={'wrong': 3})
    with pytest.raises(ValueError, match='rotor'):
        vr.response(dict(ff, rotor=None))
    with pytest.raises(ValueError, match='inverse_inertia1'):
        vr.response(dict(ff, inverse_inertia1=[[1., 1.]]))
    with pytest.raises(ValueError, match='nonlinear'):
        va.moments(ff, 300., rotation=True)
    with pytest.raises(ValueError, match='coordinates'):
        vr.response(dict(omega=[.01], rotor='linear', coords=np.zeros((2, 3)),
                         displacement=np.ones((1, 2, 3)), mass=[1., 19.]))


@pytest.fixture(scope='module')
def hdo():
    mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='sto-3g', verbose=0)
    mf = an.relax(scf.RHF(mol).run(conv_tol=1e-12))
    mass = [15.99491462, 1.007825032, 2.014101778]
    ff, p = va.scf_surfaces(mf, ('dipole', 'efg'), mass=mass)
    return mf, mass, ff, p


def test_molecular_hdo_dipole_efg_isotope_and_classical_limit(hdo):
    mf, mass, ff, p = hdo
    t = [0., 4., 77., 300.]
    field = an.force_field(mf, mass=mass)
    h2o = an.force_field(mf)
    r = va.average(ff, **p['dipole'], temperature=t, rotation='quantum')
    x = va.dipole(field, p['dipole']['equilibrium'], t, rotation='quantum')
    a = va.average(ff, **p['efg'], temperature=t, rotation='quantum')
    old = va.average(ff, **p['efg'], temperature=t, rotation=True)
    assert abs(a['centrifugal'][0]).max() == 0.
    assert 0. < abs(a['centrifugal'][1]).max() < abs(old['centrifugal'][1]).max()/10
    assert abs(x['centrifugal'][-1, 1]) > 1.e-8
    assert abs(a['centrifugal'][-1]).max() > 1.e-5
    np.testing.assert_allclose(x['rotor']['rotational'], r['rotor']['rotational'], atol=2.e-9)
    np.testing.assert_allclose(x['centrifugal'], r['centrifugal'], atol=2.e-7, rtol=0.)
    assert vr.response(h2o, 300.)['partition'] < x['rotor']['partition'][-1]
    np.testing.assert_allclose(r['by_mode'].sum(axis=1), r['correction'], atol=1.e-15)


def test_shared_rotor_solve_for_multiple_observables(hdo, monkeypatch):
    _, _, ff, p = hdo
    t = [0., 298.15]
    controls = {k: va.average(ff, **item, temperature=t, rotation='quantum')
                for k, item in p.items()}
    calls = []
    ensemble = vr.ensemble

    def count(*args, **kwargs):
        calls.append(1)
        return ensemble(*args, **kwargs)

    monkeypatch.setattr(vr, 'ensemble', count)
    shared = va.average_surfaces(ff, p, t, rotation='quantum')
    assert len(calls) == 1
    for k in p:
        for key in ('value', 'correction', 'by_mode', 'centrifugal_error'):
            np.testing.assert_array_equal(shared[k][key], controls[k][key])
    with pytest.raises(ValueError, match='equilibrium'):
        va.average_surfaces(ff, {'bad': {'first': 0.}})
    for setting in (False, True):
        batch = va.average_surfaces(ff, p, t, rotation=setting)
        np.testing.assert_array_equal(batch['efg']['value'],
                                      va.average(ff, **p['efg'], temperature=t,
                                                 rotation=setting)['value'])
    assert len(calls) == 1


def test_hdo_interchanging_isotopes_reflects_body_fixed_observables(hdo):
    mf, mass, ff, p = hdo
    swap = [0, 2, 1]
    reflected = np.diag([1., -1., 1.])
    mirrored, g = va.scf_surfaces(mf, ('dipole', 'efg'), mass=np.asarray(mass)[swap])
    t = [4., 77., 298.15]
    one = va.average_surfaces(ff, p, t, rotation='quantum')
    two = va.average_surfaces(mirrored, g, t, rotation='quantum')
    np.testing.assert_allclose(one['dipole']['rotor']['partition'],
                               two['dipole']['rotor']['partition'], rtol=1.e-11)
    for key, tol in [('centrifugal', 1.e-8), ('value', 2.e-6)]:
        mu = one['dipole'][key] @ reflected
        efg = reflected @ one['efg'][key][:, swap] @ reflected
        np.testing.assert_allclose(mu, two['dipole'][key], atol=tol, rtol=0.)
        np.testing.assert_allclose(efg, two['efg'][key], atol=tol, rtol=0.)


def test_gpu_hdo_thermal_centrifugal_correction(hdo):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.is_available():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    mf, mass, cpu, p = hdo
    ref = scf.RHF(mf.mol).to_gpu().run(conv_tol=1e-12, direct_scf_tol=1.e-15)
    assert isinstance(ref.mo_coeff, cp.ndarray)
    gpu, g = va.scf_surfaces(ref, ('dipole', 'efg'), mass=mass)
    t = [0., 12., 77., 298.15]
    host = va.average_surfaces(cpu, p, t, rotation='quantum')
    device = va.average_surfaces(gpu, g, t, rotation='quantum')
    for key in p:
        a, b = host[key], device[key]
        np.testing.assert_allclose(a['rotor']['mean_j2'], b['rotor']['mean_j2'], atol=1.e-10)
        np.testing.assert_allclose(a['centrifugal'], b['centrifugal'], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(a['value'], b['value'], atol=3.e-5, rtol=0.)
