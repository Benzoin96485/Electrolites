"""Spin-projected mechanical spectra of a homonuclear diatomic."""
from dataclasses import replace

import numpy as np
import pytest
from pyscf.data import nist

from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_rotor as vr

KB = nist.BOLTZMANN/nist.HARTREE2J
N14 = vr.SpinStatistics(nuclear_spin=1, electronic_parity=1, vibrational_parity=1)
O16 = replace(N14, nuclear_spin=0, electronic_parity=-1)


def _projection(spin, parity, b, temperature):
    """Project the explicit two-spin product basis for every rotational level."""
    m = np.arange(-spin, spin+1)
    pair = np.arange(len(m)**2).reshape(len(m), len(m))
    identity = np.eye(pair.size)
    swap = identity[pair.T.ravel()]
    fermion = not float(spin).is_integer()
    result = np.zeros((2, 2))
    for j in range(161):
        rotation = (-1)**j
        total = -1 if fermion else 1
        allowed = .5*(identity+total*parity*rotation*swap)
        label = int(np.trace(swap @ allowed) < 0)
        k = j*(j+1)
        weight = np.trace(allowed)*(2*j+1)*np.exp(-k*b/(KB*temperature))
        result[label] += weight*np.array([1., k])
    return result.T


@pytest.mark.parametrize('spin', [0, .5, 1, 1.5, 2., 2.5])
@pytest.mark.parametrize('sign', [-1, 1])
def test_spin_basis_projector(spin, sign):
    b = 2./an.CM
    spec = replace(N14, nuclear_spin=spin, electronic_parity=sign)
    t = [1.5, 23., 300.]
    for fixed in ([None, 1.] if spin == 0 else [None, 0., .317, 1.]):
        r = vr.ensemble([b]*2, t, spin=replace(spec, symmetric_fraction=fixed), rtol=1.e-12)
        assert 'ortho' not in r and 'para' not in r
        assert (r['antisymmetric'] is None) == (spin == 0)
        sectors = [r['symmetric']] if spin == 0 else [r['symmetric'], r['antisymmetric']]
        assert sum(x['spin_weight'] for x in sectors) == (2*spin+1)**2
        for i, temp in enumerate(t):
            z, numerator = _projection(spin, sign, b, temp)
            x = z[0]/z.sum() if fixed is None else fixed
            p = np.array([x, 1.-x])
            for j, sector in enumerate(sectors):
                assert sector['spin_exchange_parity'] == (-1)**j
                assert sector['rovibrational_parity']*sign*(-1)**j == (-1)**int(2*spin)
                assert sector['fraction'][i] == pytest.approx(p[j], abs=2.e-13)
                assert sector['partition'][i] == pytest.approx(z[j], rel=1.e-13)
                np.testing.assert_allclose(sector['mean_j2'][i], numerator[j]/(2*z[j]),
                                           atol=1.e-12, rtol=0.)
            take = p > 0
            mean = p[take] @ (numerator[take]/z[take])
            log_q = p[take] @ np.log(z[take]/p[take])
            assert r['partition'][i] == pytest.approx(np.exp(log_q), rel=3.e-13)
            assert r['free_energy'][i] == pytest.approx(-KB*temp*log_q, abs=2.e-17)
            np.testing.assert_allclose(r['mean_j2'][i], mean/2, rtol=0., atol=1.e-12)
            assert r['energy'][i] == pytest.approx(mean*b, abs=3.e-17)


@pytest.mark.parametrize('sign,first', [(1, 0), (-1, 1)])
def test_zero_spin_single_sector_and_cutoff(sign, first):
    b = 1.44/an.CM
    spin = replace(O16, electronic_parity=sign)
    with np.errstate(divide='raise', invalid='raise'):
        r = vr.ensemble([b]*2, [0., 1.e-250, 1.e-3], max_j=first, spin=spin)
    assert r['antisymmetric'] is None
    s = r['symmetric']
    assert s['spin_weight'] == 1 and s['origin'] == 2*first*b
    for key, value in [('odd_rotation_fraction', first), ('fraction', 1.),
                       ('scaled_partition', 2*first+1)]:
        np.testing.assert_array_equal(s[key], value)
    for key, value in [('mean_j2', first), ('last_j', first),
                       ('partition', 1.-first), ('energy', 2*first*b)]:
        np.testing.assert_array_equal(r[key], value)
    assert r['free_energy'][0] == 2*first*b
    if first:
        with pytest.raises(RuntimeError, match='J=1'):
            vr.ensemble([b]*2, 0., max_j=0, spin=spin)
    loose = vr.ensemble([b]*2, 300., rtol=.05, spin=spin)
    tight = vr.ensemble([b]*2, 300., rtol=1.e-13, spin=spin)
    assert loose['last_j'] % 2 == first
    assert abs(loose['partition']/tight['partition']-1) <= loose['partition_tail']+1.e-14
    assert abs(loose['mean_j2']-tight['mean_j2']).max() <= loose['j2_error']+1.e-13
    with pytest.raises(RuntimeError, match='tail'):
        vr.ensemble([b]*2, 300., max_j=int(loose['last_j'])-1, rtol=.05, spin=spin)


@pytest.mark.parametrize('spec', [N14, replace(N14, symmetric_fraction=.42), O16,
                                  replace(O16, electronic_parity=1)])
def test_direct_free_energy_derivative_and_stretch(spec):
    b, w, d = 1.7/an.CM, .011, .055
    ff = dict(omega=[w], rotational=[b]*2, inverse_inertia1=[[-2*b*d]]*2,
              rotor='linear', cubic_ijj=[[0.]])
    t = [0., 1.e-110, 1., 7., 80.]
    result = va.moments(ff, t, rotation='quantum', rotor_options=dict(spin=spec))
    r = result['rotor']
    # Direct centrifugal force of a rotor whose radius changes by d*r_e per q.
    np.testing.assert_allclose(result['mean'][:, 0], 2*d*r['energy']/w, rtol=1.e-13)
    if spec == O16:
        assert r['gradient'][0, 0] == pytest.approx(-4*b*d)
    estimates = []
    for h in (.002, .001):
        f = [vr.ensemble([b/(1+s*d*h)**2]*2, t, spin=spec,
                         rtol=1.e-13)['free_energy'] for s in [1., -1.]]
        estimates.append((f[0]-f[1])/(2*h))
    np.testing.assert_allclose((4*estimates[1]-estimates[0])/3, r['gradient'][:, 0],
                               rtol=1.e-9, atol=8.e-16)


@pytest.mark.parametrize('label,spin', [('1H', .5), ('2H', 1)])
def test_agrees_with_hydrogen_isotopes(label, spin):
    for x in (None, .27):
        s = vr.SpinStatistics(label, electronic_parity=1, vibrational_parity=1, ortho_fraction=x)
        spec = replace(N14, nuclear_spin=spin, symmetric_fraction=x)
        ref, new = [vr.ensemble([.00025]*2, [0., 40., 1800.], spin=a) for a in (s, spec)]
        for key in ('free_energy', 'partition', 'mean_j2', 'last_j'):
            np.testing.assert_array_equal(ref[key], new[key])
        for k, j in [('ortho', 'symmetric'), ('para', 'antisymmetric')]:
            for key in ref[k]:
                np.testing.assert_array_equal(ref[k][key], new[j][key])


def test_explicit_spin_and_molecule_checks():
    for value in (True, -1., .2, np.nan, np.inf, '1/2', 2**31):
        with pytest.raises(ValueError, match='nuclear_spin'):
            replace(N14, nuclear_spin=value)
    for kw in (dict(isotope='2H'), dict(ortho_fraction=.5), dict(symmetric_fraction=1.1),
               dict(symmetric_fraction=-.1), dict(symmetric_fraction=True),
               dict(symmetric_fraction=.1, nuclear_spin=0), dict(odd_mode=0),
               dict(nuclear_spin=None, symmetric_fraction=.3), dict(exchange_axis=0),
               dict(vibrational_parity=-1), dict(vibrational_parity='thermal')):
        with pytest.raises(ValueError):
            replace(N14, **kw)
    with pytest.raises(ValueError, match='diatomic'):
        vr.ensemble([.01]*3, spin=N14)
    mass = 14.00307400443
    d = 1/np.sqrt(2*.02*nist.AMU2AU*mass)
    ff = dict(omega=[.02], rotor='linear', coords=[[0., 0., -1.], [0., 0., 1.]],
              displacement=[[[0., 0., -d], [0., 0., d]]],
              mass=[mass]*2, atoms=[7, 7])
    result = vr.response(ff, 1., spin=N14)
    np.testing.assert_allclose(result['rotational'], 1/(4*nist.AMU2AU*mass), rtol=1.e-13)
    with pytest.raises(ValueError, match='nuclear_spin'):
        vr.response(ff, 1., spin=replace(N14, nuclear_spin=None))
    ff.update(rotational=result['rotational'], inverse_inertia1=result['inverse_inertia1'])
    for changes in (dict(atoms=[7, 8]), dict(atoms=[0, 0]), dict(atoms=[6.5]*2),
                    dict(mass=[mass, 15.00010889888]),
                    dict(rotational=[.001]*2, inverse_inertia1=[[.1]]*2)):
        with pytest.raises(ValueError):
            vr.response(dict(ff, **changes), spin=N14)
    with pytest.raises(ValueError, match='H/D mass'):
        vr.response(dict(ff, atoms=[1]*2, mass=[1.007825]*2), spin=N14)
    with pytest.raises(ValueError, match='one vibrational mode'):
        vr.response(dict(omega=[.02, .03], rotor='linear', rotational=[.001]*2,
                         inverse_inertia1=[[.1, .2]]*2), spin=N14)


def test_numpy_inputs_negative_combined_exchange():
    spin = vr.SpinStatistics(nuclear_spin=np.float64(1.5), electronic_parity=np.uint64(1),
                             vibrational_parity=np.uint64(1))
    r = vr.ensemble([.0001]*2, 73., spin=spin)
    assert r['symmetric']['rovibrational_parity'] == -1
    assert r['symmetric']['spin_weight'] == 10
    assert r['antisymmetric']['spin_weight'] == 6


@pytest.mark.parametrize('case,even,odd', [('n14', 6, 3), ('n15', 1, 3),
                                           ('o16', 0, 1), ('o17', 21, 15)])
def test_published_parity_weights(case, even, odd):
    # Bendtsen 1974 p. 141 and Albert et al. 2011 pp. 125-126.
    from benchmarks.rotor_pair import model

    r = vr.ensemble([1.e-5]*2, [0., 300.], spin=model(case)[1])
    weights = [0, 0]
    for species in (r['symmetric'], r['antisymmetric']):
        if species is not None:
            weights[int(species['odd_rotation_fraction'][0])] = species['spin_weight']
    assert weights == [even, odd]


@pytest.mark.parametrize('case', ['n14', 'n15', 'o16', 'o17'])
def test_diatomic_gpu_property_shift(case):
    from benchmarks.rotor_pair import calculate, compare, reference, to_device

    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    mf = reference(case)
    cpu = calculate(mf, case)
    device = calculate(to_device(mf), case)
    diff = compare(cpu, device)
    assert diff['frequency'] < .005
    assert diff['fraction'] < 1.e-12
    assert diff['angular'] < 1.e-11
    assert diff['bond_shift'] < 1.e-8
    assert diff['efg'] < 2.e-7
    if case == 'o16':
        assert cpu['bond_shift'][0] > 0.
        assert cpu['angular'][0].sum() == 2.
    else:
        assert cpu['bond_shift'][0] == 0.
        assert cpu['fraction'][0] == (0. if case == 'n15' else 1.)
