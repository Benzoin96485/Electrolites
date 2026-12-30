"""Nuclear-spin sector tests with unrestricted J matrices and exchange operators."""
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from pyscf import scf
from pyscf.data import nist
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_rotor as vr

KB = nist.BOLTZMANN/nist.HARTREE2J
H, D, MASS_O = 1.007825032, 2.014101778, 15.99491462
AUTO = vr.SpinStatistics(electronic_parity=1, vibrational_parity=1)
PROTON = replace(AUTO, isotope='1H')
DEUTERON = replace(AUTO, isotope='2H')


def _linear(b, temp, odd):
    j = np.arange(odd, 301, 2)
    e = b*j*(j+1)
    z = (2*j+1)*np.exp(-e/(KB*temp))
    return z.sum(), z @ (j*(j+1))/z.sum()


@pytest.mark.parametrize('spin,odd_ortho,go,gp', [(PROTON, 1, 3, 1), (DEUTERON, 0, 6, 3)])
def test_diatomic_parity_sums_and_fixed_mixture(spin, odd_ortho, go, gp):
    b = 60./an.CM
    for temp in (4., 40., 95., 250., 2500.):
        zo, mo = _linear(b, temp, odd_ortho)
        zp, mp = _linear(b, temp, 1-odd_ortho)
        zo *= go
        zp *= gp
        for x in (None, 0., 1., .127, .75):
            r = vr.ensemble([b, b], temp, spin=replace(spin, ortho_fraction=x))
            assert r['ortho']['spin_weight'] == go
            assert r['para']['spin_weight'] == gp
            np.testing.assert_allclose(r['ortho']['partition'], zo, rtol=1.e-10, atol=0.)
            np.testing.assert_allclose(r['para']['partition'], zp, rtol=1.e-10, atol=0.)
            p = zo/(zo+zp) if x is None else x
            q = zp/(zo+zp) if x is None else 1.-x
            expected = zo+zp if x is None else np.prod(
                [(z/y)**y for y, z in ((p, zo), (q, zp)) if y])
            assert r['ortho']['fraction'] == pytest.approx(p)
            np.testing.assert_allclose(r['partition'], expected, rtol=1.e-10, atol=0.)
            np.testing.assert_allclose(r['mean_j2'], .5*(p*mo+q*mp), rtol=1.e-10, atol=2.e-11)
            assert r['free_energy'] == pytest.approx(-KB*temp*np.log(expected), abs=1.e-14)
    hot = vr.ensemble([b, b], 2500., spin=spin)
    assert hot['ortho']['fraction'] == pytest.approx(go/(go+gp), abs=1.e-12)


@pytest.mark.parametrize('spin,fraction,odd', [
    (PROTON, .75, .75), (DEUTERON, 2/3, 1/3), (PROTON, 1., 1.), (DEUTERON, 0., 1.)])
def test_zero_temperature_odd_level_and_linear_response(spin, fraction, odd):
    b, w, d = .00017, .017, .04
    ff = dict(rotor='linear', omega=[w], rotational=[b]*2,
              inverse_inertia1=[[-2*b*d]]*2, cubic_ijj=[[.0008]])
    cold = [0., 1.e-100, 1.e-3]
    eq = vr.response(ff, cold, spin=spin)
    np.testing.assert_array_equal(eq['partition'], 1. if spin == PROTON else 6.)
    np.testing.assert_array_equal(eq['centrifugal'], 0.)
    mix = replace(spin, ortho_fraction=fraction)
    x = va.moments(ff, cold, rotation='quantum', rotor_options=dict(spin=mix))
    r = x['rotor']
    np.testing.assert_allclose(r['mean_j2'], odd)
    np.testing.assert_allclose(r['energy'], 2*b*odd)
    assert r['free_energy'][0] == pytest.approx(2*b*odd)
    np.testing.assert_array_equal(r['partition'], 0.)  # absolute excited-sector weight underflows
    np.testing.assert_array_equal(r['ortho' if spin == PROTON else 'para']['scaled_partition'], 9.)
    np.testing.assert_allclose(x['centrifugal'], 4*b*d*odd/w)
    # Derivative of a fixed-composition free energy, including the ground gap.
    for h in (.002, .001):
        plus, minus = (vr.ensemble([b/(1+s*d*h)**2]*2, cold, spin=mix) for s in (1., -1.))
        fd = (plus['free_energy']-minus['free_energy'])/(2*h)
        np.testing.assert_allclose(fd, r['gradient'][:, 0], rtol=2.e-8, atol=0.)


def test_low_temperature_relative_occupation_and_absolute_energy_zero():
    b = .0003
    temp = 2*b/(50*KB)
    result = vr.ensemble([b, b], temp, spin=PROTON)
    assert result['partition'] == 1.
    np.testing.assert_allclose(result['free_energy'], -KB*temp*9*np.exp(-50.), rtol=1.e-13, atol=0.)
    # Changing just the electronic parity interchanges the rotational labels.
    other = vr.ensemble([b, b], 0., spin=replace(PROTON, electronic_parity=-1))
    assert other['ortho']['fraction'] == 1. and other['partition'] == 3.
    assert other['para']['origin'] == 2*b


def _projected(b, t, axis, last=16):
    """Direct trace of (1 ± exp(-i*pi*J_axis))/2 in the complete complex basis."""
    q = np.zeros(2)
    second = np.zeros((2, 3))
    for j in range(last+1):
        m = np.arange(-j, j+1, dtype=float)
        ladder = np.diag(np.sqrt(j*(j+1)-m[:-1]*m[1:]), -1)
        xyz = np.array([(ladder+ladder.T)/2., (ladder-ladder.T)/(2j), np.diag(m)])
        square = xyz @ xyz
        thermal = (2*j+1)*expm(-np.einsum('i,ixy->xy', b, square)/(KB*t))
        exchange = expm(-1j*np.pi*xyz[axis])
        for p, sign in enumerate((1., -1.)):
            density = .5*(np.eye(2*j+1)+sign*exchange) @ thermal
            q[p] += np.trace(density).real
            second[p] += np.trace(density @ square, axis1=1, axis2=2).real
    return q, second/q[:, None]


@pytest.mark.parametrize('b,axis', [([31., 18., 11.], 1), ([12., 29., 17.], 0),
                                    ([21., 15., 15.], 2), ([18., 18., 18.], 0)])
def test_top_by_independent_rotation_in_full_basis(b, axis):
    b = np.array(b)/an.CM
    t = 61.
    q, mean = _projected(b, t, axis)
    for pair, weight, odd in ((PROTON, [1, 3], 1), (DEUTERON, [6, 3], 0)):
        for sign in (1, -1):
            spec = replace(pair, exchange_axis=axis, vibrational_parity=sign)
            g = weight if sign == 1 else weight[::-1]
            ortho = odd if sign == 1 else 1-odd
            for x in (None, .23, 1., 0.):
                result = vr.ensemble(b, t, spin=replace(spec, ortho_fraction=x), rtol=1.e-12)
                assert result['ortho']['rovibrational_parity'] == (-1)**odd
                assert result['ortho']['odd_rotation_fraction'] == ortho
                np.testing.assert_allclose(result['ortho']['mean_j2'], mean[ortho],
                                           atol=2.e-12, rtol=0.)
                np.testing.assert_allclose(result['para']['mean_j2'], mean[1-ortho],
                                           atol=2.e-12, rtol=0.)
                p = g*q/(g @ q) if x is None else np.where(np.arange(2) == ortho, x, 1.-x)
                np.testing.assert_allclose(result['mean_j2'], p @ mean, atol=2.e-12, rtol=0.)
                if x is None:
                    assert result['partition'] == pytest.approx(g @ q, rel=3.e-13)
                assert result['ortho']['fraction'] == pytest.approx(p[ortho], abs=1.e-12)


def test_asymmetric_ground_gap_gradient_axis_order_and_cusp():
    b = np.array([28., 14., 9.])/an.CM
    db = np.array([[1., 2.], [-1., 3.], [4., -2.]])*1.e-6
    ff = dict(omega=[.01, .02], rotor='nonlinear', rotational=b, inverse_inertia1=db)
    spin = replace(PROTON, exchange_axis=1)
    t = np.array([0., 1.e-80, 4., 300.])
    for fraction in (None, .84, 1., 0.):
        spec = replace(spin, ortho_fraction=fraction)
        r = vr.response(ff, t, spin=spec, rtol=1.e-13)
        np.testing.assert_allclose(r['mean_j2'][:2], np.array([[0., 1., 1.]]*2)*(fraction or 0.))
        assert r['ortho']['origin']*an.CM == pytest.approx(23.)
        for order in permutations(range(3)):
            idx = list(order)
            other = vr.response(dict(ff, rotational=b[idx], inverse_inertia1=db[idx]), t,
                                spin=replace(spec, exchange_axis=idx.index(1)), rtol=1.e-13)
            np.testing.assert_allclose(other['gradient'], r['gradient'], atol=1.e-17)
            np.testing.assert_allclose(other['mean_j2'], r['mean_j2'][:, idx], atol=1.e-12)
        estimates = []
        for h in (.002, .001):
            diff = []
            for x in db.T:
                values = [vr.ensemble(b+h*s*x, t, spin=spec, rtol=1.e-13)['free_energy']
                          for s in (1., -1.)]
                diff.append((values[0]-values[1])/(2*h))
            estimates.append(np.array(diff).T)
        errors = [abs(x-r['gradient']).max() for x in estimates]
        assert errors[0]/errors[1] == pytest.approx(4., abs=.12)
        richardson = (4*estimates[1]-estimates[0])/3
        np.testing.assert_allclose(r['gradient'], richardson, atol=8.e-15, rtol=0.)
    # A cusp for the odd-sector J=1 doublet is absent in equilibrium.
    tied = dict(ff, rotational=b[[2, 1, 2]])
    vr.response(tied, 0., spin=spin)
    vr.response(tied, 1., spin=replace(spin, ortho_fraction=.8))
    with pytest.raises(ValueError, match='no unique'):
        vr.response(tied, 0., spin=replace(spin, ortho_fraction=.8))


def test_odd_sector_shifted_tail_bounds_and_maximum_j():
    # The symmetry-axis constant is largest in the first top and smallest
    # in the second. In both cases the odd sector starts above the J=0 level.
    t = 87.
    for values in ([210., 14., 13.], [11., 129., 105.]):
        b = np.array(values)/an.CM
        for x in (None, 0., .001, 1.):
            s = replace(PROTON, exchange_axis=0, ortho_fraction=x)
            a = vr.ensemble(b, t, spin=s, rtol=.02)
            c = vr.ensemble(b, t, spin=s, rtol=1.e-13)
            for p, q in [(a, c), (a['ortho'], c['ortho']), (a['para'], c['para'])]:
                assert abs(p['partition']/q['partition']-1.) <= p['partition_tail']+1.e-14
                assert abs(p['mean_j2']-q['mean_j2']).max() <= p['j2_error']+1.e-13
            with pytest.raises(RuntimeError, match='increase max_j'):
                vr.ensemble(b, t, max_j=int(a['last_j'])-1, spin=s, rtol=.02)


def _model_top(w, b=None):
    b = np.array([28., 14., 9.])/an.CM if b is None else b
    return dict(rotor='nonlinear', omega=np.array([.012, w, .015]),
                rotational=b, inverse_inertia1=np.diag([1., 0., -1.])*1.e-6,
                cubic_ijj=np.array([[2., 8., 1.], [0., 0., 0.], [-3., 5., -4.]])*1.e-6)


@pytest.mark.parametrize('pair,g,ortho', [(PROTON, [1, 3], 1), (DEUTERON, [6, 3], 0)])
@pytest.mark.parametrize('wave', [11., 128.])
def test_explicit_joint_oscillator_rotor_trace(pair, g, ortho, wave):
    t, w = 73., wave/an.CM
    ff = _model_top(w)
    b = ff['rotational']
    q, m = _projected(b, t, 1, last=20)
    levels = np.arange(1200)
    pop = np.exp(-levels*w/(KB*t))
    parity = np.arange(2)[:, None] ^ (levels % 2)
    for vib in ('thermal', 1, -1):
        spec = replace(pair, exchange_axis=1, odd_mode=1, vibrational_parity=vib)
        mask = np.ones_like(levels) if vib == 'thermal' else (-1)**levels == vib
        # Direct sum over actual vibrational quanta and both exchange
        # projectors. Remove the uncoupled oscillator partition factor.
        weight = q[:, None]*pop*mask*np.array(g)[parity]
        species = np.array([weight*(parity == p) for p in (ortho, 1-ortho)])
        norms = species.sum(axis=(1, 2))
        for fixed in (None, .17, 0., 1.):
            spin = replace(spec, ortho_fraction=fixed)
            v = va.moments(ff, t, rotation='quantum', rotor_options=dict(spin=spin))
            r = v['rotor']
            fractions = norms/norms.sum() if fixed is None else np.array([fixed, 1.-fixed])
            joint = np.einsum('s,srn->rn', fractions/norms, species)
            np.testing.assert_allclose(joint.sum(axis=1) @ m, r['mean_j2'], atol=2.e-12, rtol=0.)
            np.testing.assert_allclose(joint[:, 1::2].sum(), r['odd_vibration_fraction'], atol=1.e-13)
            second = joint.sum(axis=0) @ (levels+.5)
            assert v['square'][1] == pytest.approx(second, abs=2.e-13)
            np.testing.assert_allclose(r['ortho']['partition'], norms[0]/(pop @ mask), rtol=2.e-12)
            np.testing.assert_allclose(r['para']['partition'], norms[1]/(pop @ mask), rtol=2.e-12)
            assert r['ortho']['fraction'] == pytest.approx(fractions[0], abs=2.e-13)
            energy = (m @ b)[:, None]+levels*w
            expected = (joint*energy).sum()-w*((pop*mask) @ levels)/(pop @ mask)
            assert r['partition_energy'] == pytest.approx(expected, abs=2.e-15)
            # Propagate the odd-mode population into both cubic and
            # quadratic-property terms with an explicit scalar observable.
            square = .5/np.tanh(ff['omega']/(2*KB*t))
            square[1] = second
            cubic = -.5*(ff['cubic_ijj'] @ square)/ff['omega']
            np.testing.assert_allclose(v['vibrational'], cubic, rtol=2.e-12)
            obs = va.average(ff, 0., np.zeros(3), [0., 2., 0.], t, rotation='quantum',
                             rotor_options=dict(spin=spin))
            assert obs['value'] == pytest.approx(second, abs=2.e-13)


def test_thermal_crossing_and_temperature_derivative():
    spin = replace(PROTON, exchange_axis=1, odd_mode=1, vibrational_parity='thermal',
                   ortho_fraction=.6)
    for wave in (19., 26.):
        w = wave/an.CM
        ff = _model_top(w)
        b = ff['rotational']
        result = vr.response(ff, [0., 1.e-12, 60.], spin=spin)
        assert result['ortho']['origin']*an.CM == pytest.approx(min(23., wave))
        np.testing.assert_allclose(result['odd_vibration_fraction'][:2], .6 if wave < 23. else 0.)
        np.testing.assert_allclose(result['free_energy'][:2]*an.CM, .6*min(23., wave))
        beta = 1./(KB*60.)
        for h in (1.e-4, 5.e-5):
            values = [vr.ensemble(b, 60./(1+s*h), spin=spin, odd_frequency=w)['partition']
                      for s in (1., -1.)]
            numeric = -np.diff(np.log(values[::-1]))[0]/(2*h*beta)
            assert numeric == pytest.approx(result['partition_energy'][-1], abs=2.e-12)
    # Equal odd-sector origins. The thermal limit contains both angular
    # multiplets and its directional derivative in b does not exist.
    b = _model_top(.01)['rotational']
    w = b[1]+b[2]
    tied = vr.ensemble(b, 0., spin=spin, odd_frequency=w)
    assert tied['ortho']['scaled_partition'] == pytest.approx(12.)
    assert tied['ortho']['odd_vibration_fraction'] == pytest.approx(.25)
    with pytest.raises(ValueError, match='no unique'):
        vr.response(_model_top(w), 0., spin=spin)


def _water(mass=H, y=1.5, z=1.1):
    from electrolites._harmonic_modes import _internal

    x = np.array([[0., 0., 0.], [0., y, z], [0., -y, z]])
    masses = np.array([MASS_O, mass, mass])
    v = _internal(x, masses)
    op = (v.reshape(3, 3, 3)[:, [0, 2, 1]]*[-1., -1., 1.]).reshape(3, 9)
    signs, axes = np.linalg.eigh(op @ v.T)
    np.testing.assert_allclose(signs, [-1, 1, 1])
    modes = (axes.T @ v).reshape(3, 3, 3)
    omega = np.array([.015, .01, .014])
    displacement = modes/np.sqrt(nist.AMU2AU*masses[:, None]*omega[:, None, None])
    return dict(omega=omega, coords=x, mass=masses, atoms=np.array([8, 1, 1]),
                rotor='nonlinear', displacement=displacement)


@pytest.mark.parametrize('mass, label', [(H, '1H'), (D, '2H')])
def test_geometry_axis_modes_isotope_permutation_and_rotation(mass, label):
    ff = _water(mass)
    t = [0., 7., 87., 1500.]
    spin = replace(AUTO, vibrational_parity='thermal', ortho_fraction=.75)
    r = vr.response(ff, t, spin=spin)
    assert r['spin'] == replace(spin, isotope=label, exchange_axis=1, odd_mode=0)
    # Reorder both nuclei and the vibrational basis, reverse one mode,
    # rotate the body frame and translate the centre.
    ro = Rotation.from_rotvec([.4, -.9, 1.2]).as_matrix()
    atoms = [2, 0, 1]
    modes, sign = [1, 0, 2], np.array([1., 1., -1.])
    other = dict(ff, mass=ff['mass'][atoms], atoms=ff['atoms'][atoms],
                 coords=ff['coords'][atoms] @ ro+[1., 5., -3.],
                 displacement=(ff['displacement'][modes][:, atoms] @ ro)*sign[:, None, None],
                 omega=ff['omega'][modes])
    a = vr.response(other, t, spin=spin)
    assert a['spin'].odd_mode == 1
    np.testing.assert_allclose(a['mean_j2'], r['mean_j2'], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(a['gradient'], r['gradient'][:, modes]*sign, atol=1.e-15, rtol=0.)
    assert abs(a['gradient'][:, 1]).max() < 1.e-15
    # The C2 axis can correspond to the largest rotational constant.
    narrow = _water(mass, y=.8, z=1.5)
    assert vr.response(narrow, 30., spin=spin)['spin'].exchange_axis == 0


def test_reject_ambiguous_or_inconsistent_assignments():
    b = np.array([.0002, .0001, .00008])
    with pytest.raises(TypeError):
        vr.SpinStatistics('1H')
    for kw in (dict(electronic_parity=0), dict(vibrational_parity=True),
               dict(electronic_parity='thermal'), dict(isotope='H'), dict(exchange_axis=True),
               dict(ortho_fraction=-.1), dict(ortho_fraction=1.2), dict(odd_mode=.2)):
        with pytest.raises(ValueError):
            replace(PROTON, **kw)
    for constants, spec in ((b, PROTON), (b[:1].repeat(2), replace(PROTON, exchange_axis=0)),
                            (b, AUTO), (b, True),
                            (b[:1].repeat(2), replace(PROTON, vibrational_parity=-1))):
        with pytest.raises(ValueError):
            vr.ensemble(constants, spin=spec)
    with pytest.raises(ValueError, match='odd_frequency'):
        vr.ensemble(b, odd_frequency=.01)
    with pytest.raises(ValueError, match='odd_frequency'):
        vr.ensemble(b, spin=replace(PROTON, exchange_axis=1, vibrational_parity='thermal'))
    with pytest.raises(RuntimeError, match='increase max_j'):
        vr.ensemble(b[:1].repeat(2), spin=PROTON, max_j=0)
    ff = _water()
    for spec in (DEUTERON, replace(PROTON, exchange_axis=0), replace(PROTON, odd_mode=1)):
        with pytest.raises(ValueError):
            vr.response(ff, 300., spin=spec)
    for changes in (dict(atoms=[8, 1, 9]), dict(mass=[MASS_O, H, D]),
                    dict(coords=ff['coords']+np.eye(3)*.01)):
        with pytest.raises(ValueError):
            vr.response(dict(ff, **changes), spin=AUTO)
    manual = _model_top(.005)
    with pytest.raises(ValueError, match='odd_mode'):
        va.moments(manual, 0., rotation='quantum',
                   rotor_options=dict(spin=replace(PROTON, exchange_axis=1)))
    with pytest.raises(ValueError, match='odd_mode'):
        vr.response(manual, spin=replace(PROTON, exchange_axis=1, vibrational_parity='thermal'))
    # Same physical coordinate subspace, but a pair of degenerate modes
    # rotated across exchange symmetries cannot be assigned automatically.
    ff['omega'][:2] = .015
    d = ff['displacement']
    d[1] *= np.sqrt(.01/.015)
    d[:2] = (d[0]+d[1], d[0]-d[1])
    d[:2] /= np.sqrt(2.)
    with pytest.raises(ValueError, match='well-defined odd'):
        vr.response(ff, spin=AUTO)


@pytest.mark.parametrize('linear', [True, False])
def test_real_full_and_compact_force_fields(linear):
    from benchmarks.rotor_spin import MASSES, reference

    name = 'h2' if linear else 'h2o'
    mf = reference(name, 'sto-3g')
    spin = AUTO if linear else replace(AUTO, vibrational_parity='thermal')
    for model in (('h2', 'd2') if linear else ('h2o', 'd2o')):
        mass = MASSES[model]
        ff = an.force_field(mf, mass=mass)
        compact, _ = va.scf_surfaces(mf, 'dipole', mass=mass)
        t = [0., 10., 300.]
        full = vr.response(ff, t, spin=spin)
        other = vr.response(compact, t, spin=spin)
        np.testing.assert_allclose(full['mean_j2'], other['mean_j2'], atol=1.e-11)
        assert full['spin'] == other['spin']
        d = np.sign(np.einsum('ijk,ijk->i', ff['displacement'], compact['displacement']))
        np.testing.assert_allclose(full['centrifugal'], d*other['centrifugal'], atol=1.e-8)
        assert full['ortho']['fraction'][0] == (0. if mass[-1] == H else 1.)
    if not linear:
        field, props = va.scf_surfaces(mf, 'dipole', mass=MASSES['hdo'])
        base = va.average_surfaces(field, props, t, rotation='quantum')
        assert 'spin' not in base['dipole']['rotor']
        assert base['dipole']['centrifugal'][0, 2] == 0.
        for spec in (spin, replace(spin, isotope='1H'), replace(spin, isotope='2H')):
            with pytest.raises(ValueError, match='equivalent pair'):
                vr.response(field, t, spin=spec)


@pytest.mark.parametrize('name', ['h2', 'd2o'])
def test_gpu_spin_conditioned_electronic_properties(name):
    from benchmarks.rotor_spin import MASSES, calculate, compare, reference

    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    mf = reference(name)
    gpu = scf.RHF(mf.mol).to_gpu().run(conv_tol=1.e-12, direct_scf_tol=1.e-15)
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    results = (calculate(obj, MASSES[name], checks=False) for obj in (mf, gpu))
    diff = compare(*results)
    assert diff['frequency'] < .005
    assert diff['fractions'] < 2.e-7
    assert diff['angular'] < 2.e-8
    assert diff['gradient'] < 5.e-9
    assert diff['dipole'] < 1.e-7
    assert diff['efg'] < 2.e-7


@pytest.mark.parametrize('vibration', [1, -1, 'thermal'])
def test_joint_free_energy_gradient_and_tensor_cutoff(vibration):
    ff = _model_top(63./an.CM)
    w, b = ff['omega'], ff['rotational']
    t, kt = 129., KB*129.
    spin = replace(PROTON, exchange_axis=1, odd_mode=1, vibrational_parity=vibration)
    for x in (None, .1):
        spec = replace(spin, ortho_fraction=x)
        kw = dict(temperature=t, rotation='quantum')
        q = va.moments(ff, **kw, rotor_options=dict(spin=spec, rtol=1.e-13))

        def free(i, delta):
            # A small translation of the origin q_i changes a harmonic
            # energy by phi_ijj*dq_i/2 to first order. Include the full
            # oscillator partition and any fixed odd-ladder restriction.
            freq = w+.5*delta*ff['cubic_ijj'][i]
            rot = b+delta*ff['inverse_inertia1'][:, i]
            spacing = freq.copy()
            if vibration != 'thermal':
                spacing[1] *= 2
            vib = .5*freq.sum()+kt*np.log1p(-np.exp(-spacing/kt)).sum()
            if vibration == -1:
                vib += freq[1]
            odd = freq[1] if vibration == 'thermal' else None
            return vib+vr.ensemble(rot, t, spin=spec, odd_frequency=odd,
                                   rtol=1.e-13)['free_energy']

        for h in (.002, .001):
            numeric = [(free(i, h)-free(i, -h))/(2*h) for i in range(3)]
            np.testing.assert_allclose(numeric, -q['mean']*w, atol=8.e-14, rtol=0.)
        props = [ff, np.eye(3), np.arange(27).reshape(3, 3, 3), np.full((3, 3, 3), 4.)]
        loose, ref = (va.average(*props, **kw, rotor_options=dict(spin=spec, rtol=r))
                      for r in (.08, 1.e-13))
        assert np.all(abs(loose['value']-ref['value']) <= loose['rotor_error']+2.e-13)
        if vibration == 'thermal':
            assert np.all(loose['rotor_error'] > loose['centrifugal_error'])
        else:
            np.testing.assert_array_equal(loose['rotor_error'], loose['centrifugal_error'])


def test_odd_coordinate_selection_rules():
    ff = _model_top(.004)
    spec = replace(PROTON, exchange_axis=1, odd_mode=1)
    with pytest.raises(ValueError, match='inertia derivative'):
        vr.response(dict(ff, inverse_inertia1=np.eye(3)), spin=spec)
    with pytest.raises(ValueError, match='cubic'):
        va.moments(dict(ff, cubic_ijj=np.eye(3)), rotation='quantum', rotor_options=dict(spin=spec))
