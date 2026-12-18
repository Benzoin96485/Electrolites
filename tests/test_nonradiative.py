"""Check golden-rule rates independently of the electronic and ESD implementations."""
import json
from math import factorial

import numpy as np
import pytest
from pyscf import gto
from pyscf.data import nist
from scipy.special import eval_hermite, voigt_profile
from scipy.stats import skellam

from benchmarks.nonradiative import DATA, compare, inputs, replay, run, scf_driver
from electrolites import nonradiative as nr, soc_td

WN = nist.HARTREE2WAVENUMBER
FACTOR = 4*np.pi**2*nist.LIGHT_SPEED_SI*100
KT = nist.BOLTZMANN*WN/nist.HARTREE2J
CASES = json.loads(DATA.read_text())['cases']
SOC = np.array([2j, 3., -2j])


@pytest.mark.parametrize('gamma,sigma', [(40., 0.), (0., 100.), (25., 40.)])
def test_zero_displacement_and_spin_direction(gamma, sigma):
    args = dict(frequency=[613., 920.], displacement=[0., 0.], e00=-65., soc=SOC,
                gamma=gamma, sigma=sigma, temperature=800.)
    a = nr.isc(**args, initial='singlet')
    b = nr.isc(**args, initial='triplet')
    p = np.array([4., 1., 2.])
    c = nr.isc(**args, initial='triplet', populations=p)
    expected = FACTOR*voigt_profile(65., sigma, gamma)*abs(SOC)**2
    np.testing.assert_allclose(a['sublevel_rates'], expected, rtol=1e-10)
    np.testing.assert_allclose([a['rate'], b['rate'], c['rate']],
                               [expected.sum(), expected.mean(), p @ expected/p.sum()], rtol=1e-10)
    np.testing.assert_array_equal(p, [4., 1., 2.])


@pytest.mark.parametrize('gap', [820., -820., 15000.])
def test_signed_thermal_gaussian_tail(gap):
    f, k, temp = 820., .88, 440.
    q = np.exp(-f/(temp*KT))
    n = np.arange(-50, 51)
    s = .5*k*k/(1-q)
    phi = skellam.pmf(n, s, s*q) @ voigt_profile(gap-n*f, 160., 0.)
    r = nr.isc([f], [k], gap, SOC, initial='singlet', temperature=temp, gamma=0., sigma=160.)
    np.testing.assert_allclose(r['fcwd'], phi, rtol=1e-9, atol=0.)


@pytest.mark.parametrize('gap', [910., -910., 0.])
def test_momentum_ladder_including_hot_bands(gap):
    f, d, temp = 910., .003, 610.
    q = np.exp(-f/(temp*KT))
    expected = FACTOR*d**2*f*WN*(voigt_profile(gap-f, 100., 25.) +
                                  q*voigt_profile(gap+f, 100., 25.))/(2*(1-q))
    for extra in ({}, {'initial_frequency': [f], 'duschinsky': [[1.]]}):
        r = nr.ic([f], [0.], gap, [d], temperature=temp, gamma=25., sigma=100., **extra)
        np.testing.assert_allclose(r['rate'], expected, rtol=1e-10)


def _wave(n, x):
    return eval_hermite(n, x)/np.sqrt(2.**n*factorial(n))


@pytest.mark.parametrize('parallel', [True, False])
def test_direct_two_mode_wavefunctions(parallel):
    # Integrate overlaps, coordinate insertions and derivatives directly
    # on a Cartesian-product Gauss-Hermite grid, then sum final states.
    f = np.array([815., 1330.])
    fi = f if parallel else np.array([1030., 1280.])
    j = np.eye(2) if parallel else np.array([[.84, .46], [-.52, .91]])
    k = np.array([.63, -.41])
    x = j*np.sqrt(f[:, None]/fi)
    a, w = np.polynomial.hermite.hermgauss(34)
    y = np.stack(np.meshgrid(a, a), axis=-1)
    z = (y-k) @ np.linalg.inv(x).T
    weight = np.outer(w, w)*np.exp(.5*np.sum(y*y-z*z, axis=2))/np.sqrt(abs(np.linalg.det(x)))/np.pi
    d = np.array([.003, -.0018])
    slopes = np.array([[.41j, -.5j], [1., .3], [.4, .9j]])
    gap = 2400.
    ic, isc = 0., np.zeros(3)
    for i in range(8):
        for j2 in range(7):
            line = FACTOR*voigt_profile(gap-i*f[0]-j2*f[1], 160., 0.)
            h = [_wave(n, r) for n, r in zip((i, j2), y.transpose(2, 0, 1))]
            dh = [np.sqrt(2*n)*_wave(n-1, r)-r*m if n else -r
                  for n, m, r in zip((i, j2), h, y.transpose(2, 0, 1))]
            amp = np.array([(weight*dh[t]*h[1-t]).sum() for t in (0, 1)])
            ic += line*(amp @ (d*np.sqrt(f*WN)))**2
            osc = weight*h[0]*h[1]
            moment = SOC*osc.sum()+slopes @ np.einsum('ij,ijk->k', osc, y)
            isc += line*abs(moment)**2
    options = dict(frequency=f, displacement=k, e00=gap, gamma=0., sigma=160., temperature=0.)
    if not parallel:
        options.update(initial_frequency=fi, duschinsky=j)
    a = nr.ic(**options, nac=d)
    b = nr.isc(**options, initial='singlet', soc=SOC, soc_derivative=slopes)
    np.testing.assert_allclose(a['rate'], ic, rtol=1e-10)
    np.testing.assert_allclose(b['sublevel_rates'], isc, rtol=1e-10)
    phase = np.exp(1j*np.array([.3, 1.2, -.56]))
    c = nr.isc(**options, initial='singlet', soc=phase*SOC, soc_derivative=phase[:, None]*slopes)
    np.testing.assert_allclose(c['sublevel_rates'], isc, rtol=1e-10)
    np.testing.assert_allclose(b['rate'], b['rate_fc']+b['rate_ht'])
    other = nr.ic(**options, nac=d, measure='ground')
    np.testing.assert_allclose(other['rate'], ic*abs(np.linalg.det(j)), rtol=1e-10)


@pytest.mark.parametrize('name', [k for k, row in CASES.items() if not row.get('ht_step')])
def test_thermal_replay(name):
    row = CASES[name]
    result = replay(row)
    metrics = compare(row, result)
    if name in ('ic-dark', 'isc-t2'):
        assert max(metrics['reference'], result['rate']) < 1e-12
    elif name == 'isc-tail':
        # Independent sum, since the ORCA value fluctuates near zero.
        f, k = result['frequency'], result['displacement']
        q = np.exp(-f/(KT*row['temperature']))
        s = .5*k**2/(1-q)
        n = np.arange(-6, 75)
        # A mode with no displacement has a point mass at zero. SciPy
        # requires strictly positive Poisson means for its Skellam law.
        p = np.column_stack([skellam.pmf(n, a, a*b) if a else n == 0 for a, b in zip(s, q)])
        prob = np.einsum('i,j,k->ijk', *p.T)
        assert abs(prob.sum()-1) < 1e-13
        levels = n[:, None, None]*f[0]+n[None, :, None]*f[1]+n*f[2]
        exact = (prob*voigt_profile(result['e00']-levels, row['sigma'], 0.)).sum()
        np.testing.assert_allclose(result['fcwd'], exact, atol=0., rtol=1e-8)
    else:
        assert metrics['relative'] < 1e-5


def _channels(name='ic-h2o'):
    row = CASES[name]
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol)
    channels, _ = soc_td._solve_channels(mf, row['nroots'], row['tda'], 'auto', 1e-10, 200, None)
    return mf, channels, h, mass


def test_nac_vs_determinant_derivative():
    mf, (td, triplets), _, _ = _channels()
    x, _ = td.xy[2]
    c = mf.mo_coeff
    o = c[:, mf.mo_occ > 0]
    v = c[:, mf.mo_occ == 0]
    atom = 1
    direction = np.array([0., -.6, .8])
    step = 2e-4
    values = []
    mol = mf.mol
    for sign in (-1, 1):
        xyz = mol.atom_coords()
        xyz[atom] += sign*step*direction
        moved = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        other = scf_driver(CASES['ic-h2o'], moved)
        ov = gto.intor_cross('int1e_ovlp', mol, moved) @ other.mo_coeff[:, other.mo_occ > 0]
        # Align the occupied spaces and project the derivative onto singles.
        values.append(-2*np.sum(x.T*((v.T @ ov) @ np.linalg.inv(o.T @ ov))))
    raw = nr.nacme(td, 3, etf=False)
    np.testing.assert_allclose(raw[atom] @ direction, (values[1]-values[0])/(2*step), atol=2e-7)
    assert np.linalg.norm(raw.sum(axis=0)) > .1
    np.testing.assert_allclose(nr.nacme(td, 3).sum(axis=0), 0., atol=1e-9)
    with pytest.raises(NotImplementedError, match='singlet'):
        nr.nacme(triplets)


@pytest.mark.parametrize('name', ['ic-h2o', 'ic-tdhf'])
def test_shared_hessian_response(name):
    mf, (td, _), _, mass = _channels(name)
    a = nr.ic_from_td(td, 3, mass=mass, gamma=150.)
    b = nr.ic_from_td(td, 3, mass=mass, hessian=mf.Hessian().kernel(), gamma=150.)
    np.testing.assert_allclose(a['cartesian_nac'], b['cartesian_nac'], atol=1e-9)
    np.testing.assert_allclose(a['rate'], b['rate'], rtol=1e-7)
    assert max(a['response_residual'], b['response_residual']) < 1e-8


@pytest.mark.parametrize('name', [
    'ic-lih-ah', 'ic-h2-ah', 'ic-window-h2o-parallel', 'ic-bare-tdhf-parallel',
    'ic-nh3-mixed', 'ic-window-h2o-mixed',
    'isc-cf2', 'isc-sih2', 'ht-h2o', 'isc-s1', 'isc-s2', 'risc-s2', 'isc-tdhf',
])
def test_electronic_rates(name):
    row = CASES[name]
    result = run(row)
    err = compare(row, result)
    assert err['relative'] < .0002
    if row['process'] == 'ic':
        assert err['nac'] < 1e-6
    else:
        assert err['soc'] < .0005
        assert err['components'] < .0002*max(row['rates'])
    if row.get('ht_step'):
        assert abs(result['ht_overlaps']).min() > .98
        assert result['rate_ht'] > 0.
    if name == 'risc-s2':
        assert result['e00'] < 0
    if row['surface'] == 'shift':
        assert result['predicted_e00'] != result['e00']


def test_soc_derivative_phase_and_step(monkeypatch):
    from electrolites import _soc_dipole

    mf, channels, h, mass = _channels()
    # Displaced SCF gradients have to resolve differences between steps.
    mf.conv_tol_grad = 1e-9
    opts = dict(hessian=h, mass=mass, e00=3200., gamma=0., sigma=250.)
    # Hold displaced wavefunctions fixed for the sign test. Re-solving
    # them would fold SCF noise into the check on symmetry-zero components.
    solve = _soc_dipole.displaced_pairs
    pairs = []

    def reuse(*args):
        if not pairs:
            pairs.extend(solve(*args))
        return iter(pairs)

    with monkeypatch.context() as patch:
        patch.setattr(_soc_dipole, 'displaced_pairs', reuse)
        a = nr.isc_from_td(*channels, ht_step=.02, **opts)
        triplets = channels[1]
        x, y = triplets.xy[0]
        triplets.xy[0] = -x, y
        b = nr.isc_from_td(*channels, ht_step=.02, **opts)
    np.testing.assert_allclose(a['soc'], -b['soc'], atol=1e-10)
    np.testing.assert_allclose(a['soc_derivative'], -b['soc_derivative'], atol=1e-10)
    np.testing.assert_allclose(a['rate'], b['rate'], rtol=1e-11)
    c = nr.isc_from_td(*channels, ht_step=.01, **opts)
    d = nr.isc_from_td(*channels, ht_step=.005, **opts)
    # The leading central difference error should fall quadratically.
    large = np.linalg.norm(b['soc_derivative']-c['soc_derivative'])
    small = np.linalg.norm(c['soc_derivative']-d['soc_derivative'])
    assert 3.5 < large/small < 4.5
    np.testing.assert_allclose(c['rate'], d['rate'], rtol=1e-5)
    assert mf.converged


@pytest.mark.parametrize('kwargs', [
    {'soc': [1.]}, {'soc': [1., 0., np.nan]}, {'temperature': -1.}, {'soc_derivative': [[.4]]},
    {'gamma': 0., 'sigma': 0.}, {'initial': 'doublet'}, {'populations': [-1., 1., 0.]},
    {'populations': [0., 0., 0.]}, {'populations': [1., 2., 3.], 'initial': 'singlet'},
    {'measure': 'custom'}, {'initial_frequency': [100., 200.]}, {'e00': [10.]},
])
def test_invalid_inputs(kwargs):
    options = dict(frequency=[100.], displacement=[0.], soc=SOC, e00=900., initial='triplet')
    with pytest.raises(ValueError):
        nr.isc(**dict(options, **kwargs))


def test_invalid_transition_and_surface():
    with pytest.raises(ValueError, match='coupling'):
        nr.ic([1000.], [.3], 5000., [1., 2.])
    with pytest.raises(ValueError, match='both minima'):
        nr.isc_from_td(None, None, singlet=1)
    with pytest.raises(ValueError, match='choose either'):
        nr.isc_from_td(None, None, ht_step=.01, soc_derivative=[[1.]])
    with pytest.raises(ValueError, match='process'):
        nr.run(None, 'decay')
