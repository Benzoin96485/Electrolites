"""Low-J dipole lines against SO(3) integration and Hönl–London limits."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from electrolites import rotor_distortion as rd
from electrolites import rotor_lines as rl


def _general(seed=19):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(5, 3, 3))
    g += g.transpose(0, 2, 1)
    return dict(rotational=np.array([.98, .59, .22]),
                tau=-2.e-5*np.einsum('iab,icd->abcd', g, g))


def _euler(terms, mu, jmax, upper=None):
    """Direct Haar integral of the space-fixed vector over all three angles."""
    z, w = np.polynomial.legendre.leggauss(jmax+3)
    n = 2*jmax+3
    phase = np.arange(n)*(2*np.pi/n)
    a, b, c = np.meshgrid(phase, np.arccos(z), phase, indexing='ij')
    rotation = Rotation.from_euler('ZYZ', np.array([a, b, c]).reshape(3, -1).T)
    lab = rotation.apply(mu[[1, 2, 0]]).reshape(*a.shape, 3)
    lab *= w[None, :, None, None]/(2*n*n)
    functions, energies, final, excited = [], [], [], []
    for j in range(jmax+1):
        k = np.arange(-j, j+1)
        # Space angular momentum matrices for the middle Euler angle.
        raising = np.diag(np.sqrt((j-k[:-1])*(j+k[:-1]+1)), -1)
        y = (raising-raising.T)/(2j)
        d = np.stack([expm(-1j*beta*y) for beta in np.arccos(z)])
        phase_j = np.exp(1j*phase[:, None]*k[None, :])
        wf = np.einsum('am,bmk,ck->abcmk', phase_j, d, phase_j)*np.sqrt(2*j+1)
        h, v = rd.block(terms, j)
        e, u = np.linalg.eigh(h+v)
        energies.extend(e)
        functions.append((wf @ u).reshape(a.size, -1))
        if upper is not None:
            h2, v2 = rd.block(upper, j)
            e2, u2 = np.linalg.eigh(h2+v2)
            excited.extend(e2)
            final.append((wf @ u2).reshape(a.size, -1))
    if upper is not None:
        functions = functions[:-1]
        energies = energies[:jmax**2]
    else:
        final = functions
    strength = np.zeros((len(energies), (jmax+1)**2))
    for i, left in enumerate(functions):
        for j, right in enumerate(final):
            shape = (2*i+1, 2*i+1, 2*j+1, 2*j+1)
            for axis in lab.reshape(-1, 3).T:
                matrix = left.conj().T @ (axis[:, None]*right)
                strength[i*i:(i+1)**2, j*j:(j+1)**2] += (
                    abs(matrix.reshape(shape))**2).sum(axis=(0, 2))
    return np.array(energies), np.array(excited), strength


def test_cartesian_dipole_euler_integral():
    terms = _general()
    mu = np.array([.92, -.45, .27])
    exact_e, _, exact_s = _euler(terms, mu, 3)
    s = rl.spectrum(terms, mu, 3)
    # General mixed-axis H04 probes relative phases of all three
    # dipole components. Intensities use full sums over M, M' and x,y,z.
    np.testing.assert_allclose(s['levels']['energy'], exact_e, atol=1.e-13)
    matrix = np.zeros_like(exact_s)
    matrix[s['upper'], s['lower']] = s['strength']
    np.testing.assert_allclose(matrix+matrix.T, exact_s, rtol=1.e-10, atol=2.e-13)
    assert set(s['delta_j']) == {-1, 0, 1}
    np.testing.assert_allclose(s['energy'], exact_e[s['upper']]-exact_e[s['lower']])
    # Through J=2 the sum over final states includes every allowed J'.
    np.testing.assert_allclose(exact_s[:9].sum(axis=1),
                               s['levels']['degeneracy'][:9]*(mu @ mu), atol=1.e-13)


@pytest.mark.parametrize('axis', [0, 2])
def test_symmetric_top_parallel(axis):
    # H = B J^2 + (A-B) K^2 - D_J J^4 - D_JK K^2 J^2 - D_K K^4.
    # Select an axial dipole and sum both signs of K>0 for each line.
    p = np.eye(3)
    a = p[axis]
    aa = np.outer(a, a)
    b = np.ones(3)
    b[axis] = 1.8 if axis == 0 else .67
    dj, djk, dk = 2.e-4, -1.e-4, 3.e-4
    tau = -4*(dj*np.einsum('ij,kl->ijkl', p, p)+dk*np.einsum('ij,kl->ijkl', aa, aa)
              +djk/2*(np.einsum('ij,kl->ijkl', aa, p)+np.einsum('ij,kl->ijkl', p, aa)))
    s = rl.spectrum(dict(rotational=b, tau=tau), .71*a, 5)
    # For fixed K, D_K cancels from the spacing.
    expected = [(2*j-4*dj*j**3-2*djk*j*k*k,
                 (.71**2)*(1 if k == 0 else 2)*(j*j-k*k)/j)
                for j in range(1, 6) for k in range(j)]
    np.testing.assert_allclose(np.array([s['energy'], s['strength']]).T,
                               sorted(expected), atol=2.e-13)
    np.testing.assert_equal(s['delta_j'], 1)


def test_linear_spacing_and_honl_london():
    axis = np.diag([1., 1., 1.])[:, 1:]
    b, d, mu = .45, 4.e-6, -.34
    terms = dict(rotational=[b]*2, tau=-4*d*np.einsum('ab,cd->abcd', np.eye(2), np.eye(2)),
                 axes=axis)
    p = np.arange(1, 9)
    s = rl.spectrum(terms, mu, 8)
    np.testing.assert_allclose(s['energy'], 2*b*p-4*d*p**3)
    np.testing.assert_allclose(s['strength'], p*mu**2)
    np.testing.assert_allclose(s['quartic_fraction'][1:], d*p*(p+1)/b)
    t = rl.spectrum(terms, [mu, 0., 0.], 8, frame='cartesian', rotational=[.4]*2)
    np.testing.assert_allclose(t['energy'], .8*p-4*d*p**3)
    np.testing.assert_equal(s['strength'], t['strength'])
    with pytest.raises(ValueError, match='axial'):
        rl.spectrum(terms, [mu, 1.e-5, 0.], 1, frame='cartesian')
    with pytest.raises(ValueError, match='quartic fraction'):
        rl.spectrum(terms, mu, 8, max_fraction=5.e-4)
    # Even a permissive fraction cannot assign a line beyond the turnover.
    high = dict(terms, tau=terms['tau']*(.15*b/d))
    with pytest.raises(ValueError, match='turnover'):
        rl.spectrum(high, mu, 2, max_fraction=.99)


def test_cartesian_rotation_and_axis_changes():
    terms = _general()
    mu = np.array([.82, .35, -.47])
    t = rl.spectrum(terms, mu, 3)
    u = Rotation.from_rotvec([.45, .23, -.81]).as_matrix()
    signs = np.array([-1., 1., -1.])
    phase = np.einsum('i,j,k,l->ijkl', signs, signs, signs, signs)
    q = rl.spectrum(dict(terms, axes=u*signs, tau=terms['tau']*phase), u @ mu, 3,
                    frame='cartesian')
    for key in ('energy', 'strength', 'delta_j'):
        np.testing.assert_allclose(t[key], q[key], atol=1.e-12)


def test_degenerate_and_empty_lines():
    mu = [.84, -.2, .1]
    s = rl.spectrum(dict(rotational=[.8]*3), mu, 4, distortion=False)
    j = np.arange(1, 5)
    np.testing.assert_equal(s['levels']['degeneracy'], (2*np.arange(5)+1)**2)
    np.testing.assert_allclose(s['energy'], 1.6*j)
    np.testing.assert_allclose(s['strength'], (4*j*j-1)*np.dot(mu, mu)/3)
    # Perturb the moments less than the declared energy resolution.
    t = rl.spectrum(dict(rotational=[.8, .8, .8-1.e-9]), mu, 4, distortion=False,
                    energy_tol=1.e-7)
    np.testing.assert_allclose(t['strength'], s['strength'], atol=1.e-12)
    assert 0. < t['levels']['width'].max() < 1.e-7
    for result in (rl.spectrum(_general(), mu, 0), rl.spectrum(_general(), np.zeros(3), 3)):
        assert result['energy'].size == result['strength'].size == 0
        assert result['lower'].dtype.kind == 'i'


def test_errors_and_inputs():
    t = _general()
    mu = np.array([.5, .3, 0.])
    with pytest.raises(ValueError, match='unreduced'):
        rl.spectrum(rd.watson(t), mu, 1)
    for value in (-1, 1.1, False):
        with pytest.raises(ValueError, match='max_j'):
            rl.spectrum(t, mu, value)
    for option in (dict(frame='space'), dict(rotational=[1., 1.]), dict(energy_tol=-1.),
                   dict(max_fraction=1.), dict(distortion=0), dict(strength_tol=np.nan)):
        with pytest.raises(ValueError):
            rl.spectrum(t, mu, 2, **option)
    with pytest.raises(ValueError, match='right-handed'):
        rl.spectrum(dict(t, axes=-np.eye(3)), mu, 1, frame='cartesian')


def test_ocs_constants_and_microwave_measurements():
    from benchmarks.rotor_lines import ocs

    d = ocs()
    j = d['j']
    np.testing.assert_allclose(d['strength'], j*.71519**2)
    np.testing.assert_allclose(d['quartic'], 2*j*6081.492439-.005207156*j**3)
    assert np.all(abs(d['quartic']-d['observed']) < d['uncertainty'])
    assert np.all(abs(d['quartic']-d['observed']) < abs(d['rigid']-d['observed']))


@pytest.mark.parametrize('name', ['h2o', 'hdo', 'hcn'])
@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_molecular_rotors(name, backend):
    from benchmarks.rotor_lines import setup

    if backend == 'gpu':
        cp = pytest.importorskip('cupy')
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip('GPU required')
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip('GPU required')
    mf, kw = setup(name, gpu=backend == 'gpu')
    if backend == 'gpu':
        assert isinstance(mf.mo_coeff, cp.ndarray)
    s = rl.from_scf(mf, 2, strength_tol=1.e-10, **kw)
    assert s['quartic_fraction'].max() > 0
    # The three neutral molecules have origin-independent dipoles.
    # The complete J=1 sum from J=0 is the permanent moment squared.
    permanent = np.asarray(mf.mol.atom_charges() @ mf.mol.atom_coords())
    dm = mf.make_rdm1()
    if backend == 'gpu':
        dm = cp.asnumpy(dm)
    permanent -= np.einsum('pij,ji->p', mf.mol.intor('int1e_r', comp=3), dm)
    lines = s['lower'] == 0
    assert np.count_nonzero(lines) == (2 if name == 'hdo' else 1)
    assert s['strength'][lines].sum() == pytest.approx(permanent @ permanent, rel=2.e-10)
    if name == 'hcn':
        assert len(s['strength']) == 2
    else:
        assert 0 in s['delta_j']
    if backend == 'gpu':
        other, kw = setup(name)
        ref = rl.from_scf(other, 2, strength_tol=1.e-10, **kw)
        for k, tol in [('wavenumber', 1.e-8), ('strength', 2.e-8)]:
            print(name, k, abs(s[k]-ref[k]).max())
            np.testing.assert_allclose(s[k], ref[k], atol=tol, rtol=0)
        for k in ('lower', 'upper'):
            np.testing.assert_equal(s[k], ref[k])


def test_distinct_rotors_and_frames():
    lower = _general()
    upper = dict(_general(74), rotational=np.array([.96, .63, .20]))
    mu = np.array([.6, .2, -.7])
    el, eu, reference = _euler(lower, mu, 3, upper=upper)
    band = rl.band(lower, upper, 32., mu, 2)
    i, f = band['lower'], band['upper']
    np.testing.assert_allclose(band['energy'], 32.+eu[f]-el[i])
    values = np.zeros_like(reference)
    values[i, f] = band['strength']
    np.testing.assert_allclose(values, reference, rtol=1.e-10, atol=1.e-13)
    np.testing.assert_allclose(values.sum(axis=1), band['strength_sum'])
    np.testing.assert_allclose(band['strength_sum'],
                               (mu @ mu)*band['lower_levels']['degeneracy'])
    assert set(band['branch']) == set('PQR')
    # A common frame rotation and an independent column sign choice
    # on the upper state leave every line unchanged.
    x = Rotation.from_rotvec([.42, .11, -.61]).as_matrix()
    sign = np.array([-1., -1., 1.])
    new = dict(upper, axes=x*sign,
               tau=upper['tau']*np.einsum('a,b,c,d->abcd', sign, sign, sign, sign))
    check = rl.band(dict(lower, axes=x), new, 32., x @ mu, 2, frame='cartesian')
    for key in ('energy', 'strength', 'delta_j'):
        np.testing.assert_allclose(band[key], check[key], atol=1.e-13)


@pytest.mark.parametrize('axis', [0, 2])
def test_parallel_band(axis):
    x = np.eye(3)[axis]
    a = 1.81 if axis == 0 else .79
    b = np.where(x, a, 1.)
    bu = np.where(x, a-.12, .97)
    s = rl.band(dict(rotational=b), dict(rotational=bu), 100., x, 4, distortion=False)
    assert set(s['branch']) == set('PQR')
    assert s['upper_levels']['j'].max() == 5
    expected = []
    for j in range(5):
        for k in range(j+1):
            e = j*(j+1)+(a-1.)*k*k
            for delta in (-1, 0, 1):
                p = j+delta
                if p < k or (delta == 0 and k == 0):
                    continue
                f = 100.+.97*p*(p+1)+(a-.12-.97)*k*k-e
                if delta == 0:
                    h = (2*j+1)*k*k/(j*(j+1))
                else:
                    m = max(j, p)
                    h = (m*m-k*k)/m
                expected.append((f, (1 if k == 0 else 2)*h))
    np.testing.assert_allclose(np.stack([s['energy'], s['strength']], axis=1),
                               sorted(expected), atol=1.e-12)


def test_co_band_and_linear_frames():
    from benchmarks.rotor_band import co, heterodyne, standards
    from benchmarks.rotor_lines import MHZ

    s = co()
    assert list(s['branch']) == list('PPPPRRRRR')
    np.testing.assert_allclose(s['energy']*MHZ, s['wavenumber']*29979.2458, rtol=1.e-15)
    np.testing.assert_allclose(s['wavenumber'], standards(), rtol=0., atol=7.e-7)
    assert abs(co(False)['wavenumber']-standards()).max() > .003
    np.testing.assert_allclose(s['strength'], [4, 3, 2, 1, 1, 2, 3, 4, 5])
    # The relative quartic check cannot imply MHz accuracy at high J.
    rows = np.array(list(heterodyne()))
    np.testing.assert_allclose(rows[:, 3], [64593152.06, 62022472.18, 60214077.99],
                               atol=.005, rtol=0.)
    assert rows[-1, 2]-rows[-1, 3] > 33.
    t = dict(rotational=[.3]*2, axes=np.eye(3)[:, 1:])
    u = dict(t, axes=t['axes'][:, ::-1])
    z = rl.band(t, u, 1., [1., 0., 0.], 0, frame='cartesian', distortion=False)
    np.testing.assert_allclose(z['energy'], [1.6])
    np.testing.assert_equal(z['branch'], ['R'])


def test_band_guards():
    t = _general()
    mu = [1., 0., 0.]
    for bad in (0., -.1, 1j, np.nan):
        with pytest.raises(ValueError, match='origin'):
            rl.band(t, t, bad, mu, 1)
    with pytest.raises(ValueError, match='nonpositive'):
        rl.band(t, t, .1, mu, 2)
    with pytest.raises(ValueError, match='axes'):
        rl.band(t, dict(t, axes=np.eye(3)), 100., mu, 1)
    with pytest.raises(ValueError, match='axes'):
        rl.band(dict(t, axes=np.eye(3)), dict(t, axes=Rotation.from_rotvec(mu).as_matrix()),
                100., mu, 1)
    lin = dict(rotational=[1., 1.], axes=np.eye(3)[:, 1:])
    with pytest.raises(ValueError, match='rotor type'):
        rl.band(lin, t, 100., 1., 0, distortion=False)
    with pytest.raises(ValueError, match='molecular axis'):
        rl.band(lin, dict(lin, axes=np.eye(3)[:, :2]), 100., 1., 2, distortion=False)
    # Guard the final Jmax+1 shell as well as the initial manifold.
    with pytest.raises(ValueError, match='quartic fraction.*J=1'):
        rl.band(t, dict(t, tau=t['tau']*1.e4), 100., mu, 0)
    top = dict(rotational=[1.05, 1., .95],
               tau=-.6*np.einsum('ij,kl->ijkl', np.eye(3), np.eye(3)))
    with pytest.raises(ValueError, match='turnover at J=2'):
        rl.band(t, top, 100., mu, 1, max_fraction=.99)
    dark = rl.band(t, t, 100., [0., 0., 0.], 1)
    assert not dark['energy'].size
    np.testing.assert_equal(dark['strength_sum'], 0.)


@pytest.mark.parametrize('name, available', [('h2o', [0, 1, 2]), ('hdo', [0, 2])])
def test_isolated_fundamentals_and_mixed_root(name, available):
    from benchmarks.rotor_band import field
    from electrolites import anharmonic as an

    ff = field(name)
    a = an.vpt2(ff)
    for mode in available:
        s = rl.fundamental(ff, mode, 2, strength_tol=1.e-10)
        assert s['state_weight'] == pytest.approx(1., abs=1.e-14)
        assert s['origin']*an.CM == pytest.approx(a['fundamentals'][mode])
        np.testing.assert_allclose(s['lower_rotational']*an.CM, a['rotational_0'])
        np.testing.assert_allclose(s['upper_rotational']*an.CM,
                                   a['rotational_0']-a['alpha'][mode])
        total = np.bincount(s['lower'], weights=s['strength'])
        norm = a['moment'][mode] @ a['moment'][mode]
        np.testing.assert_allclose(total, s['lower_levels']['degeneracy']*norm,
                                   rtol=1.e-8, atol=1.e-16)
        assert set(s['branch']) == set('PQR')
        assert len(s['energy']) == (27 if name == 'h2o' else 54)
    if name == 'hdo':
        assert a['vectors'][1, 1]**2 == pytest.approx(.64788, abs=.0001)
        with pytest.raises(ValueError, match='mixed GVPT2'):
            rl.fundamental(ff, 1, 2)
    for bad in (-1, len(ff['omega']), .5, True):
        with pytest.raises(ValueError, match='mode'):
            rl.fundamental(ff, bad, 1)
    with pytest.raises(ValueError, match='dipole'):
        rl.fundamental(dict(ff, has_dipole=False), 0, 1)
    for bad in (-ff['omega'], np.zeros_like(ff['omega'])):
        with pytest.raises(ValueError, match='omega'):
            rl.fundamental(dict(ff, omega=bad), 0, 1)
    with pytest.raises(NotImplementedError, match='omega must be real'):
        rl.fundamental(dict(ff, omega=1j*ff['omega']), 0, 1)
    w = ff['omega'].copy()
    w[1] = w[0]+.3/an.CM
    with pytest.raises(ValueError, match='isolated harmonic'):
        rl.fundamental(dict(ff, omega=w), 0, 1)
    if name == 'h2o':
        # Accidental near-degeneracy with an uncoupled overtone. A unit
        # product-state projection alone is insufficient in this case.
        w[1] = 2*w[0]+.4/an.CM
        shifted = dict(ff, omega=w, displacement=ff['displacement']*np.sqrt(
            ff['omega']/w)[:, None, None])
        for key in ('cubic', 'quartic', 'zeta'):
            shifted[key] = np.zeros_like(ff[key])
        with pytest.raises(ValueError, match='GVPT2 level is not isolated'):
            rl.fundamental(shifted, 1, 1)


def test_ion_dipole_about_mass_centre():
    from pyscf import gto, scf

    # HeH+ at its STO-3G minimum. The laboratory dipole shifts by
    # +displacement, while the intrinsic rotational strengths are invariant.
    x = np.array([[0., 0., -.0568207667], [0., 0., 1.69965152]])
    mass = [4.002603254, 1.007825032]
    spectra = []
    for offset in (np.zeros(3), np.array([3., -2., .173])):
        mol = gto.M(atom=list(zip(('He', 'H'), x+offset)), charge=1, unit='Bohr',
                    basis='sto3g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-13)
        mu = mol.atom_charges() @ mol.atom_coords()
        mu -= np.einsum('pij,ji->p', mol.intor('int1e_r', comp=3), mf.make_rdm1())
        centre = np.average(mol.atom_coords(), axis=0, weights=mass)
        s = rl.from_scf(mf, 2, mass=mass)
        assert s['strength'][0] == pytest.approx((mu-centre) @ (mu-centre), rel=1.e-10)
        spectra.append(s)
        if not offset.any():
            from electrolites import anharmonic as an

            ff = an.force_field(mf, mass=mass)
            vib = an.vpt2(ff)
            xfer = rl.fundamental(ff, 0, 2)
            assert list(xfer['branch']) == list('PPRRR')
            lower, upper = xfer['lower'], xfer['upper']
            i, f = lower*(lower+1), upper*(upper+1)
            b = vib['rotational_0'].mean()
            d = rd.tensor(ff)['DJ']*an.CM
            expected = (vib['fundamentals'][0]+b*(f-i)
                        -vib['alpha'][0].mean()*f-d*(f*f-i*i))
            np.testing.assert_allclose(xfer['wavenumber'], expected, rtol=1.e-12)
    for key in ('energy', 'strength'):
        np.testing.assert_allclose(spectra[0][key], spectra[1][key], rtol=1.e-10)
