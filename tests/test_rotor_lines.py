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


def _euler(terms, mu, jmax):
    """Direct Haar integral of the space-fixed vector over all three angles."""
    z, w = np.polynomial.legendre.leggauss(jmax+3)
    n = 2*jmax+3
    phase = np.arange(n)*(2*np.pi/n)
    a, b, c = np.meshgrid(phase, np.arccos(z), phase, indexing='ij')
    rotation = Rotation.from_euler('ZYZ', np.array([a, b, c]).reshape(3, -1).T)
    lab = rotation.apply(mu[[1, 2, 0]]).reshape(*a.shape, 3)
    lab *= w[None, :, None, None]/(2*n*n)
    functions, energies = [], []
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
    strength = np.zeros(((jmax+1)**2,)*2)
    for i, left in enumerate(functions):
        for j, right in enumerate(functions):
            shape = (2*i+1, 2*i+1, 2*j+1, 2*j+1)
            for axis in lab.reshape(-1, 3).T:
                matrix = left.conj().T @ (axis[:, None]*right)
                strength[i*i:(i+1)**2, j*j:(j+1)**2] += (
                    abs(matrix.reshape(shape))**2).sum(axis=(0, 2))
    return np.array(energies), strength


def test_cartesian_dipole_euler_integral():
    terms = _general()
    mu = np.array([.92, -.45, .27])
    exact_e, exact_s = _euler(terms, mu, 3)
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
