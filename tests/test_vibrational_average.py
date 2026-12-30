"""Independent oscillator and Cartesian tests of I13 property averages."""
import json
from itertools import permutations

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.vibrational_average import properties, reference
from benchmarks.vibrational_average_orca import DATA, ORIGINS, origin_control, replay
from electrolites import anharmonic as an
from electrolites import vibrational_average as va


def test_thermal_and_zero_point_against_two_quantum_oscillators():
    # Truncated product basis built only from raising and lowering operators.
    # V(e) = H0 + e*V3 + e²*V4, P(e) = P0 + e*P1 + e²*P2.
    # Extract the e² coefficient directly from canonical traces.
    n = 15
    w = np.array([.004, .0053])
    a = np.diag(np.sqrt(np.arange(1, n)/2), 1)
    x = np.kron(a+a.T, np.eye(n))
    y = np.kron(np.eye(n), a+a.T)
    q = np.arange(n)+.5
    h0 = np.diag((w[0]*q[:, None]+w[1]*q).ravel())
    h3 = .00012*x@x@x-.00021*x@x@y+.00044*x@y@y+.00008*y@y@y
    h4 = .0002*(x@x@x@x+y@y@y@y)
    p1 = 1.5*x-3.2*y
    p2 = .23*x@x-.61*y@y+1.7*x@y
    temp = np.array([0., 298.15, 500.])

    def exact(eps):
        e, c = np.linalg.eigh(h0+eps*h3+eps**2*h4)
        # Avoid subtracting the constant part and dividing a tiny residual by e².
        diag = np.einsum('ij,ij->j', c, (p1/eps+p2) @ c)
        kt = temp[1:, None]*nist.BOLTZMANN/nist.HARTREE2J
        wt = np.exp(-(e-e[0])/kt)
        return np.r_[diag[0], (wt @ diag)/wt.sum(axis=1)]

    actual = (4*exact(.001)-exact(.002))/3
    ff = dict(omega=w, cubic_ijj=[[.00072, .00088], [-.00042, .00048]])
    r = va.average(ff, 7., [1.5, -3.2], [.46, -1.22], temp)
    np.testing.assert_allclose(r['correction'], actual, atol=1e-9, rtol=0)
    np.testing.assert_allclose(r['value'], 7.+actual, atol=1e-9, rtol=0)
    np.testing.assert_allclose(r['electrical']+r['mechanical'], r['by_mode'].sum(axis=1))
    assert r['by_mode'].shape == (3, 2)
    np.testing.assert_array_equal(r['centrifugal'], np.zeros(len(temp)))
    for t, a in zip(temp, actual):
        s = va.average(ff, 7., [1.5, -3.2], [.46, -1.22], t)
        assert s['correction'] == pytest.approx(a, abs=1e-9)


def test_degenerate_mode_rotation_and_sign_leave_tensor_unchanged():
    rng = np.random.default_rng(77)
    w = [.003, .003, .007]
    c = rng.normal(size=(3,)*3)*.001
    c = sum(c.transpose(p) for p in permutations(range(3)))/6
    p = rng.normal(size=(5, 3, 3))
    p1 = rng.normal(size=(3,)+p.shape)
    p2 = rng.normal(size=(3, 3)+p.shape)
    p2 = .5*(p2+p2.transpose(1, 0, 2, 3, 4))
    a = .73
    u = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, -1]])
    ref = va.average(dict(omega=w, cubic=c), p, p1, np.einsum('ii...->i...', p2), [0., 650.])
    ff = dict(omega=w, cubic_ijj=np.einsum('ijk,ai,bj,bk->ab', c, u, u, u))
    rotated = va.average(ff, p, np.einsum('ai,i...->a...', u, p1),
                         np.einsum('ai,aj,ij...->a...', u, u, p2), [0., 650.])
    for k in ('electrical', 'mechanical', 'correction', 'value'):
        np.testing.assert_allclose(rotated[k], ref[k], atol=1e-14, rtol=0)
    assert rotated['by_mode'].shape == (2, 3, 5, 3, 3)


def test_single_stencil_shared_by_scalar_and_tensor_and_multiple_temperatures():
    d = np.eye(6)[:2].reshape(2, 2, 3)
    ff = dict(omega=[.005, .006], displacement=d, cubic_ijj=np.zeros((2, 2)))
    coords = np.arange(6).reshape(2, 3)
    calls, buf = [], np.zeros((2, 2))

    def sample(r):
        x, y = (r-coords)[0, :2]
        calls.append((x, y))
        buf[:] = [[x**4+y**2, x**3], [3*x, 5*x**2+2*y]]
        return {'tensor': buf, 'scalar': 2+x-y+y**4+x**2}

    surface = va.surfaces(ff, coords, sample, step=.125, extrapolate=True)
    np.testing.assert_allclose(surface['tensor']['first'], [[[0., 0.], [3., 0.]],
                                                           [[0., 0.], [0., 2.]]], atol=1e-14)
    np.testing.assert_allclose(surface['tensor']['second'], [[[0., 0.], [0., 10.]],
                                                            [[2., 0.], [0., 0.]]], atol=1e-14)
    result = va.average(ff, **surface['scalar'], temperature=[0., 298., 430.])
    assert result['value'][0] == pytest.approx(2.5)
    assert np.all(np.diff(result['value']) > 0)
    assert len(set(calls)) == len(calls) == 9


@pytest.mark.parametrize('key,bad', [('omega', []), ('omega', [-1]), ('omega', [np.nan]),
                                     ('cubic_ijj', [1]), ('cubic_ijj', [[np.inf]])])
def test_malformed_fields(key, bad):
    ff = dict(omega=[.005], cubic_ijj=[[0.]])
    ff[key] = bad
    with pytest.raises(ValueError, match=key):
        va.moments(ff)


def test_invalid_temperature_shape_and_state():
    ff = dict(omega=[.005], cubic=[[[0.]]], rotor='linear', displacement=np.ones((1, 2, 3)))
    for temp in (-.1, True, np.nan, [np.inf], [[0.]], []):
        with pytest.raises(ValueError, match='temperature'):
            va.moments(ff, temp)
    with pytest.raises(ValueError, match='nonlinear'):
        va.moments(ff, 298., rotation=True)
    with pytest.raises(ValueError, match='rotation'):
        va.moments(ff, rotation='yes')
    with pytest.raises(ValueError, match='second'):
        va.average(ff, 0., [1.], [[1.]])
    with pytest.raises(NotImplementedError, match='real'):
        va.average(ff, 0., [1.+1j], [1.])
    with pytest.raises(ValueError, match='no dipole'):
        va.dipole(ff, np.zeros(3))
    x = np.zeros((2, 3))
    for kwargs in ({'step': 0}, {'step': np.nan}, {'extrapolate': 'no'}):
        with pytest.raises(ValueError):
            va.surfaces(ff, x, lambda r: {'A': 0.}, **kwargs)
    for bad in ({}, {'x': 0.}, {'A': [0.]}, {'A': np.inf}):
        with pytest.raises(ValueError):
            va.surfaces(ff, x, lambda r: bad if r.any() else {'A': 0.})


def test_orca_raw_points_moments_and_g_origin_control():
    refs = json.loads(DATA.read_text())
    for name, row in refs['scalar'].items():
        # Rounding the printed <Q>, <Q²> to six decimals dominates this check.
        h = float(name.split('-')[1])
        np.testing.assert_allclose(replay(row, h), row['correction'], atol=1.6e-4, rtol=0)
    for step, group in refs['g'].items():
        h = float(step)
        for ori in ORIGINS:
            row = group[ori]
            np.testing.assert_allclose(replay(row, h), row['correction'], atol=5.1e-7, rtol=0)
        spin, nuc = [replay(group[k], h)[1, 0]*1e6 for k in ORIGINS]
        assert .87 < spin*h < .95  # spurious 1/h dependence of the printed g_yx correction
        assert abs(nuc) < 4e-5


def test_spin_origin_reconstruction_is_a_diagnostic_only():
    group = json.loads(DATA.read_text())['g']['0.05']
    r = origin_control(group, .05)
    assert r['max_point_error'] < .04  # ppm
    assert -.0172 < r['x_per_h'][0] < -.017
    assert abs(r['x_per_h'][1]) < 1e-7
    spin, nuc, proxy, nuclear, physical = r['correction']
    assert spin == pytest.approx(proxy, abs=.001)
    assert abs(physical) < 1e-3 and abs(nuclear-nuc) < 1e-3


def _log_det_inertia(coords, mass):
    r = coords-mass @ coords/mass.sum()
    inertia = np.zeros((3, 3))
    for x, m in zip(r, mass):
        inertia += m*(np.dot(x, x)*np.eye(3)-np.outer(x, x))
    return np.linalg.slogdet(inertia)[1]


@pytest.mark.parametrize('name', ['h2o', 'nh2'])
def test_gradients_against_displaced_hessians_and_orca(name):
    mf = reference(name)
    coords = mf.mol.atom_coords()
    saved = mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol
    fields, kw = properties(name)
    compact, p = va.scf_surfaces(mf, ('dipole', 'efg', *fields), options=kw, extrapolate=True)
    full = an.force_field(mf, extrapolate=True)
    assert saved == (mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol)
    np.testing.assert_array_equal(mf.mol.atom_coords(), coords)
    assert 'quartic' not in compact and 'cubic' not in compact
    for key in ('curvature', 'gradient_curvature'):
        np.testing.assert_allclose(compact[key], 1., atol=3e-6, rtol=0)
    s = np.sign(np.einsum('iax,iax->i', compact['modes'], full['modes']))
    f = np.einsum('ijj->ij', full['cubic'])
    np.testing.assert_allclose(compact['cubic_ijj'], s[:, None]*f, atol=1.e-7, rtol=0)
    h = 1e-4
    mass = compact['mass']
    log_grad = [(_log_det_inertia(coords+h*d, mass)-_log_det_inertia(coords-h*d, mass))/(2*h)
                for d in compact['displacement']]
    np.testing.assert_allclose(compact['log_inertia1'], log_grad, rtol=0, atol=1e-9)
    t = [0., 298.15, 900.]
    q = va.moments(compact, t, rotation=True)
    thermal = np.array(t)[:, None]*nist.BOLTZMANN/nist.HARTREE2J
    np.testing.assert_allclose(q['centrifugal'], .5*thermal*log_grad/compact['omega'],
                               rtol=0, atol=1e-9)
    ref = va.moments(full, t, rotation=True)
    np.testing.assert_allclose(q['centrifugal'], s*ref['centrifugal'], rtol=0, atol=1e-7)
    mu = mf.dip_moment(unit='AU', verbose=0)
    np.testing.assert_allclose(p['dipole']['equilibrium'], mu, rtol=0, atol=1e-8)
    r = va.average(compact, **p['dipole'], temperature=t, rotation=True)
    np.testing.assert_allclose(r['correction'], va.dipole(full, mu, t, rotation=True)['correction'],
                               atol=1.e-6, rtol=0)
    efg = va.average(compact, **p['efg'])['correction']
    np.testing.assert_allclose(np.trace(efg, axis1=-1, axis2=-2), 0., atol=1e-8)
    assert abs(efg).max() > 1e-4
    refs = json.loads(DATA.read_text())['scalar']
    comparisons = {'shielding': ('NMR-0.05-strict', 1e-3),
                   'spin_spin': ('JCOUPLING-0.05', 4e-4),
                   'hfc': ('Atensor-0.05-strict', .005)}
    for k in fields:
        correction = va.average(compact, **p[k])['correction']
        if k == 'g_tensor':
            # NH2 in the manual's oblique input frame. The H-H axis is
            # an eigenvector by symmetry, in contrast to the origin control.
            axis = coords[1]-coords[2]
            axis /= np.linalg.norm(axis)
            assert np.linalg.norm(np.cross(axis, correction @ axis)) < 1e-9
            assert 2.3e-5 < np.trace(correction) < 2.6e-5
        else:
            label, tol = comparisons[k]
            np.testing.assert_allclose(np.trace(correction, axis1=-1, axis2=-2)/3,
                                       refs[label]['correction'], rtol=0, atol=tol)


def test_reused_force_field_no_gradient_or_hessian_and_mass_check(monkeypatch):
    mf = reference('h2o')
    full = an.force_field(mf)
    coords = mf.mol.atom_coords()
    # Different electronic level from the force field, same frame.
    mol = gto.M(atom=list(zip('OHH', coords)), unit='Bohr', basis='sto-3g', verbose=0)
    other = scf.RHF(mol).run()
    calls = []

    def unused(*args):
        pytest.fail('a reused force field needs no further energy derivatives')

    def evaluate(obj):
        calls.append(obj.e_tot)
        return dict(energy=obj.e_tot, density=obj.make_rdm1())

    monkeypatch.setattr(type(other), 'Hessian', unused)
    monkeypatch.setattr(type(other), 'nuc_grad_method', unused)
    for ff in (full, dict(full, coords=coords)):
        field, values = va.scf_surfaces(other, evaluate, ff=ff, step=.08)
        assert field is ff
        assert values['density']['first'].shape == (3, mol.nao, mol.nao)
        assert values['energy']['equilibrium'] == pytest.approx(other.e_tot, abs=1e-7)
    assert len(calls) == 14
    with pytest.raises(ValueError, match='fixes the masses'):
        va.scf_surfaces(other, ff=full, mass=full['mass'])
    with pytest.raises(ValueError, match='equilibrium coordinates'):
        va.scf_surfaces(other, ff=dict(full, coords=coords+.1))
    with pytest.raises(ValueError, match='normal modes'):
        va.scf_surfaces(other, ff=dict(full, mass=full['mass']*2))
    with pytest.raises(ValueError, match='atom identities'):
        va.scf_surfaces(other, ff=dict(full, atoms=[7, 1, 1]))
    with pytest.raises(ValueError, match='options'):
        va.scf_surfaces(other, 'dipole', options={'dipole': {'dm': other.make_rdm1()}})
    with pytest.raises(ValueError, match='properties'):
        va.scf_surfaces(other, ['dipole', 'dipole'])


def test_linear_isotope_and_nonstationary_reference():
    mol = gto.M(atom='H 0 0 0; H 0 0 .73', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    with pytest.raises(ValueError, match='converge'):
        va.scf_surfaces(mf)
    mf.run()
    with pytest.raises(ValueError, match='optimize'):
        va.scf_surfaces(mf)
    eq = an.relax(mf)
    light, p = va.scf_surfaces(eq, ['dipole', 'efg'])
    heavy, _ = va.scf_surfaces(eq, mass=2*light['mass'])
    assert light['rotor'] == heavy['rotor'] == 'linear'
    np.testing.assert_allclose(heavy['omega'], light['omega']/np.sqrt(2), atol=1e-10)
    np.testing.assert_allclose(va.average(light, **p['dipole'])['value'], 0., atol=1e-9)
    r = va.average(light, **p['efg'])['correction']
    np.testing.assert_allclose(r[0], r[1], atol=1e-8)
    with pytest.raises(ValueError, match='positive mass'):
        va.scf_surfaces(eq, mass=[0., 1.])
    with pytest.raises(NotImplementedError, match='density fitting'):
        va.scf_surfaces(eq.density_fit().run())


def test_displaced_scf_and_gradient_failure_are_not_silently_accepted(monkeypatch):
    mol = gto.M(atom='H 0 0 0; H 0 0 .73', basis='sto-3g', verbose=0)
    eq = an.relax(scf.RHF(mol).run())
    displacement, gradient = an._displaced, va._gradient

    def broken(mf, x):
        obj = displacement(mf, x)
        if not np.array_equal(x, mf.mol.atom_coords()):
            obj.kernel = lambda **kwargs: None
            obj.converged = False
        return obj

    with monkeypatch.context() as patch:
        patch.setattr(an, '_displaced', broken)
        with pytest.raises(RuntimeError, match='SCF did not converge'):
            va.scf_surfaces(eq)
    monkeypatch.setattr(va, '_gradient', lambda obj: -gradient(obj))
    with pytest.raises(RuntimeError, match='gradients and Hessian'):
        va.scf_surfaces(eq)


def test_gpu_heteronuclear_diatomic():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.is_available():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    mol = gto.M(atom='H 0 0 0; F 0 0 .916', basis='sto-3g', verbose=0)
    eq = an.relax(scf.RHF(mol).run(conv_tol=1e-11))
    gpu = scf.RHF(eq.mol).to_gpu().run(conv_tol=1e-11, direct_scf_tol=1e-15)
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    fields = []
    for ref in (eq, gpu):
        ff, p = va.scf_surfaces(ref, ['dipole', 'efg'])
        fields.append((ff, {k: va.average(ff, **x)['correction'] for k, x in p.items()}))
    (ff, cpu), (gf, device) = fields
    np.testing.assert_allclose(gf['frequency'], ff['frequency'], atol=.005, rtol=0)
    for k in ('dipole', 'efg'):
        assert abs(cpu[k]).max() > 1e-4
        np.testing.assert_allclose(device[k], cpu[k], atol=3e-5, rtol=0)
