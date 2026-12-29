"""Valence CIS gradients against closed forms, rotated MOs and displaced roots."""
import json

import numpy as np
import pytest
from pyscf import gto
from scipy.linalg import expm

from benchmarks.ndo_cis_grad import ARCHIVE, auxiliary_h2_gradient, model, native_difference
from benchmarks.znddo import determinant
from electrolites.nddo import NDDO
from electrolites.ndo import NDO
from electrolites.ndo_cis_grad import cis_gradient
from electrolites.znddo import ZNDDO

DATA = json.loads(ARCHIVE.read_text())
ROWS = DATA['cases']


def _mf(key, backend='cpu'):
    return model(DATA, key, backend).run()


def _options(key):
    _, _, spin, root = key.split('_')
    return dict(root=int(root), singlet=False if spin == 't' else None)


@pytest.mark.parametrize('method', ['ZNDDO/1', 'ZNDDO/2', 'ZINDO/1', 'INDO/2', 'CNDO/1'])
@pytest.mark.parametrize('r', [1.1, 1.45, 1.62])
def test_h2_single_configuration(method, r):
    """g -> u gives (AA-BB)/sqrt(2) or antisymmetric (AB-BA)/sqrt(2)."""
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}', unit='bohr', basis='sto-3g', verbose=0)
    cls = ZNDDO if method.startswith('ZNDDO') else NDO
    mf = cls(mol, method).run()
    atom = mf._atoms[0]
    z = atom.shells[0][1]
    t = z*r
    poly = 1+11*t/8+3*t*t/4+t**3/6
    dpoly = 11/8+1.5*t+t*t/2
    j = (1-np.exp(-2*t)*poly)/r
    dj = (z*np.exp(-2*t)*(2*poly-dpoly)-j)/r
    for singlet in (True, False):
        result = mf.cis_gradient(singlet=singlet)
        energy = 2*atom.u[0]+1/r-j+(5*z/8-j if singlet else 0)
        grad = -1/r**2-(2 if singlet else 1)*dj
        assert abs(result.e_tot-energy) < 2e-12
        assert result.spin_square == (0 if singlet else 2)
        assert np.isinf(result.root_gap)
        np.testing.assert_allclose(result.gradient, [[0, 0, -grad], [0, 0, grad]],
                                   atol=3e-12, rtol=0)
        np.testing.assert_allclose(result.response_gradient, 0., atol=1e-13)


@pytest.mark.parametrize('spin', ['s', 't'])
def test_beta_cancels(spin):
    keys = [f'znddo-1_{name}_{spin}_1' for name in ('h2', 'h2beta')]
    a, b = [ROWS[key] for key in keys]
    assert abs(a['strict']['scf']-b['strict']['scf']) > .1
    assert abs(a['strict']['total']-b['strict']['total']) < 1e-11
    for left, right in zip(a['steps']['0.0001'], b['steps']['0.0001']):
        assert abs(left[1]-right[1]) < 1e-11
    printed = [c['strict']['gradient'][5] for c in (a, b)]
    assert abs(printed[0]-printed[1]) > .069
    results = [_mf(k).cis_gradient(**_options(k)) for k in keys]
    assert abs(results[0].e_tot-results[1].e_tot) < 1e-13
    np.testing.assert_allclose(results[0].gradient, results[1].gradient, atol=1e-13, rtol=0)


@pytest.mark.parametrize('key', [k for k in ROWS if '_h2' in k])
def test_auxiliary_derivative_diagnostic(key):
    """Separate Gaussian derivative control from the analytic model gradient."""
    mf = _mf(key)
    reported = ROWS[key]['strict']['gradient'][5]
    minus, plus = ROWS[key]['steps']['0.0001']
    fd = (plus[1]-minus[1])/.0002
    assert abs(reported-auxiliary_h2_gradient(mf, '_t_' in key)) < 6e-7
    assert abs(mf.cis_gradient(**_options(key)).gradient[1, 2]-fd) < 5e-8
    assert abs(reported-fd) > .1


@pytest.mark.parametrize('key', [
    'cndo-1_wat_s_1', 'cndo-2_wat_t_1', 'cndo-s_watp_u_1', 'indo-1_wat_s_1',
    'indo-2_wat_t_1', 'indo-s_nh2_u_2', 'zindo-1_fo_t_2', 'zindo-2_watp_u_1',
    'zindo-s_cu2cl2p_u_1', 'mndo_wat_t_1', 'am1_nh2_u_2', 'pm3_fo_s_2',
    'pm3_fo_t_2', 'znddo-1_scf3_s_1', 'znddo-1_cu2cl2_t_1', 'znddo-2_watp_u_1'])
@pytest.mark.parametrize('window', [False, True])
def test_state_following(key, window):
    mf = _mf(key)
    options = _options(key)
    if window:
        options.update(frozen=1, nvir=2)
    result = mf.cis_gradient(**options)
    direction, fd = native_difference(mf, **options)
    assert abs(np.sum(result.gradient*direction)-fd) < 1e-8
    assert result.root_gap > 0 and result.curvature > 0
    assert result.response_residual < 1e-10
    np.testing.assert_allclose(result.gradient.sum(axis=0), 0., atol=5e-13)
    torque = np.cross(mf.mol.atom_coords(), result.gradient).sum(axis=0)
    np.testing.assert_allclose(torque, 0., atol=1e-8)
    if not window:
        ref = ROWS[key]['strict']
        minus, plus = ROWS[key]['steps']['0.0001']
        fd = (plus[1]-minus[1])/.0002
        assert abs(result.e_tot-ref['total']) < 6e-6
        assert abs(result.gradient[1, 2]-fd) < 3e-5


def _rotated_functional(mf, cis, result, generators, angle, frozen):
    """Explicit off-canonical singles matrix contraction and Z constraint."""
    cs = mf.mo_coeff if mf.unrestricted else [mf.mo_coeff]
    q = [c @ expm(angle*g) for c, g in zip(cs, generators)]
    rot = np.array([b @ a.T for a, b in zip(cs, q)])
    p = np.array([c[:, :n] @ c[:, :n].T for c, n in zip(q, mf._occupied)])
    d = p if mf.unrestricted else 2*p[0]
    f = mf.get_hcore()+mf.get_veff(d)
    if not mf.unrestricted:
        f = f[None]
    energy, blocks = 0., []
    for n, c, h, amplitudes in zip(mf._occupied, q, f, cis.amplitudes):
        x = amplitudes[result.root-1]
        o, v = c[:, frozen:n], c[:, n:n+x.shape[1]]
        energy += np.sum(x*(x @ (v.T @ h @ v)-(o.T @ h @ o) @ x))
        k = mf._mo_eri(o, o, v, v)
        energy -= np.einsum('ia,ijab,jb', x, k, x)
        blocks.append((o, v, x))
    if cis.multiplicity != 3:
        for o, v, x in blocks:
            for o2, v2, x2 in blocks:
                j = mf._mo_eri(o, v, o2, v2)
                energy += mf._fac*np.einsum('ia,iajb,jb', x, j, x2)
    z = rot @ result.response_density @ rot.transpose(0, 2, 1)
    return np.array([energy, np.sum(z*f)])


@pytest.mark.parametrize('key', ['zindo-s_wat_s_1', 'pm3_fo_t_2', 'znddo-2_nh2_u_2'])
@pytest.mark.parametrize('space', [{}, {'frozen': 1}, {'nvir': 1}, {'frozen': 1, 'nvir': 1}])
def test_orbital_lagrangian(key, space):
    mf = _mf(key)
    opts = _options(key)
    value = mf.cis_gradient(**opts, **space)
    cis = mf.cis(opts['root'], singlet=opts['singlet'], **space)
    rng = np.random.default_rng(475)
    g = rng.normal(size=value.response_density.shape)
    g = (g-g.transpose(0, 2, 1))/np.linalg.norm(g)

    def evaluate(angle):
        return _rotated_functional(mf, cis, value, g, angle, space.get('frozen', 0))

    np.testing.assert_allclose(evaluate(0), [value.e_exc, 0.], atol=1e-10, rtol=0)
    deriv = (evaluate(1e-5)-evaluate(-1e-5))/2e-5
    assert abs(deriv[0]) > 1e-6
    assert abs(deriv.sum()) < 2e-9


@pytest.mark.parametrize('key', [k for k in ROWS if '_scf2_' in k])
def test_negative_root_reference(key):
    mf = model(DATA, key)
    ref = ROWS[key]['strict']
    dm, _ = determinant(mf, ref)
    mf.kernel(dm, mom=True)
    assert ref['total'] < ref['scf']
    assert abs(mf.e_tot+mf.cis(1).energies[0]-ref['total']) < 6e-6
    with pytest.raises(ValueError, match='nonpositive'):
        mf.cis_gradient()


def test_unstable_and_degenerate_spaces():
    def reference(atom, spin=0):
        return ZNDDO(gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)).run()

    co = reference('C 0 0 0; O 0 0 1.14')
    with pytest.raises(ValueError, match='near-degenerate'):
        co.cis_gradient()
    with pytest.raises(ValueError, match='window splits'):
        co.cis_gradient(nvir=1)
    ch4 = reference('C 0 0 0; H .6 .6 .6; H -.6 -.6 .6; H -.6 .6 -.6; H .6 -.6 -.6')
    with pytest.raises(ValueError, match='window splits'):
        ch4.cis_gradient(frozen=2)
    h2 = reference('H 0 0 0; H 0 0 2')
    with pytest.raises(ValueError, match='spin breaking'):
        h2.cis_gradient()
    oh = reference('O 0 0 0; H 0 0 .97', 1)
    with pytest.raises(ValueError, match='singular'):
        oh.cis_gradient(2)


def test_invalid_inputs():
    with pytest.raises(TypeError):
        cis_gradient(None)
    mf = model(DATA, 'pm3_wat_s_1')
    with pytest.raises(ValueError, match='converge'):
        mf.cis_gradient()
    mf.kernel()
    for opts in ({'root': 0}, {'root': True}, {'root': 99}, {'tol': -1.}, {'tol': np.nan},
                 {'singlet': 3}, {'nvir': 9}, {'frozen': -1}):
        with pytest.raises(ValueError):
            mf.cis_gradient(**opts)
    mf.max_memory = .0001
    with pytest.raises(MemoryError):
        mf.cis_gradient()
    mf.mol.set_geom_(mf.mol.atom_coords()*1.1, unit='bohr')
    with pytest.raises(ValueError, match='reset'):
        mf.cis_gradient()


@pytest.mark.parametrize('key', ['zindo-s_wat_t_1', 'pm3_fo_s_2', 'znddo-2_watp_u_1',
                                 'znddo-1_cu2cl2_s_1'])
def test_gpu(key):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    options = dict(frozen=1, nvir=2, **_options(key))
    cpu = _mf(key).cis_gradient(**options)
    gpu = _mf(key, 'gpu').cis_gradient(**options)
    assert abs(cpu.e_tot-gpu.e_tot) < 3e-11
    for prop in ('gradient', 'response_gradient', 'response_density'):
        np.testing.assert_allclose(getattr(cpu, prop), getattr(gpu, prop), atol=3e-9, rtol=0)


@pytest.mark.parametrize('family', ['NDO', 'NDDO', 'ZNDDO', 'IntFA'])
def test_custom_interactions_and_alternative_profile(family):
    mol = model(DATA, 'pm3_fo_s_2').mol
    if family == 'NDO':
        mf = NDO(mol, 'ZINDO/S', pp_sigma=1.1, pp_pi=.71, fgamma=1.08)
    elif family == 'IntFA':
        mf = NDO(mol, 'ZINDO/S', interaction_factors={'SP_SIGMA': .92, 'PP_PI': .61},
                 parameters={'O': {'zp1': 2.23}})
    elif family == 'NDDO':
        mf = NDDO(mol, 'AM1', profile='mopac', parameters={'O': {'uss': -96.}})
    else:
        mf = ZNDDO(mol, 'ZNDDO/1', pp_pi=.97, parameters={'C': {'betas': 20.}})
    mf.conv_tol_grad, mf.conv_tol = 1e-12, 1e-13
    mf.kernel()
    options = dict(root=2, singlet=False, frozen=1, nvir=2)
    direction, value = native_difference(mf, **options)
    assert abs(np.sum(direction*mf.cis_gradient(**options).gradient)-value) < 1e-8


@pytest.mark.parametrize('key', ['znddo-1_scf3_s_1', 'zindo-s_wat_t_1', 'pm3_watp_u_1'])
def test_rotation_covariance(key):
    mf = _mf(key)
    options = _options(key)
    g = mf.cis_gradient(**options)
    angle = np.array([[0, .37, -.4], [-.37, 0, .63], [.4, -.63, 0]])
    rot = expm(angle)
    xyz = mf.mol.atom_coords() @ rot + np.array([.65, -.48, 2.1])
    mf.reset(mf.mol.set_geom_(xyz, unit='bohr', inplace=False)).kernel()
    rotated = mf.cis_gradient(**options)
    assert abs(g.e_tot-rotated.e_tot) < 3e-11
    np.testing.assert_allclose(g.gradient @ rot, rotated.gradient, atol=2e-9, rtol=0)


def test_reject_unstable_user_parameters():
    mol = model(DATA, 'pm3_fo_s_2').mol
    mf = ZNDDO(mol, 'ZNDDO/1', pp_pi=.81, parameters={'C': {'betas': 20.}}).run()
    assert not mf.stability(spin_breaking=True).stable
    with pytest.raises(ValueError, match='spin breaking'):
        mf.cis_gradient(root=2, singlet=False, frozen=1, nvir=2)
