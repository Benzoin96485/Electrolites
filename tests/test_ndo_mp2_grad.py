"""Canonical valence MP2 gradients, density derivatives and response controls."""
import json

import numpy as np
import pytest
from pyscf import gto

from benchmarks.ndo_cis_grad import ARCHIVE, model
from benchmarks.ndo_mp2_grad import native_difference
from electrolites.nddo import NDDO
from electrolites.ndo import NDO
from electrolites.ndo_mp2_grad import OrbitalResponseError, mp2_gradient
from electrolites.znddo import ZNDDO

DATA = json.loads(ARCHIVE.read_text())


def _mf(key, backend='cpu'):
    return model(DATA, key, backend).run()


@pytest.mark.parametrize('method', ['CNDO/1', 'CNDO/2', 'INDO/1', 'INDO/2', 'ZINDO/1',
                                    'ZINDO/2', 'ZNDDO/1', 'ZNDDO/2'])
@pytest.mark.parametrize('r', [1.10, 1.45, 1.62])
def test_h2_closed_form(method, r):
    """Orthogonal H2 with identical Slater 1s AOs has only one double."""
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}', unit='bohr', basis='sto-3g', verbose=0)
    mf = (ZNDDO if method.startswith('ZNDDO') else NDO)(mol, method).run()
    result = mf.mp2_gradient()
    atom = mf._atoms[0]
    z = atom.shells[0][1]
    t = z*r
    poly = 1+11*t/8+3*t*t/4+t**3/6
    dpoly = 11/8+1.5*t+t*t/2
    j = (1-np.exp(-2*t)*poly)/r
    dj = (z*np.exp(-2*t)*(2*poly-dpoly)-j)/r
    h = -atom.beta[0]*np.exp(-t)*(1+t+t*t/3)
    dh = atom.beta[0]*z*np.exp(-t)*t*(1+t)/3
    gap = j-2*h
    g = (5*z/8-j)/2
    ec = -.5*g*g/gap
    dc = .5*g*dj/gap+.5*(g/gap)**2*(dj-2*dh)
    ehf = 2*atom.u[0]+2*h+5*z/16-1.5*j+1/r
    total = 2*dh-1.5*dj-1/r**2+dc
    assert abs(result.e_corr-ec) < 2.e-13 and result.e_corr_ss == 0
    assert abs(result.e_tot-ehf-ec) < 2.e-13
    assert abs(result.correlation_gradient[1, 2]-dc) < 3.e-13
    np.testing.assert_allclose(result.gradient, [[0, 0, -total], [0, 0, total]],
                               atol=2.e-12, rtol=0)
    np.testing.assert_allclose(result.response_gradient, 0., atol=1.e-15)


@pytest.mark.parametrize('key', [
    'cndo-1_wat_s_1', 'cndo-2_wat_t_1', 'cndo-s_watp_u_1', 'indo-1_wat_s_1',
    'indo-2_wat_t_1', 'indo-s_nh2_u_2', 'zindo-1_fo_t_2', 'zindo-2_watp_u_1',
    'zindo-s_cu2cl2p_u_1', 'mndo_wat_t_1', 'am1_nh2_u_2', 'pm3_fo_s_2',
    'znddo-1_scf3_s_1', 'znddo-1_cu2cl2_t_1', 'znddo-2_watp_u_1'])
@pytest.mark.parametrize('window', [False, True])
def test_displaced_energies(key, window):
    mf = _mf(key)
    options = {}
    if window:
        options = (dict(frozen=(1, 0), nvir=(1, 2)) if mf.unrestricted
                   else dict(frozen=1, nvir=1))
    result = mf.mp2_gradient(**options)
    direct = mf.mp2(**options)
    for prop in ('e_tot', 'e_corr', 'e_corr_os', 'e_corr_ss'):
        assert abs(getattr(result, prop)-getattr(direct, prop)) < 2.e-12
    q, total, corr = native_difference(mf, **options)
    assert abs(np.sum(result.gradient*q)-total) < 1.e-8
    assert abs(np.sum(result.correlation_gradient*q)-corr) < 1.e-8
    assert result.curvature > 0. and result.min_orbital_gap > 0.
    assert result.response_residual < 1.e-10
    np.testing.assert_allclose(result.gradient.sum(axis=0), 0., atol=3.e-13)
    torque = np.cross(mf.mol.atom_coords(), result.gradient).sum(axis=0)
    np.testing.assert_allclose(torque, 0., atol=1.e-8)


@pytest.mark.parametrize('key', ['pm3_fo_s_2', 'znddo-1_scf3_s_1',
                                 'indo-s_nh2_u_2', 'zindo-s_cu2cl2p_u_1'])
def test_relaxed_density(key):
    mf = _mf(key)
    kw = (dict(frozen=(1, 0), nvir=(2, None)) if mf.unrestricted
          else dict(frozen=1, nvir=2))
    result = mf.mp2_gradient(**kw)
    d = result.density_correction
    np.testing.assert_allclose(d.trace(axis1=-2, axis2=-1), 0., atol=5.e-13)
    np.testing.assert_allclose(d, d.swapaxes(-2, -1), atol=1.e-13)
    a = np.random.default_rng(1257).normal(size=mf.get_hcore().shape)
    perturb = (a+a.T)/np.linalg.norm(a+a.T)
    step = .0001
    values = []
    for i in (-2, -1, 1, 2):
        trial = mf.copy()
        trial._hcore = mf.get_hcore()+step*i*perturb
        trial.kernel(mf.make_rdm1(), mom=True)
        values.append(trial.mp2(**kw).e_corr)
    derivative = np.array([1., -8., 8., -1.]) @ values/(12*step)
    assert abs(np.sum(d*perturb)-derivative) < 1.e-8
    assert abs(np.sum(result.unrelaxed_density*perturb)-derivative) > 1.e-7


@pytest.mark.parametrize('family', ['NDO', 'NDDO', 'ZNDDO'])
def test_restricted_limit_and_alternative_profiles(family):
    mol = model(DATA, 'pm3_fo_s_2').mol

    def make(uhf):
        if family == 'NDO':
            mf = NDO(mol, 'ZINDO/S', interaction_factors={'SP_SIGMA': .92, 'PP_PI': .61},
                     parameters={'O': {'zp1': 2.23}}, unrestricted=uhf)
        elif family == 'NDDO':
            mf = NDDO(mol, 'AM1', profile='mopac', parameters={'O': {'uss': -96.}},
                      unrestricted=uhf)
        else:
            mf = ZNDDO(mol, 'ZNDDO/1', pp_pi=.97, parameters={'C': {'betas': 20.}},
                       unrestricted=uhf)
        mf.conv_tol_grad, mf.conv_tol = 1.e-12, 1.e-13
        return mf.run()

    opts = dict(frozen=1, nvir=2)
    mf = make(False)
    r = mf.mp2_gradient(**opts)
    u = make(True).mp2_gradient(frozen=(1, 1), nvir=(2, 2))
    for attr in ('e_tot', 'e_corr_os', 'e_corr_ss', 'response_gradient', 'gradient'):
        np.testing.assert_allclose(getattr(r, attr), getattr(u, attr), rtol=0, atol=2.e-10)
    np.testing.assert_allclose(r.density_correction[0], u.density_correction.sum(axis=0),
                               rtol=0, atol=2.e-10)
    q, total, corr = native_difference(mf, **opts)
    assert abs(np.sum(r.gradient*q)-total) < 1.e-8
    assert abs(np.sum(r.correlation_gradient*q)-corr) < 1.e-8


@pytest.mark.parametrize('key', ['zindo-1_fo_t_2', 'am1_nh2_u_2', 'znddo-1_cu2cl2_t_1',
                                 'zindo-s_cu2cl2p_u_1'])
def test_matrix_free_response(key, monkeypatch):
    from electrolites import _ndo_grad, ndo_post
    mf = _mf(key)
    opts = (dict(frozen=(1, 0), nvir=(1, 2)) if mf.unrestricted
            else dict(frozen=1, nvir=2))
    dense = mf.mp2_gradient(**opts)
    assert dense.diagnostics is None

    def forbidden(*args, **kwargs):
        pytest.fail('explicit four-index MO integrals or dense orbital Hessian requested')

    monkeypatch.setattr(mf, '_mo_eri', forbidden)
    monkeypatch.setattr(ndo_post, '_response', forbidden)
    monkeypatch.setattr(_ndo_grad, '_response', forbidden)
    it = mf.mp2_gradient(solver='davidson', **opts)
    info = it.diagnostics
    assert info.cg_iterations <= info.cg_matvecs
    assert it.response_residual <= info.cg_threshold
    assert info.internal.dimension == sum(n*(mf.nao-n) for n in mf._occupied)
    assert (info.spin_breaking is None) == mf.unrestricted
    for prop in ('gradient', 'curvature', 'density_correction', 'response_gradient'):
        np.testing.assert_allclose(getattr(it, prop), getattr(dense, prop),
                                   rtol=0, atol=1.e-9)
    if not mf.unrestricted:
        assert abs(it.spin_breaking_curvature-dense.spin_breaking_curvature) < 1.e-9


@pytest.mark.parametrize('solver', ['dense', 'davidson'])
def test_empty_limits_and_exclusions(solver):
    def ref(atom, spin=0, charge=0):
        mol = gto.M(atom=atom, spin=spin, charge=charge, basis='sto-3g', verbose=0)
        return ZNDDO(mol).run()

    h2 = 'H 0 0 0; H 0 0 .75'
    for mf, freeze in [(ref(h2, 1, 1), 0), (ref('F 0 0 0', charge=-1), 0), (ref(h2), 1)]:
        result = mf.mp2_gradient(solver=solver, frozen=freeze)
        assert result.e_corr == 0.
        np.testing.assert_allclose(result.density_correction, 0., atol=1.e-15)
        np.testing.assert_allclose(result.gradient, mf.gradient(), atol=1.e-15)
    co = ref('C 0 0 0; O 0 0 1.14')
    with pytest.raises(ValueError, match='window splits'):
        co.mp2_gradient(solver=solver, nvir=1)
    ch4 = ref('C 0 0 0; H .6 .6 .6; H -.6 -.6 .6; H -.6 .6 -.6; H .6 -.6 -.6')
    with pytest.raises(ValueError, match='window splits'):
        ch4.mp2_gradient(solver=solver, frozen=2)
    with pytest.raises(ValueError, match='spin breaking'):
        ref('H 0 0 0; H 0 0 2').mp2_gradient(solver=solver)
    with pytest.raises(ValueError, match='singular'):
        ref('O 0 0 0; H 0 0 .97', spin=1).mp2_gradient(solver=solver)
    inv = ref(h2)
    inv.kernel(2*np.eye(2)-inv.make_rdm1(), mom=True)
    with pytest.raises(ValueError, match='gap'):
        inv.mp2_gradient(solver=solver)


def test_input_and_convergence_controls():
    with pytest.raises(TypeError):
        mp2_gradient(None)
    mf = model(DATA, 'pm3_wat_s_1')
    with pytest.raises(ValueError, match='converge'):
        mf.mp2_gradient()
    mf.kernel()
    for kw in ({'frozen': -1}, {'frozen': True}, {'nvir': 0}, {'frozen': (0, 0)},
               {'nvir': (2, 1)}, {'tol': np.inf}, {'solver': 'wrong'}, {'max_cg': 10}):
        with pytest.raises(ValueError):
            mf.mp2_gradient(**kw)
    uhf = _mf('am1_nh2_u_2')
    for kw in ({'frozen': (1,)}, {'frozen': (0, 4)}, {'nvir': (3, 4)},
               {'nvir': (1, 0)}, {'nvir': (1, True)}):
        for func in (uhf.mp2, uhf.mp2_gradient):
            with pytest.raises(ValueError):
                func(**kw)
    with pytest.raises(OrbitalResponseError) as err:
        uhf.mp2_gradient(solver='davidson', max_cg=1)
    assert err.value.iterations == 1 and err.value.residual > err.value.threshold
    uhf.mo_energy[1, 0] -= .01
    with pytest.raises(ValueError, match='canonical'):
        uhf.mp2_gradient()
    uhf.mo_occ[0, 1] = .9
    with pytest.raises(ValueError, match='occupations'):
        uhf.mp2_gradient()
    mf.max_memory = .0001
    with pytest.raises(MemoryError, match='doubles'):
        mf.mp2_gradient()
    mf.mol.set_geom_(mf.mol.atom_coords()*1.1, unit='bohr')
    with pytest.raises(ValueError, match='reset'):
        mf.mp2_gradient()


@pytest.mark.parametrize('key', ['pm3_fo_s_2', 'zindo-s_cu2cl2p_u_1',
                                 'znddo-1_cu2cl2_t_1', 'znddo-2_watp_u_1',
                                 'cndo-1_wat_s_1', 'am1_nh2_u_2'])
def test_gpu(key):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    mf = _mf(key)
    options = (dict(frozen=(1, 0), nvir=(1, 2)) if mf.unrestricted
               else dict(frozen=1, nvir=2))
    cpu = mf.mp2_gradient(**options)
    gpu = _mf(key, 'gpu')
    for solver in ('dense', 'davidson'):
        result = gpu.mp2_gradient(solver=solver, **options)
        assert abs(cpu.e_tot-result.e_tot) < 3.e-11
        for prop in ('gradient', 'response_gradient', 'density_correction'):
            np.testing.assert_allclose(getattr(cpu, prop), getattr(result, prop),
                                       atol=3.e-9, rtol=0)


def test_orca_printing_and_energy_window_controls():
    from benchmarks import ndo_mp2_grad as bench
    data = json.loads(bench.ARCHIVE.read_text())
    decks = bench._validate(data)
    failed = [k for k in decks if k.startswith('orig_')]
    assert len(failed) == 39
    for key in failed:
        fixed = key.replace('orig_', 'low_')
        assert decks[fixed].replace('%output Print[P_Loewdin] 0 end\n', '') == decks[key]
        assert 'total' in data[fixed] and 'total' not in data[key]
    for s in ('water', 'nh2'):
        base = data['sp_AM1_'+s]['total']
        assert abs(data['bare_AM1_'+s]['total']-base) < 1.e-10
        assert abs(data['window_AM1_'+s]['total']-base) > .001
    selected = [k for k in decks if k.startswith(('sync_', 'asym_')) and k.endswith('_0')]
    assert len(selected) == 9
    for key in selected:
        mf = bench.model(decks[key]).run()
        kw = dict(frozen=(1, 0) if key.startswith('asym_') else 1,
                  nvir=(1, 2) if mf.unrestricted else 1)
        result = mf.mp2_gradient(**kw)
        ref = data[key]
        assert abs(result.e_corr-(ref['total']-ref['scf'])) < 1.e-8
        _, four = bench.orca_difference(data, key[:-2])
        assert abs(result.gradient[1, 0]-four[0]) < 2.e-7
        assert abs(result.correlation_gradient[1, 0]-four[1]) < 1.e-7


@pytest.mark.parametrize('method', ['CNDO_2', 'ZNDDO_1'])
def test_orca_shift_diagnostic(method):
    from benchmarks import ndo_mp2_grad as bench
    from benchmarks._ndo_mp2_proxy import h2_shift
    data = json.loads(bench.ARCHIVE.read_text())
    decks = bench._validate(data)
    shifts = []
    for tag in ('U1', 'U2'):
        key = f'{tag}_{method}_h2'
        mf = bench.model(decks[key]).run()
        result = mf.mp2_gradient()
        observed = data[key]
        numeric = (data[key+'_1']['total']-data[key+'_-1']['total'])/.0002
        assert abs(result.gradient[1, 2]-numeric) < 2.e-9
        assert abs(result.e_tot-observed['total']) < 1.e-11
        shifts.append([mf._atoms[0].u[0], result.gradient[1, 2], numeric, observed['gradient'][5]])
    du, exact, numeric, printed = np.subtract(shifts[1], shifts[0])
    assert abs(exact) < 1.e-13 and abs(numeric) < 1.e-10
    assert abs(printed) > .31
    assert abs(h2_shift(mf, observed['basis'], du)-printed) < 1.e-10


@pytest.mark.parametrize('key', ['AM1_water', 'INDO_2_nh2', 'ZNDDO_1_h2', 'ZINDO_S_nh2'])
def test_auxiliary_slope_and_conventional_mp2(key):
    from benchmarks import ndo_mp2_grad as bench
    from benchmarks._ndo_mp2_proxy import conventional, proxy
    data = json.loads(bench.ARCHIVE.read_text())
    decks = bench._validate(data)
    mf = bench.model(decks['sp_'+key]).run()
    coord = (1, 2 if key.endswith('_h2') else 0)
    aux = data['aux_'+key]
    printed = aux['gradient'][3+coord[1]]
    _, four = bench.orca_difference(data, 'disp_'+key)
    assert abs(printed-four[0]) > .005
    assert abs(mf.mp2_gradient().gradient[coord]-four[0]) < 2.e-7
    assert abs(proxy(mf, aux['basis'], coord)-printed) < 4.e-7
    if key == 'AM1_water':
        assert abs(proxy(mf, aux['basis'], coord, all_electron=True)-printed) > .9
    kw = dict(frozen=(1, 0), nvir=(1, 2)) if mf.unrestricted else {}
    assert abs(conventional(mf, aux['basis'], **kw)-mf.mp2(**kw).e_tot) < 2.e-12
    if mf.unrestricted:
        # Equal and opposite perturbations isolate the spin density, unlike
        # a physical charge perturbation common to both spins.
        a = np.random.default_rng(308).standard_normal((mf.nao, mf.nao))
        field = (a+a.T)/np.linalg.norm(a+a.T)
        field = np.stack((field, -field))
        step = .0001
        values = [conventional(mf, aux['basis'], **kw, delta_h=step*i*field)
                  for i in (-2, -1, 1, 2)]
        derivative = np.array([1., -8., 8., -1.]) @ values/(12*step)
        rho = mf.make_rdm1()+mf.mp2_gradient(**kw).density_correction
        assert abs(derivative-np.sum(rho*field)) < 1.e-8
