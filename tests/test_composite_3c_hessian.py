"""Moving KS-3c Hessians, response diagnostics and independent IR controls."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, lib
from pyscf.dft import gen_grid

from benchmarks import composite_3c_hessian as bench
from benchmarks import composite_3c_hessian_orca as native
from electrolites import _draco_response, composite_3c_hessian as hess
from electrolites.composite_3c import composite
from electrolites.vibrations import ir_modes


def _hydrogen(*, partition=gen_grid.original_becke, fit=False):
    pytest.importorskip('pyscf.dispersion')
    mol = gto.M(atom='H 0 0 0; H .2 .1 .77', verbose=0)
    mf = composite(mol, 'B3LYP-3c', density_fit=fit)
    mf.grids.level, mf.grids.becke_scheme = 0, partition
    mf.small_rho_cutoff = 0.
    return mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)


def test_3c_response_and_gradient_stencil():
    mf = _hydrogen()
    ref = mf.make_rdm1()
    original = mf.mol, mf.grids, mf.grids.coords, mf.grids.weights, mf._numint
    analytic = hess.vibrational(mf)
    numerical = hess.analyze(mf, method='gradient')
    assert analytic['response_residual'] < 1.e-9 and analytic['stencil_evaluations'] == 0
    assert numerical['stencil_evaluations'] == 24 and numerical['minimum_overlap'] > .999
    assert_allclose(analytic['hessian'], numerical['hessian'], atol=2.e-7, rtol=0.)
    assert_allclose(analytic['dipole_derivative'], numerical['dipole_derivative'], atol=5.e-7, rtol=0.)
    assert analytic['modes']['frequency'].shape == (1,)
    assert analytic['modes']['ir_intensity'][0] < 1.e-12
    assert (mf.mol, mf.grids, mf.grids.coords, mf.grids.weights, mf._numint) == original
    assert_allclose(mf.make_rdm1(), ref, atol=0., rtol=0.)
    assert mf.converged and mf.grids.mol is mf.mol


def test_moving_wrapper_subset_and_original_driver():
    mf = _hydrogen(fit=True)
    driver = mf.Hessian()
    assert not driver.grid_response
    fixed = driver.kernel()
    assert driver.response_residual is None
    moving = driver.set(grid_response=True).hess()
    apt = driver.dipole_derivative
    assert driver.response_residual < driver.response_tol
    assert abs(moving.sum(axis=0)).max() < 1.e-8
    assert abs(fixed-moving).max() > 1.e-4
    assert_allclose(moving[1:, 1:], driver.kernel(atmlst=[1]), atol=1.e-9, rtol=0.)
    assert_allclose(driver.dipole_derivative, apt[1:], atol=1.e-9, rtol=0.)
    # A request for a subset never truncates the underlying CPKS equations.
    assert_allclose(driver.set(grid_response=False).kernel(), fixed, atol=1.e-9, rtol=0.)
    assert driver.response_residual is None and driver.dipole_derivative is None
    assert not mf.undo_3c().Hessian().grid_response
    driver.grid_response = True
    for atoms in ([2], [0, 0], [], [-1]):
        with pytest.raises(ValueError, match='atmlst'):
            driver.kernel(atmlst=atoms)
    with pytest.raises(ValueError, match='SCF orbitals'):
        driver.kernel(mo_energy=mf.mo_energy+.01)
    with pytest.raises(ValueError, match='auxiliary'):
        driver.set(auxbasis_response=0).kernel()
    with pytest.raises(ValueError, match='SCF grid'):
        driver.set(auxbasis_response=2, grids=mf.grids.copy()).kernel()


@pytest.mark.parametrize('key', ['water_b3lyp', 'nh2_pbeh', 'csf_hse'])
def test_live_displaced_gradients_and_dipoles(key):
    pytest.importorskip('pyscf.dispersion')
    case = bench.CASES[key]
    mf = bench.solve(*case)
    result = hess.analyze(mf, level_shift=.1)
    assert result['translation'] < 5.e-8 and result['dipole_translation'] < 5.e-8
    assert result['response_residual'] < 1.e-9
    v = np.random.default_rng(12).normal(size=(mf.mol.natm, 3))
    v /= np.linalg.norm(v)
    xyz, dm = mf.mol.atom_coords(), mf.make_rdm1()
    grad, energy, dipole = [], [], []
    step = .002
    for k in (1, -1, 2, -2):
        other = bench.solve(*case, coords=xyz+step*k*v, dm=dm)
        grad.append(other.nuc_grad_method().set(grid_response=True).kernel())
        energy.append(other.e_tot-mf.e_tot)
        dipole.append(other.dip_moment(unit='AU', verbose=0))
    coeff = np.array([8., -8., -1., 1.])/(12*step)
    hv = bench.project(result['hessian'], v)
    assert_allclose(hv, np.einsum('k,kax->ax', coeff, grad), atol=2.e-6, rtol=0.)
    assert_allclose((hv*v).sum(), np.dot([16, 16, -1, -1], energy)/(12*step**2),
                    atol=2.e-6, rtol=0.)
    assert_allclose(np.einsum('ax,axy->y', v, result['dipole_derivative']), coeff@dipole,
                    atol=6.e-6, rtol=0.)


def test_explicit_stratmann_fallback():
    mf = _hydrogen(partition=gen_grid.stratmann)
    with pytest.raises(NotImplementedError, match="method='gradient'"):
        hess.kernel(mf)
    result = hess.analyze(mf, method='gradient', order=2, step=.001)
    assert result['stencil_evaluations'] == 12 and result['response_residual'] is None
    assert result['translation'] < 1.e-7 and result['minimum_overlap'] > .999


def test_stale_states_and_failed_stencils(monkeypatch):
    mf = _hydrogen()
    with pytest.raises(TypeError, match='3c'):
        hess.analyze(mf.undo_3c())
    with pytest.raises(ValueError, match='converge'):
        hess.analyze(mf.copy().set(converged=False))
    with pytest.raises(ValueError, match='noncanonical'):
        hess.analyze(mf.copy().set(mo_energy=mf.mo_energy+.1))
    with pytest.raises(NotImplementedError, match='integer'):
        hess.analyze(mf.copy().set(mo_occ=np.ones_like(mf.mo_occ)))
    with pytest.raises(NotImplementedError, match='small_rho_cutoff'):
        hess.analyze(mf.copy().set(small_rho_cutoff=1.e-8))
    with pytest.raises(NotImplementedError, match='vacuum'):
        hess.analyze(mf.copy().set(with_solvent=True))
    with pytest.raises(ValueError, match='vacuum'):
        _draco_response.coupled(mf, None, 1.e-8, 50, 0., inner=mf.copy().Hessian())
    for bad in (dict(method='auto'), dict(response_tol=0.), dict(step=-1.), dict(order=3)):
        with pytest.raises(ValueError):
            hess.analyze(mf, **bad)
    initial = mf.make_rdm1()
    with lib.temporary_env(mf, max_cycle=0), pytest.raises(RuntimeError, match='displaced SCF'):
        hess.analyze(mf, method='gradient')
    switched = mf.copy()
    switched.mo_coeff = mf.mo_coeff[:, ::-1]
    monkeypatch.setattr(hess.eq, 'displace', lambda *args: switched)
    with pytest.raises(RuntimeError, match='occupied space changed'):
        hess.analyze(mf, method='gradient')
    assert_allclose(mf.make_rdm1(), initial, atol=0., rtol=0.)


def test_reduced_auxiliary_basis_short_range_fit():
    pytest.importorskip('pyscf.dispersion')
    control = bench.fit_control(small=True)
    assert control['short']['gradient'] < 1.e-6
    assert control['short']['dipole'] < 2.e-6


def test_moving_and_fixed_grid_archive():
    data = json.loads(bench.DATA.read_text())
    assert data['level'] == 1 and set(data['rows']) == set(bench.CASES)
    for key, item in data['rows'].items():
        assert tuple(item['case']) == bench.CASES[key]
        assert item['response'] < 1.e-9 and item['translation'] < 1.e-8
        assert item['dipole_translation'] < 1.e-10 and item['moving']['overlap'] > .999
        errors = list(bench.errors(item))
        assert [r['step'] for r in errors] == [.002, .001]
        for r in errors:
            assert r['gradient'] < 1.e-6 and r['energy'] < 2.e-6 and r['dipole'] < 4.e-6
            assert r['fixed'] > 1.e-4
            if key in bench.FROZEN:
                assert r['frozen'] < .002*r['fixed']
        if 'gpu' in item:
            gpu = item['gpu']
            if key.endswith('hse_df'):
                assert abs(gpu['energy']-gpu['offset']) < 1.e-9
                gpu = gpu['matched']
            assert abs(gpu['energy']) < 5.e-9
            assert gpu['hessian'] < 2.e-8 and gpu['dipole'] < 1.e-7


def test_native_hessians_and_gradient_checks():
    rows = json.loads(native.DATA.read_text())['rows']
    assert set(rows) == set(native.METHODS)
    for key, tag, inp in native.tasks():
        row = rows[key]
        if tag != 'freq':
            assert tag in row['scans']
            continue
        assert row['input'] == inp
        h = native.native(row)
        assert max(r['gradient'] for r in native.checks(row, h)) < 4.e-6
        assert abs(h.sum(axis=0)).max() < 7.e-7
        precision = native.precision(row)
        assert precision['remainder_span'] < 1.e-12
        for delta in precision['differences']:
            assert abs(delta['smooth']) < min(abs(delta['raw']), 6.e-6)
        if key == 'agh':
            assert precision['differences'][1]['raw'] < -1.e-4
        mol = gto.M(atom=list(zip(row['atoms'], row['bohr'])), spin=bench.MOLECULES[key][1],
                    unit='Bohr', basis={'default': [[0, [1., 1.]]]}, verbose=0)
        mode = ir_modes(mol, h, np.array(row['dipole']).reshape(-1, 3, 3), mass=row['mass'])
        n = len(mode['frequency'])
        assert n == (1 if key == 'agh' else 3)
        assert_allclose(mode['frequency'], row['frequency'][-n:], atol=.002, rtol=0.)
        assert_allclose(mode['ir_intensity'], row['intensity'][-n:], atol=2.e-4, rtol=0.)


def test_gpu_stencil():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    mf = _hydrogen().to_gpu().run()
    ref = hess.analyze(mf)
    probe = hess.analyze(mf, method='gradient', step=.001, order=2)
    assert probe['minimum_overlap'] > .999
    assert_allclose(ref['hessian'], probe['hessian'], atol=4.e-6, rtol=0.)
    assert_allclose(ref['dipole_derivative'], probe['dipole_derivative'], atol=4.e-6, rtol=0.)


@pytest.mark.parametrize('key', ['water_hse_df', 'nh2_pbeh', 'sbh2_b3lyp'])
def test_gpu_moving_3c(key):
    pytest.importorskip('pyscf.dispersion')
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    case = bench.CASES[key]
    mf = bench.solve(*case, gpu=True)
    grids = mf.cphf_grids
    host = bench.solve(*case)
    driver = mf.Hessian().set(grid_response=True)
    out = driver.kernel()
    assert mf.cphf_grids is grids and driver.response_residual < 1.e-9
    if key == 'water_hse_df':
        # On GPU the reference independently fits K(0) and K(+omega).
        cpu = bench.separate_fits(host)
        assert abs(mf.e_tot-host.e_tot-cpu['offset']) < 1.e-9
        assert_allclose(driver.dipole_derivative, cpu['dipole'], atol=2.e-7, rtol=0.)
    else:
        cpu = hess.analyze(host)
        assert_allclose(driver.dipole_derivative, cpu['dipole_derivative'], atol=2.e-7, rtol=0.)
    assert_allclose(out, cpu['hessian'], atol=2.e-7, rtol=0.)
    assert isinstance(mf.mo_coeff, cp.ndarray)
