"""Static 3c Raman tensors against independent field, geometry and native controls."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.dft import gen_grid

from benchmarks import composite_3c_raman as bench
from benchmarks import composite_3c_raman_grid as grid
from benchmarks import composite_3c_raman_mode as mode
from benchmarks import composite_3c_raman_orca as orca
from benchmarks.composite_3c_hessian import split_reference
from benchmarks.vibrations import inputs
from electrolites import _moist_raman, composite_3c_raman as raman, vibrations


@pytest.mark.parametrize('key', ['water_hf', 'nh2_hf', 'water_b3lyp'])
def test_vs_twice_differentiated_field_gradients(key):
    pytest.importorskip('pyscf.dispersion')
    mf = bench.solve(key, level=0)
    initial = mf.make_rdm1()
    summary = dict(mf.scf_summary)
    calc = mf.raman(laser_nm=532)
    assert calc['backend'] == 'cpu' and calc['stencil_evaluations'] == 0
    assert calc['correction_stencil_evaluations'] == 12*mf.mol.natm
    assert calc['translation'] < 1.e-9 and calc['beta_symmetry'] < 1.e-9
    assert calc['second_residual'] < 1.e-8 and calc['field_residual'] < 1.e-9
    assert calc['frequency'].shape == calc['stokes'].shape == (3,)
    assert (calc['stokes'] > 0).all() and (calc['depolarization'] <= .75).all()
    assert_allclose(mf.make_rdm1(), initial, rtol=0, atol=0)
    assert mf.converged and mf.scf_summary == summary
    assert_allclose(calc['derivative'], vibrations.raman_derivative(mf), atol=8.e-6, rtol=0)


def test_fitted_hf_spectrum_and_polarizability():
    pytest.importorskip('pyscf.dispersion')
    mf = bench.solve('water_hf').density_fit()
    mf.kernel()
    original = mf.with_df
    result = mf.raman()
    assert result['correction_stencil_evaluations'] == 36
    assert mf.with_df is original and np.all(result['activity'] > 0)
    assert_allclose(result['polarizability'], raman.polarizability(mf), atol=1.e-8, rtol=0)
    assert_allclose(result['derivative'], vibrations.raman_derivative(mf), atol=1.e-5, rtol=0)


def test_fitted_short_range_exchange():
    pytest.importorskip('pyscf.dispersion')
    # Force the two auxiliary approximations apart with a small test basis.
    options = dict(key='water_hse_df', level=0,
                   auxbasis={'default': [[0, [2., 1.]], [0, [.3, 1.]], [1, [.6, 1.]]]})
    mf = bench.solve(**options)
    direct = mf.raman_response()['derivative']
    obj, _, field, _ = raman._field(mf, 1.e-10, 80)
    split = _moist_raman.calculate(obj, field, None, 1.e-10, 80, 2048)['derivative']
    v = np.random.default_rng(43).normal(size=(mf.mol.natm, 3))
    v /= np.linalg.norm(v)
    step = .004
    alpha = []
    for k in (1, -1, 2, -2):
        other = bench.solve(**options, coords=mf.mol.atom_coords()+k*step*v, dm=mf.make_rdm1())
        alpha.append(raman.polarizability(other))
    fd = np.einsum('t,tij->ij', np.array([8, -8, -1, 1])/(12*step), alpha)
    assert_allclose(np.einsum('ax,axij->ij', v, direct), fd, atol=4.e-6, rtol=0)
    assert abs(np.einsum('ax,axij->ij', v, split)-fd).max() > 1.e-4


@pytest.mark.parametrize('key', ['nh2_pbeh', 'agh_hf'])
def test_live_nuclear_stencil_and_independent_beta(key):
    pytest.importorskip('pyscf.dispersion')
    row = bench.measure(key)
    err = bench.errors(row)
    assert row['overlap'] > .999
    assert err['beta'] < 2.e-9 and max(err['large'], err['small']) < 5.e-5


def test_invalid_inputs():
    pytest.importorskip('pyscf.dispersion')
    mf = bench.solve('water_pbeh', level=0)
    with pytest.raises(TypeError, match='3c'):
        raman.raman_response(mf.undo_3c())
    with pytest.raises(ValueError, match='converge'):
        mf.copy().set(converged=False).raman_response()
    with pytest.raises(ValueError, match='noncanonical'):
        mf.copy().set(mo_energy=mf.mo_energy+.02).raman_response()
    with pytest.raises(NotImplementedError, match='integer'):
        mf.copy().set(mo_occ=np.ones_like(mf.mo_occ)).raman_response()
    with pytest.raises(NotImplementedError, match='vacuum'):
        mf.copy().set(with_pressure=True).raman_response()
    with pytest.raises(NotImplementedError, match='small_rho_cutoff'):
        mf.copy().set(small_rho_cutoff=1.e-8).raman_response()
    with pytest.raises(NotImplementedError, match='original hybrid'):
        mf.copy().set(xc='PBE').raman_response()
    with pytest.raises(ValueError, match='positive'):
        mf.raman_response(tol=-1.)
    mf.grids.becke_scheme = gen_grid.stratmann
    mf.kernel()
    with pytest.raises(NotImplementedError, match='partition'):
        mf.raman_response()


def test_archived_static_controls():
    data = json.loads(bench.DATA.read_text())
    gpu = ('water_hf', 'water_b3lyp', 'nh2_pbeh')
    assert set(data) == {k+'_cpu' for k in bench.DEFAULT} | {k+'_gpu' for k in gpu}
    for name, row in data.items():
        assert name.endswith('_'+row['backend']) and row['stencil_evaluations'] == 0
        assert row['field_residual'] < 1.e-9 and row['second_residual'] < 1.e-8
        assert row['overlap'] > .998 and row['translation'] < 1.e-9
        assert row['beta_symmetry'] < 1.e-9
        err = bench.errors(row)
        assert max(err['small'], err['large']) < 3.e-5 and err['beta'] < 1.e-9
    for key in gpu:
        assert_allclose(data[key+'_gpu']['derivative'], data[key+'_cpu']['derivative'],
                        atol=5.e-8, rtol=0.)


def test_agh_grid_sensitivity():
    data = json.loads(grid.DATA.read_text())
    std, rsp = data['standard'], data['response']
    assert std['points'] == rsp['points'] and std['energy'] == rsp['energy']
    assert rsp['input'] == std['input'].replace('IntAcc 6.5', grid.MATCH)
    for name in ('standard', 'response', 'dense', '(100, 434)'):
        row = data[name]
        d = dict(grid.differentiate(row))
        exact = np.array(row['derivative'])[2]
        if name == 'standard':
            assert abs(d[.00025][2, 2]-exact[2, 2]) > .52
            assert abs(d[.00025][2, 2]-d[.0005][2, 2]) < 5.e-6
        elif name == 'response':
            assert abs(d[.00025]-exact).max() < 3.e-5
            assert abs(d[.0005]-exact).max() < 1.2e-4
        elif name == 'dense':
            assert abs(d[.0025]-exact).max() < .002
        else:
            for h in (.00025, .0005):
                assert abs(d[h]-exact).max() < 5.e-5
    assert data['dense']['points'] > data['standard']['points']
    assert abs(data['dense']['activity']-data['standard']['activity']) > 7.
    for level in grid.GRIDS:
        assert data[str(level)]['overlap'] > .998


def test_native_3c_projections():
    data = json.loads(orca.DATA.read_text())
    assert data['version'] == 'ORCA 7.0.0' and data['cases'].keys() == orca.CASES.keys()
    for _, key, text in orca.tasks():
        row = data['cases'][key]
        assert row['input'] == text
        mol, _, mass = inputs(row)
        result = vibrations.raman_modes(mol, orca.native(row), orca.cartesian(row), mass=mass)
        assert_allclose(result['activity'], row['activity'], atol=3.e-6, rtol=0)
        assert_allclose(result['depolarization'], row['depolarization'], atol=6.e-7, rtol=0)


def test_live_native_water():
    pytest.importorskip('pyscf.dispersion')
    row = json.loads(orca.DATA.read_text())['cases']['water_hf']
    mf = bench.solve('water_hf')
    result = mf.raman(orca.native(row), mass=row['mass'])
    assert result['correction_stencil_evaluations'] == 0
    assert_allclose(result['derivative'], orca.cartesian(row), atol=5.e-5, rtol=0)
    assert_allclose(result['activity'], row['activity'], atol=6.e-4, rtol=0)


def test_orca_control_needs_property_completion_markers():
    records = json.loads(mode.DATA.read_text())
    assert records['program'] == 'ORCA 7.0.0'
    rows = records['cases']
    assert len(rows) == 6
    for key, inp in mode.inputs():
        rec = rows[key]
        assert rec['input'] == inp and rec['returncode'] == 0
        assert rec['energy'] == rows[key.split('_')[0]+'_auto']['energy']
        normal = key in ('hf3c_direct', 'minix_auto', 'svp_auto')
        assert rec['mode'].lower() == ('direct' if normal else 'conventional')
        assert rec['normal'] == rec['spectrum'] == normal
        assert rec['ilist4'] == rec['property_error'] == (not normal)


@pytest.mark.parametrize('key', ['water_hse_df', 'nh2_pbeh', 'agh_hf'])
def test_gpu_3c_raman(key):
    pytest.importorskip('pyscf.dispersion')
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    mf = bench.solve(key, gpu=True)
    grids = getattr(mf, 'cphf_grids', None)
    result = mf.raman()
    assert result['backend'] == 'gpu' and isinstance(mf.mo_coeff, cp.ndarray)
    assert getattr(mf, 'cphf_grids', None) is grids
    assert result['translation'] < 1.e-8 and result['beta_symmetry'] < 1.e-8
    assert np.all(np.isfinite(result['activity']))
    cpu = bench.solve(key)
    if key == 'water_hse_df':
        # Match GPU4PySCF's separate full and long-range K fits in the
        # SCF, the two response orders, and the spatial integrals.
        trial, _ = split_reference(cpu)
        obj, _, field, _ = raman._field(trial, 1.e-10, 80)
        ref = _moist_raman.calculate(obj, field, None, 1.e-10, 80, 2048)
        assert abs(float(mf.e_tot)-trial.e_tot) < 1.e-8
    else:
        ref = cpu.raman_response()
    for term in ('derivative', 'hyperpolarizability'):
        assert_allclose(result[term], ref[term], atol=5.e-6, rtol=0)
