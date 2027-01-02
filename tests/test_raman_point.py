"""Point-solute equilibrium Raman with independent finite-field checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks import raman_point as bench
from electrolites import _raman, _vcd, td_point_potential as point, vibrations as vib


@pytest.mark.parametrize('name', bench.CASES)
def test_independent_nested_dipole_differences(name):
    row = bench.check(name)
    assert row['finite_asymmetry'] < 1.e-6
    assert row['derivative'] < 1.e-5
    assert row['translation'] < 1.e-6


@pytest.mark.parametrize('name', ['rhf', 'uhf', 'pbe0', 'cam'])
def test_static_response_and_cache(name):
    mf = bench.solve(name)
    obj = _raman.reference(mf, ground_state=True)
    field = point._ground_field(obj)
    pcm = obj.with_solvent
    assert pcm is obj._point_model and pcm is not mf.with_solvent
    _raman._fixed_cavity(pcm, np, point=field)
    n = mf.mol.nao
    delta = .001*np.random.default_rng(4018).normal(size=(4, n, n))
    delta += delta.swapaxes(1, 2)
    dm = mf.make_rdm1()+delta[0]
    native = mf.with_solvent.copy()
    e, matrix = native._get_vind(dm)
    value, v = pcm._get_vind(dm)
    assert_allclose(value, e, atol=1.e-12, rtol=0.)
    assert_allclose(v, matrix, atol=1.e-12, rtol=0.)
    assert_allclose(pcm._intermediates['q'], native._intermediates['q'], atol=1.e-12, rtol=0.)
    assert_allclose(field.response(delta), native._B_dot_x(delta), atol=1.e-12, rtol=0.)
    with pytest.raises(NotImplementedError):
        obj.gen_response(hermi=1)


@pytest.mark.parametrize('name', ['rhf', 'uhf', 'pbe', 'tpssh'])
def test_mode_sources_and_original_state(name):
    mf = bench.solve(name)
    pcm = mf.with_solvent
    epoch = mf._point_epoch
    rev = pcm._point_revision
    coeff = mf.mo_coeff.copy()
    cache = pcm._intermediates
    data = {key: cache[key].copy() for key in ('q', 'q_sym', 'v_grids')}
    eq = pcm.equilibrium_solvation
    h = _vcd.nuclear_hessian(mf)
    a = vib.raman(mf, extrapolate=False)
    b = vib.raman(mf, hessian=h, extrapolate=False)
    for key in ('frequency', 'derivative', 'activity', 'depolarization'):
        assert_allclose(a[key], b[key], atol=1.e-7, rtol=1.e-8)
    mf._check_solved()
    assert mf.with_solvent is pcm and mf._point_epoch is epoch and pcm._point_revision is rev
    assert pcm._intermediates is cache and pcm.equilibrium_solvation == eq
    for key, value in data.items():
        assert_array_equal(cache[key], value)
    assert_array_equal(coeff, mf.mo_coeff)
    with pytest.raises(NotImplementedError):
        mf.Gradients()


def test_no_predictor_and_guards():
    mf = bench.solve('rhf')
    r = vib.raman_derivative(mf, extrapolate=False)
    obj = _raman.reference(mf, ground_state=True)
    da, steps, residual = _raman.derivative(obj, .004, False, first_order_guess=False)
    assert_allclose(da, r, atol=1.e-5, rtol=0.)
    assert len(steps) == 13 and residual <= 2.e-11
    with pytest.raises(NotImplementedError, match='ground-state'):
        _raman.reference(mf)
    mf.with_solvent.eps += 1.
    with pytest.raises(ValueError, match='stale point-potential'):
        vib.raman_derivative(mf)


def test_surface_memory_guard():
    mf = bench.solve('rhf')
    mf.max_memory = .001
    with pytest.raises(MemoryError):
        vib.raman_derivative(mf)


@pytest.mark.parametrize('name', ['h2o-rhf-cpcm', 'nh2-uhf-cpcm'])
def test_point_orca_archive(name):
    row = bench.orca(name, native=True)
    assert abs(row['energy']) < 1.e-8
    assert row['derivative'] < 5.e-5
    assert row['frequency'] < .001
    assert max(row['activity'], row['supplied_activity']) < 2.e-4
    assert max(row['depolarization'], row['supplied_depolarization']) < 2.e-6
