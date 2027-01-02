"""Solute Raman derivatives, independent field response and moving PCM."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks import raman_pcm as bench
from electrolites import _raman, _vcd, magnetizability, vibrations as vib


@pytest.mark.parametrize('name', bench.CASES)
def test_displaced_susceptibility(name):
    row = bench.check(name)
    assert row['derivative'] < 1.e-5
    assert row['truncation'] < 2.e-6
    assert row['translation'] < 2.e-6
    assert row['asymmetry'] == 0.


@pytest.mark.parametrize('name', ['COSMO-ri-j', 'IEF-PCM-ri-jk', 'SS(V)PE-direct', 'cam'])
@pytest.mark.parametrize('blocked', [False, True])
def test_forward_and_adjoint_charges(name, blocked):
    mf = bench.solve(name)
    pcm = _raman.reference(mf, ground_state=True).with_solvent
    native = copy(mf.with_solvent)
    native._intermediates = copy(native._intermediates)
    if blocked:
        pcm.mol.max_memory = .001
    _raman._fixed_cavity(pcm, np)
    n = mf.mol.nao
    delta = np.random.default_rng(4143).normal(size=(4, n, n))
    delta = .001*(delta+delta.swapaxes(1, 2))
    dm = mf.make_rdm1()+delta[0]
    energy, v = native._get_vind(dm)
    val, m = pcm._get_vind(dm)
    assert_allclose(energy, val, rtol=0., atol=1.e-12)
    assert_allclose(v, m, rtol=0., atol=1.e-12)
    for key in ('q', 'q_sym', 'v_grids'):
        assert_allclose(pcm._intermediates[key], native._intermediates[key],
                        rtol=0., atol=1.e-12)
    charge = pcm._intermediates
    if pcm.method != 'COSMO':
        assert abs(charge['q']-charge['q_sym']).max() > 1.e-8
    assert_allclose(pcm._B_dot_x(delta), native._B_dot_x(delta), rtol=0., atol=1.e-12)


@pytest.mark.parametrize('name', ['COSMO-ri-j', 'IEF-PCM-ri-jk', 'SS(V)PE-direct', 'tpssh'])
def test_modes_and_state(monkeypatch, name):
    mf = bench.solve(name)
    pcm = mf.with_solvent
    before = pcm._intermediates
    cached = {key: before[key].copy() for key in ('q', 'q_sym', 'v_grids')}
    eq = pcm.equilibrium_solvation
    fit = getattr(mf, 'with_df', None)
    cache = fit._cderi if fit is not None else None
    coeff = mf.mo_coeff.copy()
    _, h = _vcd.response(mf, True, 1.e-10, 80, grid_response=True)

    def forbidden(*args, **kwargs):
        pytest.fail('magnetic fields invoked for a nuclear Hessian')

    monkeypatch.setattr(magnetizability, '_first_order', forbidden)
    native = vib.raman(mf, extrapolate=False)
    ext = vib.raman(mf, hessian=h, extrapolate=False)
    for r in (native, ext):
        assert len(r['cycles']) == 13 and r['residual'] <= 2.e-11
    for key in ('frequency', 'tensor', 'activity', 'depolarization', 'derivative'):
        assert_allclose(native[key], ext[key], atol=1.e-7, rtol=1.e-8)
    assert pcm._intermediates is before and eq == pcm.equilibrium_solvation
    assert_array_equal(coeff, mf.mo_coeff)
    for key, data in cached.items():
        assert_array_equal(data, before[key])
    if fit is not None:
        assert mf.with_df is fit and mf.with_df._cderi is cache


def test_untouched_legacy_guard_and_stale_reference():
    mf = bench.solve('IEF-PCM-direct')
    with pytest.raises(NotImplementedError, match='C-PCM'):
        _raman.reference(mf)
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        vib.raman(mf)
    mf.with_solvent.frozen = False
    mf.with_solvent.eps += 2.
    with pytest.raises(ValueError, match='dielectric'):
        vib.raman_derivative(mf)
