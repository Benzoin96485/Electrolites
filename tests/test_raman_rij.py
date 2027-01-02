"""RI-J Raman, moving grids and the distinct one-electron solvers."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks import raman_rij as bench
from electrolites import _vcd, vibrations as vib


@pytest.mark.parametrize('name', bench.CASES)
def test_displaced(name):
    data = bench.check(name, diagnostic=name in ('pbe0', 'cam', 'tpssh'))
    if 'fixed_grid' in data:
        assert data['fixed_grid'] < 1.e-7
    assert data['alpha'] < 1.e-5
    assert data['hessian'] < 1.e-7
    assert data['energy'] < 2.e-6


@pytest.mark.parametrize('name', ['water', 'nh2-pcm', 'pbe', 'cam', 'core', 'uhf1'])
def test_native_modes(name):
    mf = bench.solve(name)
    mo = mf.mo_coeff.copy()
    fit = mf.with_df
    cache = fit._cderi
    h = _vcd.nuclear_hessian(mf)
    ref = vib.raman(mf, hessian=h, extrapolate=False)
    native = vib.raman(mf, extrapolate=False)
    for key in ('frequency', 'derivative', 'activity', 'depolarization'):
        assert_allclose(native[key], ref[key], rtol=1.e-8, atol=1.e-7)
    assert mf.with_df is fit and fit._cderi is cache
    assert_array_equal(mo, mf.mo_coeff)


def test_single_solver_contrast():
    # Bare HF1e diagonalizes the same core with either DF wrapper. Ordinary
    # iterative UHF with RI-J converges a different, density-dependent Fock.
    core = [vib.raman_derivative(bench.solve('core', only=only), step=.002)
            for only in (True, False, None)]
    uhf = vib.raman_derivative(bench.solve('uhf1'), step=.002)
    assert_allclose(core[0], core[1], atol=2.e-8, rtol=0.)
    assert_allclose(core[0], core[2], atol=2.e-8, rtol=0.)
    assert np.max(abs(core[0]-uhf)) > 1.e-4


def test_core_does_not_solve_solvent():
    mf = bench.solve('core')
    wrapped = mf.PCM()
    wrapped.converged = True
    with pytest.raises(NotImplementedError, match='iterative UHF'):
        vib.raman_derivative(wrapped)
