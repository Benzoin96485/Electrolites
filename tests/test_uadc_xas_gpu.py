"""Actual CUDA checks against independent Slater-Condon controls."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf.data.nist import HARTREE2EV

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc_xas import (  # noqa: E402
    CH2, CO, determinants, device_results, errors, packed_rows, reference,
)
from electrolites.uadc_gpu import UADC  # noqa: E402
from electrolites.uadc_population import solve  # noqa: E402
from electrolites.uadc_xas import CVSEE  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def nh2():
    return reference()


@pytest.fixture(scope='module')
def sticks(nh2):
    a = CVSEE(nh2, ncvs=1)
    a.kernel(nroots=4)
    return a


@pytest.mark.parametrize('corr,double', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('core,frozen', [
    (([0], [0]), ((), ())), (([1], [1]), ([0], [0, 6])), (([0, 2], [0, 1]), ((), ())),
])
def test_projected_operator_and_densities(nh2, core, frozen, corr, double):
    options = dict(frozen=frozen, correlate_core=corr, include_double_core=double)
    expected = determinants(nh2, core, **options)
    a = CVSEE(nh2, core_orbitals=core, **options)
    a.kernel(nroots=4)
    rows = packed_rows(nh2, core, frozen, double)
    assert_array_equal(a.configuration_indices, rows)
    assert len(rows) == len(expected.matrix)
    assert_allclose(a.U[rows].T @ a.U[rows], np.eye(4), atol=1.e-11)
    excluded = np.setdiff1d(np.arange(len(a.U)), rows)
    assert not a.U[excluded].any()
    assert np.max(a.residual) < 1.e-10
    actual = device_results(a)
    delta = errors(expected, actual)
    assert max(delta.values()) < 1.e-9, delta
    w = a.single_weights()
    assert tuple(x.shape for x in w) == tuple((len(c), 4) for c in core)
    singles = a._nocc[0]*a._nvir[0] + a._nocc[1]*a._nvir[1]
    assert_allclose(sum(x.sum(axis=0) for x in w), (a.U[:singles]**2).sum(axis=0))
    state, = solve(a)
    assert state.method == 'CVS-EE-UADC(2)' and state.f == a.P[0]
    assert state.dyson is None and state.pole_strength is None
    assert_allclose(state.delta_occupations, 0., atol=1.e-10)
    assert_allclose(state.difference.get(), expected.difference[:, 0], atol=1.e-9)
    assert_allclose(state.dm_0k.get(), actual.transition[:, 0], atol=1.e-11)
    assert isinstance(state.nto().hole, cp.ndarray)
    assert isinstance(state.ndo().coefficients, cp.ndarray)


def test_spectrum_and_direction(sticks):
    a = sticks
    f = a.oscillator_strengths()
    assert_allclose(f, a.P)
    axis = np.eye(3)
    cart = np.array([a.oscillator_strengths(polarization=x) for x in axis])
    assert_allclose(cart, 2.*a.E*a.transition_dipole().T**2, atol=1.e-12)
    assert_allclose(cart.mean(axis=0), f, atol=1.e-12)
    assert_allclose(a.oscillator_strengths(polarization=[0, 0, -1.e200]), cart[2])
    ev = a.E*HARTREE2EV
    width = .3
    grid = np.linspace(ev.min()-100, ev.max()+100, 50001)
    lines = a.spectrum(grid, width)
    assert_allclose(np.trapezoid(lines, grid), f.sum(), rtol=1.e-3)
    assert_allclose(lines, np.mean([a.spectrum(grid, width, polarization=d)
                                    for d in axis], axis=0), atol=1.e-12)
    for direction in ([1], [0, 0, 0], [np.nan, 1., 0], [1j, 0., 1.], [True]*3):
        with pytest.raises(ValueError, match='polarization'):
            a.spectrum(grid, width, polarization=direction)
    for points, w in (([], .1), ([[1]], .1), ([np.inf], .2), ([1], 0), ([1], np.nan)):
        with pytest.raises(ValueError):
            a.spectrum(points, w)
    with pytest.raises(ValueError, match='Dyson'):
        a.compute_dyson_mo()


def test_complete_space_limit_and_spin_reversal(nh2, sticks):
    ordinary = UADC(nh2, method_type='ee', compute_properties=True)
    ordinary.kernel(nroots=4)
    a = CVSEE(nh2, core_orbitals=(list(range(5)), list(range(4))),
              correlate_core=True, include_double_core=True)
    a.kernel(nroots=4)
    assert_array_equal(a.configuration_indices, np.arange(len(ordinary.U)))
    assert max(errors(device_results(ordinary), device_results(a)).values()) < 1.e-9

    flipped = copy(nh2)
    flipped.mol = nh2.mol.copy()
    flipped.mol.spin *= -1
    flipped.mo_coeff = nh2.mo_coeff[::-1].copy()
    flipped.mo_coeff[:, :, 1::2] *= -1
    flipped.mo_energy = nh2.mo_energy[::-1].copy()
    flipped.mo_occ = nh2.mo_occ[::-1].copy()
    a = CVSEE(flipped, ncvs=1)
    a.kernel(nroots=4)
    obs = device_results(a)
    obs.transition, obs.difference = obs.transition[::-1], obs.difference[::-1]
    assert max(errors(device_results(sticks), obs).values()) < 1.e-9


def test_triplet_and_dark_degenerate_pair():
    mf = reference(CH2, 2)
    a = CVSEE(mf, ncvs=1)
    a.kernel(nroots=4)
    assert max(errors(determinants(mf, a.core_orbitals), device_results(a)).values()) < 1.e-9
    b = CVSEE(reference(CO, 0), ncvs=2)
    b.kernel(nroots=5)
    assert_allclose(b.E[::2][:2], b.E[1::2], atol=1.e-8, rtol=0.)
    with pytest.raises(ValueError, match='degenerate'):
        solve(b, indices=(0,))
    dark, bright = solve(b, indices=(0, 1, 2, 3), group_degenerate=True)
    assert dark.f < 1.e-9 and dark.dm_0k is None
    assert bright.f == pytest.approx(b.P[2:4].sum()) and bright.f > .1
    with pytest.raises(ValueError, match='isolated'):
        bright.nto()
    assert_allclose(bright.delta_occupations, 0., atol=1.e-9)


def test_properties_and_restarts(nh2, sticks):
    a = CVSEE(nh2, ncvs=1, compute_properties=False)
    e, u, p, x = a.kernel(nroots=4, guess=sticks.U)
    assert p is None and x is None
    assert_allclose(e, sticks.E, atol=1.e-11)
    with pytest.raises(ValueError, match='compute_properties'):
        a.spectrum([400.], .1)
    a.compute_properties = True
    a.approx_trans_moments = True
    e, _, f, _ = a.kernel(nroots=4, guess=u.T)
    assert_allclose(e, sticks.E, atol=1.e-11)
    assert np.isfinite(f).all()
    with pytest.raises(ValueError, match='approx_trans_moments'):
        solve(a)
    bad = np.zeros(len(a.U))
    bad[3] = 1.
    with pytest.raises(ValueError, match='independent'):
        a.kernel(guess=bad)
    with pytest.raises(RuntimeError, match='kernel'):
        a.transition_dipole()


def test_iterative_core_solve():
    a = CVSEE(reference(basis='cc-pvdz'), ncvs=1)
    a.tol_residual = 1.e-9
    a.kernel(nroots=4)
    assert len(a.configuration_indices) == 3953
    assert a.conv.all() and a.residual.max() < 1.e-9
    # Independent adcc 0.17.0 control for a projected block above the dense limit.
    assert_allclose(a.E, [14.61641369, 14.94464568, 14.98181581, 15.00389914],
                    atol=2.e-7, rtol=0.)
    assert_allclose(a.P, [.04445189, .00148849, .00682096, .00733932], atol=2.e-7, rtol=0.)


def test_all_core_zero_correlation():
    # With no other occupied orbitals, the default reduces to the two
    # spin-conserving CIS singles. Exercise empty same-spin pair blocks.
    mf = reference('H 0 0 0; H 0 0 .74', 0)
    a = CVSEE(mf, ncvs=1)
    a.kernel(nroots=2)
    assert_array_equal(a.configuration_indices, [0, 1])
    assert a.e_corr == 0.
    assert a.P[0] < 1.e-11 and a.P[1] > .1
    expected = determinants(mf, a.core_orbitals, nroots=2)
    assert max(errors(expected, device_results(a)).values()) < 1.e-10
