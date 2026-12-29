"""GPU UADC population checks against independent host contractions."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc import reference  # noqa: E402
from benchmarks.uadc_population import comparison, control  # noqa: E402
from electrolites.uadc_cvs import CVSIP  # noqa: E402
from electrolites.uadc_gpu import UADC  # noqa: E402
from electrolites.uadc_population import solve  # noqa: E402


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


@pytest.mark.parametrize('kind', ['ee', 'ip', 'ea', 'cvs'])
def test_device_and_host(nh2, kind, monkeypatch):
    frozen = ([0], [0, 1, 6]) if kind != 'cvs' else None
    ref = control(nh2, kind, frozen)
    adc = (CVSIP(nh2, ncvs=1) if kind == 'cvs' else
           UADC(nh2, frozen=frozen, method_type=kind, compute_properties=True))
    adc.kernel(nroots=3)
    before = adc._adc_es.U.copy()

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host density path')

    monkeypatch.setattr(adc, 'make_rdm1', forbidden)
    monkeypatch.setattr(adc, 'make_ref_rdm1', forbidden)
    states = solve(adc, indices=(1, 0))
    assert [s.index for s in states] == [1, 0]
    assert bool(cp.array_equal(before, adc._adc_es.U))
    for state in states:
        assert isinstance(state.excited, cp.ndarray)
        assert isinstance(state.ground, cp.ndarray)
        assert isinstance(state.ndo().coefficients, cp.ndarray)
        if kind == 'ee':
            assert isinstance(state.nto().hole, cp.ndarray)
            assert isinstance(state.dm_0k, cp.ndarray)
        else:
            assert isinstance(state.dyson, cp.ndarray)
            assert isinstance(state.dyson_density, cp.ndarray)
        errors = comparison(ref, state)
        assert max(errors.values()) < 1.e-8, errors


def test_hirshfeld_cvs_with_frozen_orbitals(nh2):
    adc = CVSIP(nh2, core_orbitals=([1], [1]), frozen=([0], [0, 6]))
    adc.kernel(nroots=2)
    state, = solve(adc)
    assert_allclose(state.ground.get(), adc.make_ref_rdm1(ao_repr=True), atol=1.e-11)
    assert_allclose(state.excited.get(), np.array(adc.make_rdm1(ao_repr=True))[:, 0],
                    atol=1.e-11)
    settings = dict(methods='hirshfeld', spin_resolved=True, level=1, block_size=2048)
    actual = state.analyze(**settings)['hirshfeld']
    expected = state.to_cpu().analyze(**settings)['hirshfeld']
    for k, v in expected.items():
        if k == 'proatoms':
            assert actual[k] == v
        else:
            assert_allclose(actual[k], v, atol=1.e-8, rtol=0.)
    assert_allclose(actual['delta_charges'], actual['detachment']-actual['attachment'],
                    atol=1.e-10, rtol=0.)
    assert_allclose(actual['dyson'].sum(), state.pole_strength, atol=1.e-4, rtol=0.)


def test_invert_spin_and_signs(nh2):
    flipped = copy(nh2)
    flipped.mol = nh2.mol.copy()
    flipped.mol.spin *= -1
    flipped.mo_coeff = nh2.mo_coeff[::-1].copy()
    flipped.mo_coeff[:, :, 1::2] *= -1
    flipped.mo_energy = nh2.mo_energy[::-1].copy()
    flipped.mo_occ = nh2.mo_occ[::-1].copy()
    tables = []
    for mf in (nh2, flipped):
        adc = UADC(mf, method_type='ip', compute_properties=True)
        adc.kernel(nroots=3)
        state, = solve(adc)
        tables.append(state.analyze(spin_resolved=True)['lowdin'])
    for key, original in tables[0].items():
        sign = -1 if 'spin' in key else 1
        assert_allclose(tables[1][key], sign*original, atol=1.e-10, rtol=0.)


def test_charged_and_dark_ee():
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)).run().to_uhf()
    ip = CVSIP(mf, ncvs=1)
    ip.kernel(nroots=3)
    with pytest.raises(ValueError, match='degenerate'):
        solve(ip, (0,))
    pair, = solve(ip, (0, 1), group_degenerate=True)
    assert_allclose(pair.delta_occupations, [-.5, -.5], atol=1.e-11)
    result = pair.analyze()
    assert_allclose(result['lowdin']['dyson'].sum(), ip.P[:2].sum(), atol=1.e-11)
    assert_allclose(result['lowdin']['delta_charges'].sum(), 1., atol=1.e-11)
    ee = UADC(mf, method_type='ee', compute_properties=True)
    ee.kernel(nroots=2)
    dark, = solve(ee, (0,))
    assert abs(dark.f) < 1.e-12
    assert float(cp.linalg.norm(dark.nto().singular_values)) < 1.e-10
    assert float(cp.linalg.norm(dark.nto(spin_resolved=True).singular_values)) > .5


def test_reject_incomplete_or_stale(nh2):
    for options in (dict(), dict(compute_properties=True, approx_trans_moments=True)):
        adc = UADC(nh2, method_type='ip', **options)
        adc.kernel(nroots=2)
        with pytest.raises(ValueError, match='compute_properties'):
            solve(adc)
    adc = CVSIP(nh2, ncvs=1)
    adc.kernel(nroots=2)
    adc.conv[0] = False
    with pytest.raises(RuntimeError, match='converge'):
        solve(adc)
    adc.conv[0] = True
    adc._adc_es.residual[0] = 1.
    with pytest.raises(RuntimeError, match='residual'):
        solve(adc)
    adc.method_type = 'ee'
    with pytest.raises(NotImplementedError):
        solve(adc)
