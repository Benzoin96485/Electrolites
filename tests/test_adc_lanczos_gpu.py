"""Exercise the actual device Krylov path and its physical-space projections."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_ee as controls
from benchmarks import adc_df, radc_cvs, radc_grad, radc_triplet, radc_triplet_cvs, uadc_grad
from electrolites import _adc_lanczos, _adc_symmetric, adc_ee

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture
def device_only(monkeypatch):
    solve = _adc_lanczos.solve
    reports = []

    def checked(adc, sigma, diag, nroots, guess, controls, xp):
        assert xp is cp and isinstance(diag, cp.ndarray)

        def action(v):
            assert isinstance(v, cp.ndarray)
            image = sigma(v)
            assert isinstance(image, cp.ndarray)
            return image

        out = solve(adc, action, diag, nroots, guess, controls, xp)
        assert all(isinstance(x, cp.ndarray) for x in out)
        reports.append(adc.lanczos_info)
        return out

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected dense or Davidson dispatch')

    monkeypatch.setattr(_adc_lanczos, 'solve', checked)
    monkeypatch.setattr(_adc_symmetric, 'dense_block', forbidden)
    monkeypatch.setattr(_adc_symmetric, '_seeds', forbidden)
    yield reports
    assert reports and all(info['backend'] == 'gpu' for info in reports)


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_determinants(mode, fit, device_only):
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 1), ())
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
    row = controls.check(mf, 4, frozen, fit=fit, triplet=mode == 'triplet', gpu=True,
                         solver='lanczos')
    assert row['energy'] < 1.e-9 and row['transition'] < 1.e-8


@pytest.mark.parametrize('triplet', [False, True])
@pytest.mark.parametrize('both', [False, True])
def test_cvs(triplet, both, device_only):
    mf = radc_triplet.reference()
    opts = dict(nroots=2, triplet=triplet, core_orbitals=(1, 3), frozen=(0, 6),
                correlate_core=not both, include_double_core=both,
                auxbasis='cc-pvdz-ri' if both else None)
    # Project explicit spin determinants independently of the device metric.
    if triplet:
        exact = radc_triplet_cvs.exact(mf, (1, 3), frozen=(0, 6), fit=both,
                                       correlate_core=not both, include_double_core=both)
    else:
        eri = adc_df.ao_fit(mf.mol) if both else None
        exact = radc_cvs.independent(mf, 'ee', (1, 3), (0, 6), correlate_core=not both,
                                     include_double_core=both, nroots=2, eri=eri)
    result = adc_ee.solve(mf, gpu=True, solver='lanczos', **opts)
    assert result.rank_check['complete'] and result.rank_check['counts']['backend'] == 'gpu'
    assert_allclose(result.E, exact.energy[:2], atol=1.e-9, rtol=0.)
    ref = exact.f if triplet else exact.strength
    assert_allclose(result.P, ref[:2], atol=1.e-8, rtol=0.)


def test_restarted_pair(device_only):
    mf = radc_triplet.reference('lih')
    solve = adc_ee.Lanczos(max_space=34)
    a = adc_ee.solve(mf, 2, gpu=True, solver=solve)
    assert a.window_sizes == (2, 3) and len(a.E) == 3
    assert all(x['restarts'] and x['max_space'] == 34 for x in a.lanczos_history)
    np.testing.assert_array_equal(a.rank_check['observed'][-1], [1, 3])
    assert_allclose(a.E[1], a.E[2], atol=1.e-10, rtol=0.)
    with pytest.raises(MemoryError, match='Lanczos workspace'):
        adc_ee.solve(mf, 2, gpu=True, solver=adc_ee.Lanczos(max_memory=.001))
