"""Device fits and moving-projector contractions for the isolated roots."""
import numpy as np
import pytest

from benchmarks.cas_srdft_roots import CASES, solve
from benchmarks.cas_srdft_roots_df import coarse_fit, native
from electrolites.cas_srdft_response import response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no CUDA device', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA driver', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', ['ion-df', 'soft-df', 'coarse'])
def test_device_contraction_of_reference_fit(case):
    opts = dict(CASES['lih-df'], configure=coarse_fit) if case == 'coarse' else CASES[case]
    sr = solve(**opts)
    for kind in ('ss', 'linearized'):
        a, b = [response(sr, 1, kind=kind, device=d) for d in ('cpu', 'gpu')]
        assert isinstance(b._fit.gamma, cp.ndarray)
        assert isinstance(b._fit_lr.lam, cp.ndarray)
        ap, bp = a.df_terms([1]), b.df_terms([1])
        for key in ('full', 'long_range'):
            assert a.diagnostics[key]['auxiliary_rank'] == b.diagnostics[key]['auxiliary_rank']
            for item in ('primary', 'auxiliary', 'metric'):
                np.testing.assert_allclose(ap[key][item], bp[key][item], rtol=0., atol=1.e-8)
        np.testing.assert_allclose(a.gradient(), b.gradient(), rtol=0., atol=1.e-8)
        np.testing.assert_allclose(a.dipole(), b.dipole(), rtol=0., atol=1.e-8)


def test_native_gpu_df_reoptimization(monkeypatch):
    from electrolites.dfmp2_grad import _AO3c
    seen = set()
    original = _AO3c.grad

    def checked(kit, c1, c2, g, v):
        assert all(isinstance(t, cp.ndarray) for t in (c1, c2, g, v))
        seen.add(float(kit.mol.omega))
        return original(kit, c1, c2, g, v)

    monkeypatch.setattr(_AO3c, 'grad', checked)
    states, sums, geo, field, minimum = native()
    assert minimum > .999
    assert abs(sums[1]).max() < 1.e-8
    assert abs(geo[:, -1]).max() < 2.e-7
    assert abs(field[-1]).max() < 2.e-6
    for mode in states:
        r = mode[1]
        assert r.diagnostics['device'] == 'gpu'
        assert r.diagnostics['long_range']['auxiliary_rank'] < r.diagnostics['long_range']['auxiliary_size']
        parts = r.df_terms([1])
        seen.clear()
        for name, obj, mu in [('full', r._fit, 0.), ('long_range', r._fit_lr, r.mu)]:
            with r.mol.with_range_coulomb(mu):
                actual = cp.asnumpy(obj.terms(r.mol, [1])['total'])
            expected = sum(parts[name].values())
            np.testing.assert_allclose(actual, expected, rtol=0., atol=2.e-9)
        assert seen == {0., .4}
