"""Inspect packed-factor, quadrature and nuclear response work on CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import ct_mcpdft_df as bench
from electrolites import _ct_fit, ct_mcpdft
from electrolites.ct_mcpdft_grad import response

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('CUDA device required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name,model,state,cutoff', [
    ('sa', 'pbe', 1, None), ('unequal', 'pbe0', 1, .01),
    ('beh', 'ex', 0, None), ('triplet', 'sf', 0, None), ('h4', 'lda', 0, None),
])
def test_fitted_energy_and_response(name, model, state, cutoff, monkeypatch):
    mc = bench.reference(**bench.CASES[name], auxbasis='weigend', metric_cutoff=cutoff)
    kw = dict(bench.MODELS[model], state=state, grids=bench.mesh(mc.mol, 1, build=True),
              density_fit=mc.with_df)
    e = ct_mcpdft.energy(mc, **kw)
    cpu = response(mc, **kw)
    factors, ao = _ct_fit._factors, ct_mcpdft._ao
    events = set()

    def blocks(fit, c, xp):
        for b in factors(fit, c, xp):
            assert isinstance(b, cp.ndarray)
            events.add('factors')
            yield b

    def values(*args):
        v = ao(*args)
        assert isinstance(v, cp.ndarray)
        events.add('ao')
        return v

    monkeypatch.setattr(_ct_fit, '_factors', blocks)
    monkeypatch.setattr(ct_mcpdft, '_ao', values)
    device = ct_mcpdft.energy(mc, **kw, device='gpu')
    assert events == {'factors', 'ao'}
    gpu = response(mc, **kw, device='gpu')
    for v in (gpu.one, gpu.two, gpu.overlap, gpu._fit.gamma, gpu._fit.lam,
              gpu.grid_basis, gpu.grid_motion, gpu.grid_weight):
        assert isinstance(v, cp.ndarray)
    for key in device:
        assert abs(e[key] - device[key]) < 1.e-9
    assert abs(gpu.e_tot - device['e_tot']) < 1.e-9
    assert_allclose(cpu.gradient(), gpu.gradient(), atol=1.e-9, rtol=0.)
    assert_allclose(cpu.dipole(), gpu.dipole(), atol=1.e-9, rtol=0.)
    for key, v in gpu.df_terms([1]).items():
        assert np.max(abs(v - cpu.df_terms([1])[key])) < 1.e-9
