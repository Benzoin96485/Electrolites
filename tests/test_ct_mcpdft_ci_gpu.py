"""Check CI-ct Hessian contractions and molecular response on the CUDA device."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import ct_mcpdft_ci as bench
from benchmarks.ct_mcpdft_ci_kernel import compare
from electrolites import _ci_ct
from electrolites.ct_mcpdft_grad import ci_response

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('CUDA device required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def test_device_scalar_hessian():
    pytest.importorskip('mpmath')
    for kind, ratio, err in compare('gpu'):
        assert err[:5].max() < 5.e-12
        assert err[5:].max() < (5.e-10 if kind == 'PBE' and ratio < 1.e-16 else 5.e-12)


@pytest.mark.parametrize('case,model,state,fit,cut', [
    ('sa', 'pbe', 2, False, None), ('unequal', 'pbe0', 1, True, .01),
    ('beh', 'sf', 0, True, None), ('h4', 'lda', 0, False, None),
    ('ion', 'pbe', 0, False, None), ('n2', 'pbe', 0, True, None),
])
def test_direct_and_implicit_device_work(case, model, state, fit, cut, monkeypatch):
    mc = bench.reference(**bench.CASES[case], auxbasis='weigend' if fit else None,
                         metric_cutoff=cut)
    kw = dict(bench.MODELS[model], grids=bench.mesh(mc.mol, 1, build=True), state=state,
              density_fit=getattr(mc, 'with_df', None))
    cpu = ci_response(mc, **kw)
    original = _ci_ct.kernel
    counts = []

    def inspect(q, dq, *args, **kwargs):
        assert all(isinstance(v, cp.ndarray) for v in (*q, *dq))
        parts = original(q, dq, *args, **kwargs)
        assert all(isinstance(v, cp.ndarray) for v in parts)
        counts.append(len(q[0]))
        return parts

    monkeypatch.setattr(_ci_ct, 'kernel', inspect)
    gpu = ci_response(mc, device='gpu', **kw)
    assert counts and sum(counts) > 1000
    for v in (gpu.one, gpu.two, gpu.overlap, gpu.grid_basis, gpu.grid_motion, gpu.grid_weight):
        assert isinstance(v, cp.ndarray)
    if fit:
        assert isinstance(gpu._fit.gamma, cp.ndarray) and isinstance(gpu._fit.lam, cp.ndarray)
        for key, part in cpu.df_terms([1]).items():
            assert_allclose(gpu.df_terms([1])[key], part, atol=1.e-9, rtol=0.)
    assert abs(cpu.e_tot-gpu.e_tot) < 1.e-9
    assert abs(np.vdot(cpu.ci_vector, gpu.ci_vector)) > 1.-1.e-11
    assert_allclose(cpu.ci_energies, gpu.ci_energies, atol=1.e-9, rtol=0.)
    assert_allclose(cpu.gradient(), gpu.gradient(), atol=1.e-9, rtol=0.)
    assert_allclose(cpu.dipole(), gpu.dipole(), atol=1.e-9, rtol=0.)
    assert_allclose(cpu.make_rdm1(), gpu.make_rdm1(), atol=1.e-9, rtol=0.)
