"""LPB salt settings, matrix-free adjoints and ORCA 7 comparisons on GPU."""
import pytest

from benchmarks import moist_lpb_orca as ref
from electrolites import moist_lpb
from test_moist_lpb import ionic_case
from test_moist_lpb_orca import verify

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('strength', [0., .15])
def test_conversion_and_matrix_free(strength):
    opts = dict(ionic_strength=strength, temperature=310.)
    baseline = ionic_case(**opts)
    mf = ionic_case(solver='iterative', storage='matrix_free', solver_tol=1.e-12,
                    solver_block_size=32, **opts)
    device = mf.to_gpu()
    assert device.with_solvent._xp is cp
    for obj in (device, device.to_cpu()):
        s = obj.with_solvent
        assert s.settings() == mf.with_solvent.settings()
        assert s.kappa == baseline.with_solvent.kappa
    device.direct_scf = False
    for obj in (baseline, device):
        obj.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        assert obj.converged
    assert abs(device.e_tot-baseline.e_tot) < 1.e-9
    cpu, gpu = map(moist_lpb.parameter_derivatives, (baseline, device))
    assert cpu.keys() == gpu.keys()
    for key, value in cpu.items():
        if value is None:
            assert gpu[key] is None
        else:
            assert abs(gpu[key]-value) < 1.e-9


@pytest.mark.parametrize('name', ref.CENTERS)
def test_native(name):
    verify(name, gpu=True)
