"""Real device projection, X/Y residuals and RI spin channels."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.td_windows import WATER
from benchmarks.td_window_fci import NH2
from electrolites import cis_d, dh_td

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no CUDA device', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA driver', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('u,model,tda', [
    (False, None, True), (True, None, True), (False, 'B2PLYP', False),
    (True, 'B2PLYP', False), (True, 'WB2PLYP', True),
])
def test_device(u, model, tda, monkeypatch):
    m = gto.M(atom=NH2 if u else WATER, spin=int(u), basis='6-31g', verbose=0)
    i = ([4, 2, 1], [1, 3]) if u else [4, 1, 2]
    a = ([5, 9, 8], [6, 7, 11, 4, 10]) if u else [5, 9, 8, 7]
    opts = dict(auxbasis='def2-svp-ri', block_size=2)
    if model == 'WB2PLYP':
        opts['doubles'] = 'orca7-nori'

    def run(mf, solver):
        td = (mf.TDA() if tda else mf.TDDFT()).set(nstates=2, conv_tol=1e-9)
        if not u:
            td.singlet = False
        z = cis_d.solve_window(td, occupied=i, virtual=a, solver=solver)
        assert td.xy is None and z.solver_used == solver
        out = dh_td.analyze(z, model, **opts) if model else cis_d.analyze(z, **opts)
        return z, out

    if model:
        host = dh_td.reference(m, model)
        host.grids.level = 1
        host.small_rho_cutoff = 0.
    else:
        host = scf.UHF(m) if u else scf.RHF(m)
    host.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    ref, base = run(host, 'dense')
    # Use identical parent orbitals to isolate response and RI errors.
    if model:
        device = dh_td.reference(m, model, gpu=True)
        device.grids.level, device.small_rho_cutoff = 1, 0.
        for key in ('mo_coeff', 'mo_occ', 'mo_energy'):
            setattr(device, key, cp.asarray(getattr(host, key)))
        device.converged = host.converged
    else:
        device = host.to_gpu()
    assert isinstance(device.mo_coeff, cp.ndarray)

    def forbid(*args, **kwargs):
        raise AssertionError('should not copy the SCF to the host')

    monkeypatch.setattr(device, 'to_cpu', forbid)
    for method in ('dense', 'iterative'):
        z, out = run(device, method)
        assert out['backend'] == 'gpu' and max(out['root_residual']) < 1e-8
        assert isinstance(z.gen_vind()[1], cp.ndarray)
        for x, y in z.xy:
            for amp in ([*x] if u else [x]) + ([] if tda else [*y] if u else [y]):
                assert isinstance(amp, cp.ndarray)
        np.testing.assert_allclose(z.e, ref.e, rtol=0, atol=2e-7)
        for key in ('components', 'excitation'):
            np.testing.assert_allclose(out[key], base[key], rtol=0, atol=4e-7)
        if u and tda:
            np.testing.assert_allclose(out['s2'], base['s2'], rtol=0, atol=4e-6)
