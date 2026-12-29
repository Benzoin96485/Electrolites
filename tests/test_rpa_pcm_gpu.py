"""RPA and MP2 reaction-field response with actual GPU reference calculations."""
import numpy as np
import pytest

from benchmarks.rpa_pcm_derivatives import AUX, CASES, reference, solve
from electrolites import solvent_corr
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no CUDA device', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA driver', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('key', list(CASES))
def test_rpa_device(key, monkeypatch):
    # Start with independent SCFs and differentiate each native reference.
    cpu = solve(key)
    ref = cpu.gradient(grid_response=True)
    density, dipole = cpu.make_rdm1(), cpu.dip_moment()
    rpa = solve(key, gpu=True)
    assert rpa.field.xp is cp

    def refuse(*args, **kwargs):
        raise AssertionError('unexpected SCF or solvent transfer to CPU')

    monkeypatch.setattr(rpa._scf, 'to_cpu', refuse)
    monkeypatch.setattr(rpa.field.pcm, 'to_cpu', refuse)
    d = rpa.make_rdm1()
    assert isinstance(d, cp.ndarray)
    g = rpa.gradient(grid_response=True)
    print(key, 'E', rpa.e_tot-cpu.e_tot, 'dipole', max(abs(rpa.dip_moment()-dipole)),
          'density', abs(host(d)-density).max(), 'gradient', abs(g-ref).max(),
          'translation', max(abs(g.sum(0))))
    np.testing.assert_allclose(rpa.e_tot, cpu.e_tot, rtol=0, atol=2e-8)
    np.testing.assert_allclose(host(d), density, rtol=0, atol=2e-7)
    np.testing.assert_allclose(rpa.dip_moment(), dipole, rtol=0, atol=2e-7)
    np.testing.assert_allclose(g, ref, rtol=0, atol=2e-7)
    assert max(abs(g.sum(0))) < 1.e-8


@pytest.mark.parametrize('key', ['smd-rhf', 'smd-rks', 'smd-uks'])
def test_mp2_device(key):
    def mp2(gpu):
        # Exercise both the explicit field and the KS reference derivative.
        mf = reference(CASES[key], gpu=gpu)
        return solvent_corr.MP2(mf, AUX, c_os=.41, c_ss=.22).run()
    a, b = mp2(False), mp2(True)
    np.testing.assert_allclose(a.e_tot, b.e_tot, rtol=0, atol=2e-8)
    np.testing.assert_allclose(a.gradient(grid_response=True),
                               b.gradient(grid_response=True), rtol=0, atol=3e-7)
