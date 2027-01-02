"""Scalar-ECP SCF fields and device velocity, multipoles and beta."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from electrolites import multipole as mp
from test_mp2_ecp_magnetizability import cluster
from test_multipole_ecp import ORIGIN, _run, molecule

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('spin,xc', [(0, None), (1, None), (0, 'pbe0'), (1, 'pbe')])
def test_device(spin, xc, monkeypatch):
    cpu = _run(molecule(spin=spin), xc)
    gpu = cpu.to_gpu()
    monkeypatch.setattr(gpu, 'to_cpu', lambda: pytest.fail('GPU reference converted to CPU'))
    for w in (0., .03, .15j):
        opts = dict(origin=ORIGIN, velocity=True, ecp_velocity='nonlocal')
        a = mp.polarizability(cpu, w, **opts)
        b = mp.polarizability(gpu, w, **opts)
        assert b['backend'] == 'gpu'
        assert b['velocity_convention'] == 'nonlocal'
        for key in a:
            if isinstance(a[key], np.ndarray):
                assert_allclose(a[key], b[key], atol=5.e-7, rtol=1.e-8, err_msg=key)
    assert_allclose(mp.hyperpolarizability(cpu), mp.hyperpolarizability(gpu),
                    atol=3.e-6, rtol=1.e-7)


@pytest.mark.parametrize('spin', [0, 1])
def test_field(spin):
    mf = _run(molecule(spin=spin, small=True))
    fields = dict(efield=[.0004, -.0002, .0003], qfield=np.arange(6)*1.e-4, origin=ORIGIN)
    cpu = mp.with_field(mf, **fields).run(dm0=mf.make_rdm1())
    gpu = mp.with_field(mf.to_gpu(), **fields).run(dm0=cp.asarray(cpu.make_rdm1()))
    assert cpu.converged and gpu.converged
    assert isinstance(gpu.get_hcore(), cp.ndarray)
    for obj in (gpu, gpu.to_cpu(), cpu.to_gpu()):
        assert abs(float(obj.e_tot)-cpu.e_tot) < 2.e-8
        for key in ('dipole', 'quadrupole', 'traceless_quadrupole'):
            assert_allclose(mp.moments(obj)[key], mp.moments(cpu)[key], atol=1.e-7, rtol=0.)


def test_current():
    from electrolites import polar_gpu

    cpu = _run(cluster(), 'tpss')
    gpu = cpu.to_gpu()
    opts = dict(tau='dobson', velocity=True, ecp_velocity='nonlocal')
    a = mp.polarizability(cpu, .14j, **opts)
    b = mp.polarizability(gpu, .14j, **opts)
    for key in ('dipole_dipole', 'velocity_static', 'velocity', 'modified_velocity',
                'length_velocity', 'velocity_sum_rule'):
        assert_allclose(a[key], b[key], atol=2.e-5, rtol=1.e-8)
    assert_allclose(polar_gpu.polarizability(gpu, .14j, tau='dobson'),
                    a['dipole_dipole'], atol=2.e-5, rtol=1.e-8)
