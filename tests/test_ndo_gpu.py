"""CUDA replay includes the inverted-shell and same-state SCF controls."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ndo as bench
from test_ndo import DATA, make
from test_ndo_periodic import check_replay, DATA as HEAVY


@pytest.fixture(scope='module')
def cuda():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    return cp


@pytest.mark.parametrize('case', ['ZINDO_S_water', 'INDO_2_nh2', 'ZINDO_1_cuh', 'CNDO_1_nh2'])
def test_device_response(cuda, case):
    cpu, gpu = [make(case, backend).run() for backend in ('cpu', 'gpu')]
    assert isinstance(gpu.mo_coeff, cuda.ndarray)
    assert isinstance(gpu.get_veff(gpu.make_rdm1()), cuda.ndarray)
    assert_allclose(cpu.e_tot, gpu.e_tot, atol=1.e-11, rtol=0.)
    assert_allclose(cpu.gradient(), gpu.gradient(), atol=3.e-9, rtol=0.)
    assert_allclose(cpu.spin_square(), gpu.spin_square(), atol=3.e-9, rtol=0.)
    assert_allclose(cpu.mp2().e_corr, gpu.mp2().e_corr, atol=3.e-9, rtol=0.)
    for channel in ([None] if cpu.unrestricted else [True, False]):
        x, y = (mf.cis(singlet=channel) for mf in (cpu, gpu))
        assert_allclose(x.energies, y.energies, atol=4.e-9, rtol=0.)
        isolated = np.diff(np.r_[-np.inf, x.energies, np.inf]) > 1.e-6
        mask = isolated[1:] & isolated[:-1]
        for attr in ('oscillator_strengths', 'spin_square', 'transition_dipoles'):
            assert_allclose(abs(getattr(x, attr)[mask]), abs(getattr(y, attr)[mask]), atol=5.e-7)
        a, b = (mf.stability(spin_breaking=channel is False) for mf in (cpu, gpu))
        assert_allclose(a.curvature, b.curvature, atol=5.e-9, rtol=0.)


def test_aufbau_even_at_zero_commutator(cuda):
    iron = make('ZINDO_1_fe', 'gpu').run()
    assert min(iron.scf_summary['gaps']) > .6
    assert abs(iron.e_tot-DATA['pre/ZINDO_1_fe']['energy']) < 2.e-6


def test_main_archive(cuda):
    errors = bench.replay(DATA, 'gpu')
    assert len(errors['pre energy']) == 154 and max(errors['pre energy']) < 7.e-6
    assert len(errors['CIS assigned energies']) == 1032
    assert max(errors['CIS assigned energies']) < 3.3e-6
    assert max(errors['summed strengths']) < 4.7e-5


def test_periodic_archive(cuda):
    check_replay('gpu')


def test_metal_diis_convergence(cuda):
    record = HEAVY['heavy1/INDO_2_rhh']
    init = bench.determinant(record)
    cpu, gpu = (bench.reference(record['deck'], backend) for backend in ('cpu', 'gpu'))
    for mf in (cpu, gpu):
        mf.kernel(init, mom=True)
        assert mf.scf_summary['residual'] < 1.e-9
        assert min(mf.scf_summary['gaps']) > .14
    assert_allclose(gpu.e_tot, cpu.e_tot, atol=1.e-11, rtol=0.)
    assert_allclose(gpu.gradient(), cpu.gradient(), atol=3.e-9, rtol=0.)
