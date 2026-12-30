"""Device UHF and UKS excited-state Raman tensors, including a fixed XC threshold."""
from contextlib import nullcontext

import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.tda_response import ORIGIN
from benchmarks.utd_cpcm import XC, molecule
from benchmarks.utd_hessian import reference
from electrolites import utd_response
from electrolites.xc_threshold import density_threshold

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case,point,threshold', [
    ('nh2-uhf-tda-vac', False, None), ('nh2-uhf-td-eq', False, None),
    ('ch2-uhf-td-opt', True, None), ('nh2-pbe-td-vac', False, None),
    ('ch2-tpssh-tda-eq', True, 1.e-11)])
def test_raman_modes(case, point, threshold, monkeypatch):
    method = case.split('-')[1]
    if method != 'uhf' and not libxc.test_deriv_order(XC.get(method, method), 4):
        pytest.skip('requires fourth derivatives of the functional')

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    with (density_threshold(threshold) if threshold else nullcontext()) as prepare:
        def build(gpu):
            return reference(case, 1, 'sto-3g', point, dict(prepare=prepare, gpu=gpu))[0]

        a = utd_response.raman(build(False), origin=ORIGIN, laser_nm=532.)
        td = build(True)
        coeff = td._scf.mo_coeff.copy()
        for obj in (td, td._scf):
            monkeypatch.setattr(obj, 'to_cpu', forbidden)
        b = utd_response.raman(td, origin=ORIGIN, laser_nm=532.)
        assert b['device'] == td._scf.mo_coeff.device.id and b['backend'] == 'gpu'
        assert 'normal_modes' in b['host_terms'] and b['cptd_residual'] < 1.e-8
        assert b['field_solves'] == (0 if method == 'uhf' else 12)
        assert b['tda'] is ('-tda-' in case)
        if method == 'uhf':
            assert b['adjoint_residual'] < 1.e-8
            np.testing.assert_allclose(utd_response.hyperpolarizability(td),
                                       b['hyperpolarizability'], atol=1.e-8)
        else:
            assert b['minimum_overlap'] > .9999 and b['scf_residual'] < 2.1e-12
        for key in ('gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole',
                    'hyperpolarizability', 'derivative'):
            np.testing.assert_allclose(b[key], a[key], atol=1.e-7 if method == 'uhf' else 1.e-5,
                                       rtol=1.e-8, err_msg=key)
        for key in ('frequency', 'activity', 'depolarization', 'stokes'):
            np.testing.assert_allclose(b[key], a[key], atol=2.e-4, rtol=2.e-5, err_msg=key)
        cp.testing.assert_array_equal(coeff, td._scf.mo_coeff)


@pytest.mark.parametrize('xc', ['tpss', 'tpssh', 'pbe0', 'lda'])
def test_private_cuda_threshold(xc):
    from pyscf import dft
    ref = dft.UKS(molecule(), xc=xc)
    device = ref.to_gpu()
    kind = ref._numint._xc_type(xc)
    n = {'MGGA': 5, 'GGA': 4, 'LDA': 1}[kind]
    rho = np.array([.52, .48])[:, None, None]*np.array([2.e-11, 3.e-9, 1.e-6, 1.e-4, .01])
    rho = rho*np.array([1., .05, .12, .08, .4])[:n, None]
    if n == 1:
        rho = rho[:, 0]

    def evaluate(a, x):
        return a._numint.eval_xc_eff(a.xc, x, deriv=3, spin=1, xctype=kind)

    original = evaluate(device, cp.asarray(rho))[0]
    with density_threshold(2.e-5) as prepare:
        a, b = prepare(ref), prepare(device)
        assert a.xc == b._numint._electrolites_host_xc
        assert b._numint is not device._numint and b.grids is not device.grids
        for cpu, gpu in zip(evaluate(a, rho), evaluate(b, cp.asarray(rho))):
            np.testing.assert_array_equal(cpu[..., :3], 0.)
            actual = cp.asnumpy(gpu).reshape(cpu.shape)
            np.testing.assert_array_equal(actual[..., :3], 0.)
            # LDA exchange has exactly vanishing mixed spin derivatives.
            # Near the cutoff they cancel terms of order 1e6 in KXC.
            tol = 1.e-8 if kind == 'LDA' and cpu.ndim == 7 else 1.e-11
            np.testing.assert_allclose(actual, cpu, atol=tol, rtol=1.e-9)
        cp.testing.assert_array_equal(original, evaluate(device, cp.asarray(rho))[0])
    with pytest.raises(RuntimeError, match='outside'):
        evaluate(b, cp.asarray(rho))
