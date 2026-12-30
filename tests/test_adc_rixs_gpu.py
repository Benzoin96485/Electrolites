"""CUDA electronic projections, core phases and coherent RIXS maps."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.data.nist import HARTREE2EV

from benchmarks.adc_core_valence import reference, valence
from benchmarks.adc_ops import solver
from benchmarks.adc_rixs import checks, determinant_reference
from benchmarks.radc_cvs import reference as rhf
from electrolites import adc_ops, adc_rixs

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('fit', [False, True])
def test_native_core_and_external_phases(charge, fit):
    mf = reference(charge)
    holes = (0, 1)
    spectators = (2, 3, 4, 5, 6, 11)
    a = valence(mf, holes+spectators, gpu=True, fit=fit)
    other = copy(mf)
    other.mo_coeff = mf.mo_coeff.copy()
    other.mo_coeff[..., 1::2] *= -1.
    if charge:
        other.mo_coeff[1, :, ::3] *= -1.
    b = solver(other, gpu=True, fit=fit, core=holes, frozen=spectators, include_double_core=True)
    result = adc_rixs.analyze(a, b)
    assert result['backend'] == 'gpu'
    xas = adc_ops.analyze(b, multipoles=False)
    assert_allclose(result['absorption'], xas['dipole'], atol=5.e-12)
    mixed = adc_ops.core_valence(a, b, 'all')
    assert_allclose(result['emission'][mixed['initial'], mixed['final']],
                    mixed['dipole'], atol=1.e-12)
    delta = checks(result, determinant_reference(mf, result, spectators, fit))
    assert max(delta.values()) < 1.e-6, delta
    # A free sign in a stored ground transition moment must never leak
    # into a path. analyze uses the signed eigenvectors for both legs.
    stored = b._adc_es.X
    for block in (stored if charge else (stored,)):
        block[0] *= -1
    updated = adc_rixs.analyze(a, b)
    assert_allclose(result['absorption'], updated['absorption'], atol=1.e-13)
    assert_allclose(result['emission'], updated['emission'], atol=1.e-13)
    # A true change in a core root's sign must flip both moments.
    b._adc_es.U[:, 0] *= -1.
    signed = adc_rixs.analyze(a, b)
    sign = np.array([-1., 1., 1.])[:, None]
    assert_allclose(signed['absorption'], sign*result['absorption'], atol=1.e-13)
    assert_allclose(signed['emission'], sign*result['emission'], atol=1.e-13)


def test_degenerate_cuda_maps_and_backend_controls():
    mf = rhf('Li 0 0 0; H 0 0 1.6')
    a = solver(mf, 4, frozen=(0,), gpu=True)
    b = adc_ops.core_states(a, (0,), 4)
    result = adc_rixs.analyze(a, b)
    cpu = solver(mf, 4, frozen=(0,))
    with pytest.raises(ValueError, match='backend'):
        adc_rixs.analyze(cpu, b)
    with pytest.raises(ValueError, match='degenerate'):
        adc_rixs.analyze(a, b, core_indices=[1])
    x = np.r_[result['core_energy']*HARTREE2EV, np.linspace(50., 70., 10)]
    opts = dict(gamma_ev=[.3, .5, .5, .2], elastic=True)
    cpu = adc_rixs.amplitudes(result, x, device='cpu', **opts)
    gpu = adc_rixs.amplitudes(result, cp.asarray(x), **opts)
    assert_allclose(cpu['tensor'], gpu['tensor'], atol=2.e-12)
    assert cpu['backend'] == 'cpu' and gpu['backend'] == 'gpu'
    pol = np.array([[1., 1j, 0.], [0., 1j, -1.]])/np.sqrt(2.)
    for axis in [dict(loss_ev=np.linspace(-1., 15., 111)),
                 dict(emission_ev=np.linspace(37., 71., 187))]:
        for p, avg, angle in [(None, False, None), (pol, False, None),
                              (pol, True, None), (None, False, 79.)]:
            args = dict(polarization=p, orientational_average=avg, angle_deg=angle,
                        fwhm_ev=[.4, .3, .1, .1, .25], **opts, **axis)
            host = adc_rixs.spectrum(result, x, device='cpu', **args)
            device = adc_rixs.spectrum(result, x, block_size=2, **args)
            for k in ('direct', 'total', 'interference'):
                assert_allclose(host[k], device[k], atol=3.e-13*host['direct'].max(), rtol=2.e-12)
