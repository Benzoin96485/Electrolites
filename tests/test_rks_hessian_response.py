"""The local MGGA SCF Hessian response must also work without fastxchess."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.rks_hessian_response import WATER, build, probe, products


@pytest.fixture(scope='module')
def water():
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('requires CUDA')
    pytest.importorskip('gpu4pyscf')
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('xc,fit', [('tpss', True), ('tpssh', False),
                                    ('hyb_mgga_x_m11,mgga_c_m11', True)])
def test_same_orbitals(water, xc, fit):
    result = products(build(water, 'vacuum', gpu=True, xc=xc, fit=fit), 4)
    # The native path need not race on every trial, release or device.
    assert result['local']['drift'] < 1.e-10
    assert result['local']['vs_cpu'] < 1.e-7
    assert result['local_h1']['vs_cpu'] < 1.e-8
    assert result['local_h1']['drift'] < 1.e-9
    assert max(result['batch'], result['scale']) < 1.e-9


@pytest.mark.parametrize('case,fixed,fit,xc', [
    ('pv', False, True, 'tpss'),
    ('gost', False, False, 'tpss'),
    ('pcm', False, True, 'tpss'),
    ('draco', False, True, 'tpss'),
    ('gost', True, True, 'tpss'),
    ('pcm', True, True, 'tpss'),
    ('gost', False, True, 'tpssh'),
    ('pv', True, False, 'tpss'),
    ('gost', False, True, 'r2scan'),
])
def test_embedded_hessian(water, case, fixed, fit, xc):
    result = probe(water, case, fixed=fixed, fit=fit, xc=xc)
    assert result['residual'] < 1.e-9
    assert result['repeat'] < 5.e-9
    assert result['vs_cpu'] < 1.e-8
    # SCF energy noise is divided by h^2 with a ten-point fixed-grid test.
    assert result['energy'] < (8.e-6 if fixed else 2.e-6)
    assert result['gradient'] < 5.e-7


@pytest.mark.parametrize('xc,fit,pcm', [('m06l', True, False), ('tpssh', False, True),
                                        ('hyb_mgga_x_m11,mgga_c_m11', True, True)])
def test_fixed_efg(water, monkeypatch, xc, fit, pcm):
    """Same orbitals, repeated H1 and coupled response, including equilibrium PCM."""
    from electrolites import efg_hfc

    ref = build(water, 'vacuum', gpu=False, xc=xc, fit=fit)
    if pcm:
        ref = ref.PCM()
        ref.with_solvent.method = 'C-PCM'
        ref.with_solvent.surface_discretization_method = 'ISWIG'
        ref.with_solvent.lebedev_order = 11
        ref.with_solvent.equilibrium_solvation = False
        ref.run()
        assert ref.converged

    def deriv(m):
        return efg_hfc.gradients(m, atoms=[0], grid_response=False, tol=1.e-11)[0]

    expected = deriv(ref)
    device = ref.to_gpu()

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    monkeypatch.setattr(type(device), 'to_cpu', forbid)
    for _ in range(2):
        result = deriv(device)
        assert result['backend'] == 'gpu' and not result['grid_response']
        assert result['response_residual'] < 1.e-8
        for key in ('dV', 'drho0'):
            np.testing.assert_allclose(result[key], expected[key], atol=1.e-8, rtol=0)
    if pcm:
        assert not device.with_solvent.equilibrium_solvation


def test_fixed_pressure_without_cpu(water, monkeypatch):
    ref = build(water, 'pcm', gpu=False, xc='m06l', fit=True).Hessian()
    ref.grid_response = False
    expected = ref.kernel()
    mf = build(water, 'pcm', gpu=True, xc='m06l', fit=True)
    h = mf.Hessian()
    h.grid_response = False

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    monkeypatch.setattr(type(mf.undo_pressure()), 'to_cpu', forbid)
    np.testing.assert_allclose(h.kernel(), expected, atol=2.e-8, rtol=0)


def test_scalar_property_and_pcm(water):
    from benchmarks.scalar_pcm_grad import response, solve

    ref = solve(0., method='dkh2', closed=True, xc='tpss', fit=True)
    cpu, gpu = (response(m, grid_response=False) for m in (ref, ref.to_gpu()))
    for a, b in zip(cpu, gpu, strict=True):
        for key in ('dV', 'drho0'):
            np.testing.assert_allclose(b[key], a[key], atol=5.e-8, rtol=0)


def test_distortion_and_internal_conversion(water):
    import cupy as cp
    from electrolites import _td_nac, rotor_distortion

    mf = build(water, 'vacuum', gpu=False, xc='tpssh', fit=False)
    td = mf.TDA().run(nstates=2, conv_tol=1.e-10)
    assert np.all(td.converged)
    g = td.to_gpu()
    ref, _, h = _td_nac.response(td, 1, True, True)
    actual, error, h_dev = _td_nac.response(g, 1, True, True)
    assert error < 1.e-8
    np.testing.assert_allclose(actual, ref, atol=1.e-8, rtol=0)
    np.testing.assert_allclose(h_dev, h, atol=1.e-8, rtol=0)
    adjoint, _, _ = _td_nac.response(g, 1, True, False)
    np.testing.assert_allclose(adjoint, ref, atol=1.e-8, rtol=0)
    for computed, residual in (_td_nac.excited_curvature(g),
                               rotor_distortion._response_hessian(g._scf, cp)):
        assert residual < 1.e-8
        np.testing.assert_allclose(computed, h, atol=1.e-8, rtol=0)
