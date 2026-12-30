"""Check device C-PCM factorizations, point fields and response at both spin ranks."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import cpcm_widths as check
from benchmarks import triplet_cpcm, utd_cpcm as radical
from electrolites import td_cpcm, td_point_potential as point, utd_cpcm
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('system,method,tda,order,surface', [
    ('water', 'hf', False, 17, 'ISWIG'),
    ('water', 'pbe0', True, 11, 'SWIG'),
    ('nh2', 'uhf', False, 41, 'ISWIG'),
    ('nh2', 'pbe', True, 11, 'SWIG'),
])
def test_analytic_response(system, method, tda, order, surface):
    mol = radical.molecule(system)
    options = dict(method=method, tda=tda, equilibrium=tda, point=True,
                   order=order, surface=surface, level=0, **check.MATCH)
    if mol.spin:
        solve, analyze = radical.solve, utd_cpcm.analyze
        options['roots'] = 4 if method == 'pbe' else 3
    else:
        solve, analyze = triplet_cpcm.solve, td_cpcm.analyze
        options.update(singlet=True, nstates=3)
    ref = solve(mol, **options)
    gpu = solve(mol, gpu=True, iterative=True, **options)
    assert_allclose(host(gpu.e), ref.e, atol=1.e-7, rtol=0)
    pc = ref._scf.with_solvent
    pg = gpu._scf.with_solvent
    assert isinstance(pg._intermediates['K_LU'], cp.ndarray)
    assert isinstance(pg.surface['charge_exp'], cp.ndarray)
    for key in ('grid_coords', 'switch_fun', 'charge_exp', 'weights', 'area'):
        assert_allclose(host(pg.surface[key]), pc.surface[key], atol=2.e-13, rtol=0)
    a, b = analyze(ref, 1), analyze(gpu, 1)
    assert b['backend'] == 'gpu'
    for key, value in check.MATCH.items():
        assert a['cpcm'][key] == b['cpcm'][key] == value
    assert_allclose(point.scf_gradient(ref._scf), point.scf_gradient(gpu._scf),
                    atol=1.e-8, rtol=0)
    for k in ('energy', 'gradient', 'density'):
        assert_allclose(host(b[k]), a[k], atol=1.e-7, rtol=0)
    np.testing.assert_array_equal(host(pg.surface['charge_exp']),
                                  host(gpu.with_solvent.surface['charge_exp']))


@pytest.mark.parametrize('case', ['nh2-x2c', 'h2o-dkh1'])
def test_scalar_response(case):
    from benchmarks import scalar_point_potential as scalar
    opts = scalar.options(case, **check.MATCH)
    x, y = [scalar.model.solve(0., gpu=flag, **opts) for flag in (False, True)]
    assert_allclose(scalar.point.scf_gradient(x), scalar.point.scf_gradient(y),
                    atol=2.e-8, rtol=0)
    a, b = [scalar.model.response(mf)[0] for mf in (x, y)]
    assert b['backend'] == 'gpu' and a['solvent'] == b['solvent']
    for k in ('dV', 'drho0', 'dA', 'drho_spin'):
        if k in a:
            p = a['prefactor'] if k == 'dA' else 1.
            assert_allclose(a[k]/p, b[k]/p, atol=2.e-8, rtol=0)

@pytest.mark.parametrize('method', ['SWIG', 'ISWIG'])
def test_device_probe_radii_match_native(method):
    from pyscf import lib, scf
    from electrolites import mossbauer
    mol = radical.molecule('water')
    opts = dict(surface_discretization_method=method, lebedev_order=17)
    gpu = scf.RHF(mol).to_gpu()
    native = point.attach(gpu, **opts).with_solvent
    altered = point.attach(gpu, **opts, switch_cutoff=1.e-7).with_solvent
    cpu = point.attach(scf.RHF(mol), **opts, switch_cutoff=1.e-7).with_solvent
    for model, probe in [(cpu, .12), (native, .12/lib.param.BOHR), (altered, .12/lib.param.BOHR)]:
        model.r_probe = probe
        model.build()
    assert mossbauer._solvent_label(altered) == mossbauer._solvent_label(cpu)
    p = native.surface['switch_fun'] >= 1.e-7
    for key in ('grid_coords', 'charge_exp', 'switch_fun', 'weights', 'area'):
        assert_allclose(host(altered.surface[key]), host(native.surface[key][p]), atol=4.e-13, rtol=0)
        assert_allclose(host(altered.surface[key]), cpu.surface[key], atol=4.e-13, rtol=0)
