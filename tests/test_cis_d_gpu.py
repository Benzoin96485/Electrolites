"""GPU RI-CIS(D) with native RHF/TDA and auxiliary integrals."""
import numpy as np
import pytest

import electrolites
from benchmarks.cis_d import compare, reference
from electrolites import cis_d

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('singlet', [True, False])
def test_gpu_ri_cis_d(singlet):
    electrolites.enable('cis_d')
    cpu = reference('water', singlet, False)
    gpu = reference('water', singlet, True)
    a = cis_d.analyze(cpu, auxbasis='def2-svp-ri')
    b = cis_d.analyze(gpu, auxbasis='def2-svp-ri', block_size=2)
    assert b['backend'] == 'gpu' and b['naux'] == a['naux']
    assert isinstance(gpu.xy[0][0], cp.ndarray)
    for key in ('components', 'external', 'internal', 'v3', 'direct', 'excitation'):
        np.testing.assert_allclose(b[key], a[key], atol=1e-7, rtol=0)
    err = compare('water', b)
    assert err.pop('components') < 5.2e-6
    assert err.pop('bare_cis') < 1e-8
    assert err.pop('channels') < 2.2e-7
    assert max(err.values()) < 3e-7


@pytest.mark.parametrize('control,tda,singlet', [
    ('hf', True, True), ('global', False, False), ('nori', False, True),
    ('rijonx', True, False),
])
def test_frozen_response_gpu(control, tda, singlet):
    from benchmarks import frozen_td
    mf = frozen_td.reference('water', control, gpu=True)
    a = frozen_td.calculate(mf, 'water', control, tda, singlet)
    assert a['solver'] == 'iterative' and a['backend'] == 'gpu' and a['ncore'] == 1
    assert a['root_residual'] < 1e-8
    errors = a['errors']
    assert errors.pop('terms') < 5.5e-6
    tol = 4.5e-6 if control in ('nori', 'rijonx') else 4e-7
    assert errors.pop('parent') < tol
    assert max(v['excitation'] for v in errors.values()) < tol
    if control in ('hf', 'global'):
        b = frozen_td.calculate(mf, 'water', control, tda, singlet, solver='dense')
        for key in ('uncorrected', 'excitation', 'scaled', 'terms'):
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-8)


@pytest.mark.parametrize('name', ['oh', 'ch2'])
def test_gpu_uhf_cis_d(name):
    from benchmarks import ucis_d
    cpu = ucis_d.reference(name, False)
    gpu = ucis_d.reference(name, True)
    a = cis_d.analyze(cpu, auxbasis='def2-svp-ri')
    b = cis_d.analyze(gpu, auxbasis='def2-svp-ri', block_size=2)
    assert b['backend'] == 'gpu' and b['reference'] == 'UHF' and b['naux'] == a['naux']
    for key in ('components', 'external', 'internal', 'v3', 'direct', 'excitation', 's2'):
        np.testing.assert_allclose(b[key], a[key], atol=1e-7, rtol=0)
    err = ucis_d.compare(name, b)
    assert err.pop('components') < 5.1e-6
    assert err.pop('s2') < 1e-5
    assert err.pop('bare_cis') < 1e-8
    assert max(err.values()) < 5e-7
    # GPU4PySCF ignores td.frozen, so all-orbital amplitudes must be refused.
    gpu.frozen = 1
    with pytest.raises(ValueError, match='occupied-by-virtual'):
        cis_d.analyze(gpu, auxbasis='def2-svp-ri')


@pytest.mark.parametrize('name,control,tda,solver', [
    ('nh2', 'hf', True, 'iterative'), ('nh2', 'global', False, 'auto'),
    ('nh2', 'nori', True, 'iterative'), ('ch2', 'global', False, 'dense'),
    ('tif3', 'hf', True, 'auto'),
])
def test_gpu_frozen_unrestricted(name, control, tda, solver):
    from benchmarks import ufrozen_td
    mf = ufrozen_td.reference(name, control, gpu=True)
    gpu = ufrozen_td.calculate(mf, name, control, tda, solver=solver)
    assert gpu['backend'] == 'gpu' and gpu['ncore'] == ufrozen_td.CORES[name]
    if solver == 'auto':
        assert gpu['solver'] == ('iterative' if name == 'tif3' else 'dense')
    assert gpu['root_residual'] < 1e-8
    ufrozen_td.check(gpu)
    cpu = ufrozen_td.calculate(ufrozen_td.reference(name, control), name, control, tda)
    tol = 5e-8 if name == 'tif3' else 1e-8
    for key in ('uncorrected', 'terms', 'excitation', 'scaled'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=tol, rtol=0)
