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
    gpu.frozen = 1
    with pytest.raises(NotImplementedError, match='frozen unrestricted core'):
        cis_d.analyze(gpu, auxbasis='def2-svp-ri')
