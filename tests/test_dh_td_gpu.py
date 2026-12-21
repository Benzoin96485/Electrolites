"""Native GPU RKS response and RI doubles corrections."""
import numpy as np
import pytest

import electrolites
from benchmarks.dh_td import JFIT, compare, molecule, response
from electrolites import dh_td

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('model,tda,singlet,control', [
    ('B2PLYP', False, False, 'global'), ('PBE-QIDH-ORCA7', True, True, 'global'),
    ('WB2PLYP', False, True, 'nori'), ('RSX-QIDH', True, False, 'nori'),
    ('WPBEPP86', False, False, 'rijonx'), ('WB88PP86', True, True, 'rijonx'),
])
def test_gpu_doubles(model, tda, singlet, control):
    electrolites.enable('dh_td')

    def solve(gpu):
        jfit = JFIT if control == 'rijonx' else None
        mf = dh_td.reference(molecule('water-rhf-tda'), model, gpu=gpu, jfit=jfit)
        mf.grids.level = 3 if control == 'global' else 5
        mf.small_rho_cutoff = 0
        mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
        td = response(mf, singlet, tda, gpu)
        if gpu:
            assert isinstance(td.xy[0][0], cp.ndarray)
        opts = dict(auxbasis='def2-svp-ri', block_size=2,
                    doubles='orca7-nori' if control == 'nori' else 'coulomb')
        a = dh_td.analyze(td, model, **opts)
        if not tda:
            a['x'] = dh_td.analyze(td, model, projection='x', **opts)['excitation']
        return a

    cpu, gpu = solve(False), solve(True)
    assert gpu['backend'] == 'gpu' and cpu['backend'] == 'cpu'
    for key in ('components', 'external', 'internal', 'v3', 'uncorrected', 'excitation'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-7, rtol=0)
    if not tda:
        np.testing.assert_allclose(gpu['x'], cpu['x'], atol=1e-7, rtol=0)
    errors = compare('water', gpu, control)
    tol = 4.3e-6 if model.startswith('WB') else 4e-7
    assert errors.pop('parent') < tol
    assert errors.pop('terms', 0.) < 5.5e-6
    assert max(values['correction'] for values in errors.values()) < 4e-7
    assert max(values['excitation'] for values in errors.values()) < tol


@pytest.mark.parametrize('model,tda,control', [
    ('B2PLYP', False, 'global'), ('WB2PLYP', True, 'nori'), ('RSX-QIDH', False, 'rijonx'),
])
def test_gpu_open_shell(model, tda, control):
    from benchmarks import udh_td
    out = []
    for device in (False, True):
        mf = udh_td.solve(udh_td.molecule('nh2'), model, control, device)
        td = udh_td.dense(mf, tda)
        out.append(dh_td.analyze(td, model, auxbasis='def2-svp-ri', block_size=2,
                                 doubles='orca7-nori' if control == 'nori' else 'coulomb'))
    cpu, gpu = out
    assert gpu['backend'] == 'gpu' and gpu['reference'] == cpu['reference'] == 'UKS'
    for key in ('components', 'external', 'internal', 'v3', 'uncorrected', 'excitation'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-8, rtol=0)
    errors = udh_td.compare('nh2', control, gpu)
    assert errors.pop('parent') < 2.5e-6
    assert errors.pop('terms') < 5.5e-6
    assert max(v['correction'] for v in errors.values()) < 5e-7
