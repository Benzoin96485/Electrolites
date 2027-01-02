"""Replay the Skala def2-ECP controls. No model files or torch required."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf import gto
import pytest


def _archive(name):
    return json.loads((Path(__file__).parents[1]/'benchmarks/data'/f'skala_ecp_{name}.json').read_text())


def _differences(row):
    assert [x[0] for x in row['central']] == [.004, .002, .001]
    direction = np.asarray(row['direction'])
    np.testing.assert_allclose(np.linalg.norm(direction), 1., atol=1.e-14)
    np.testing.assert_allclose(np.sum(row['gradient']*direction), row['analytic'], atol=1.e-14)
    return np.array([(ep-em)/(2*h) for h, em, ep in row['central']])


def test_official_gradient_partition():
    # Preserve both the unmodified independent result and the isolated controls.
    raw = _archive('microsoft')
    diag = _archive('diagnostic')
    assert raw['reference'] and raw['versions'] == diag['versions']
    assert raw['cases'].keys() == diag['cases'].keys() == {
        f'{name}-{level}' for name in ('HI', 'CdH') for level in (0, 1)}
    for name, row in raw['cases'].items():
        info = diag['cases'][name]
        np.testing.assert_allclose(info['raw'], row['gradient'], atol=3.e-7, rtol=0)
        assert abs(info['energy']-row['energy']) < 2.e-7
        assert info['adjusted_weight_error'] < 1.e-11
        assert row['core'] == 28
        g = np.asarray(info['grid_only'])
        np.testing.assert_allclose(info['both'], g, atol=1.e-9, rtol=0)
        np.testing.assert_allclose(info['core_only'], info['raw'], atol=1.e-9, rtol=0)
        slopes = _differences(row)
        predicted = np.sum(g*row['direction'])
        np.testing.assert_allclose(slopes, predicted, atol=6.e-5, rtol=0)
        if name.startswith('CdH'):
            assert row['charges'] == [20, 1] and row['electrons'] == 21
            assert info['raw_weight_error'] > 20
            assert np.min(abs(slopes-row['analytic'])) > 8.e-4
            assert .0029 < abs(g[1, 0]-info['raw'][1][0]) < .0035
        else:
            assert row['charges'] == [25, 1] and row['electrons'] == 26
            assert info['raw_weight_error'] < 1.e-11
            np.testing.assert_allclose(g, info['raw'], atol=1.e-9, rtol=0)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_energies_and_gradients(device):
    raw = _archive('microsoft')
    diag = _archive('diagnostic')
    archive = _archive(device)
    assert not archive['reference'] and archive['device'] == device
    assert raw['basis'] == archive['basis'] == 'def2-svp'
    assert raw['guess'] == archive['guess'] == 'atom'
    assert raw['cases'].keys() == archive['cases'].keys()
    for name, row in archive['cases'].items():
        ref = raw['cases'][name]
        for key in ('atom', 'spin', 'ngrid', 'level', 'charges', 'core', 'electrons', 'direction'):
            assert row[key] == ref[key]
        assert abs(row['e_d3']-ref['e_d3']) < 1.e-12
        assert abs(row['energy']-ref['energy']) < 2.e-7
        np.testing.assert_allclose(row['gradient'], diag['cases'][name]['both'], atol=1.e-7, rtol=0)
        np.testing.assert_allclose(_differences(row), row['analytic'], atol=8.e-5, rtol=0)


def test_finer_quadrature():
    data = _archive('tzvp_cuda')
    assert data['basis'] == 'def2-tzvp' and data['device'] == 'cuda'
    assert data['cases'].keys() == {'HI-3', 'CdH-3'}
    for row in data['cases'].values():
        assert row['ngrid'] > 30000 and row['level'] == 3
        np.testing.assert_allclose(_differences(row), row['analytic'], atol=1.e-5, rtol=0)


def test_hessian_and_dipole_derivative():
    for name in ('HI-1', 'CdH-1'):
        rows = [_archive(f'hessian_{device}')['cases'][name] for device in ('cpu', 'cuda')]
        for row in rows:
            assert row['response_residual'] < 1.e-7
            for key in ('reciprocity_error', 'translation_error', 'charge_error'):
                assert row[key] < 1.e-7
            assert row['d3_max'] > 0
            (d,) = row['directions']
            h = np.einsum('ax,abxy->by', d, row['hessian']).ravel()
            mu = np.einsum('ax,axy->y', d, row['dipole_derivative'])
            assert [r['step'] for r in row['differences']] == [.004, .002, .001]
            for case in row['differences']:
                assert case['min_overlap'] > .9999
                minus, plus = np.asarray(case['samples'])
                numeric = (plus-minus)/(2*case['step'])
                np.testing.assert_allclose(h, numeric[:-3], atol=1.e-5, rtol=0)
                np.testing.assert_allclose(mu, numeric[-3:], atol=5.e-4, rtol=0)
        for key, tol in [('hessian', 1.e-6), ('dipole_derivative', 1.e-5),
                         ('frequency', .003), ('ir_intensity', .001)]:
            np.testing.assert_allclose(rows[0][key], rows[1][key], atol=tol, rtol=0)


def test_native_orca_controls():
    data = _archive('orca7')
    assert data['orca'] == '7.0.0' and data['weight_cut'] == 0.
    for name, electrons in (('HI', 26), ('CdH', 21)):
        row = data['cases'][name+'-2']
        assert row['core'] == 28 and row['electrons'] == electrons
        assert row['displaced_ngrid'] == [[row['ngrid']]*2]
        (step, em, ep), = row['h1_x']
        assert step == .004
        assert abs(row['gradient'][1][0]-(ep-em)/(2*step)) < 1.e-5


def test_tracking_checks_physical_element():
    from electrolites.skala_tda_grad import _similarity
    # Cd(28e core) and all-electron Ca have the same effective charge.
    cd = gto.M(atom='Cd 0 0 0', basis='def2-svp', ecp='def2-svp', verbose=0)
    ca = gto.M(atom='Ca 0 0 0', basis='def2-svp', verbose=0)
    assert cd.atom_charge(0) == ca.atom_charge(0)
    with pytest.raises(ValueError, match='matching atoms'):
        _similarity(*(SimpleNamespace(casida=False, singlet=True, mol=m) for m in (ca, cd)))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('name', ['HI-0', 'CdH-0'])
def test_live_ecp(device, name):
    checkpoint = os.environ.get(f'ELECTROLITES_SKALA_{device.upper()}')
    if not checkpoint:
        pytest.skip('supply the Skala 1.1 checkpoint for live ECP checks')
    from electrolites import skala
    row = _archive('microsoft')['cases'][name]
    m = gto.M(atom=row['atom'], spin=row['spin'], basis='def2-svp',
              ecp={row['atom'].split()[0]: 'def2-svp'}, verbose=0)
    mf = skala.ks(m, checkpoint, level=0, device=device)
    mf.kernel()
    assert mf.converged and abs(mf.e_tot-row['energy']) < 4.e-7
    expect = np.array(_archive('diagnostic')['cases'][name]['both'])
    grad = mf.nuc_grad_method().kernel(atmlst=[1, 0])
    np.testing.assert_allclose(grad, expect[::-1], atol=1.e-6, rtol=0)
