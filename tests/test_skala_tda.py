"""Independent TDA energy slopes, spin-adapted channels and state diagnostics."""
import json
import os
from pathlib import Path

import numpy as np
from pyscf import gto
import pytest

from electrolites import skala


def _data(key):
    path = Path(__file__).parents[1]/'benchmarks/data'/f'skala_tda_{key}.json'
    return json.loads(path.read_text())


def _deltas(root):
    """Rows of field and geometry derivatives of E0, E0 + omega and omega."""
    ground = np.r_[-np.array(root['ground_dipole']), np.ravel(root['ground_gradient'])]
    total = np.r_[-np.array(root['dipole']), np.ravel(root['gradient'])]
    excited = np.r_[-np.array(root['difference_dipole']), np.ravel(root['excitation_gradient'])]
    np.testing.assert_allclose(total, ground+excited, atol=1.e-14, rtol=0)
    return np.stack([ground, total, excited])


@pytest.mark.parametrize('prefix', ['', 'svp_'])
def test_tda_devices(prefix):
    cpu, gpu = [_data(prefix+d)['cases'] for d in ('cpu', 'cuda')]
    assert cpu.keys() == gpu.keys() == {'water', 'amidogen'}
    for name in cpu:
        channels = {'unrestricted'} if name == 'amidogen' else {'singlet', 'triplet'}
        assert cpu[name]['channels'].keys() == gpu[name]['channels'].keys() == channels
        for channel in channels:
            left, right = [d[name]['channels'][channel] for d in (cpu, gpu)]
            np.testing.assert_allclose(left['energies'], right['energies'], atol=1.e-7, rtol=0)
            for i in range(2):
                a, b = left['roots'][i], right['roots'][i]
                for root in a, b:
                    assert root['state'] == i+1 and root['root_gap'] > .001
                    assert root['residual'] < 3.e-7 and root['energy_error'] < 3.e-8
                    assert root['translation_error'] < 1.e-7
                    assert max(root['nuclear_residual'], root['field_residual']) < 1.e-6
                delta = abs(_deltas(a)-_deltas(b))
                assert delta[:, :3].max() < 1.5e-6
                assert delta[:, 3:].max() < 6.e-7


def _check_samples(reference, calc, name):
    """Replay independent energy calculations including the nuclear field term."""
    assert calc['atom'] == reference['atom'] and calc['ngrid'] == reference['ngrid']
    np.testing.assert_allclose(calc['ground_energy'], reference['ground_energy'], atol=1.e-7, rtol=0)
    directions = np.asarray(reference['directions'])
    field = np.linalg.norm(directions[:, :3], axis=1) > 0.
    np.testing.assert_allclose(directions @ directions.T, np.eye(len(field)), atol=1.e-14)
    assert np.array_equal(field, np.arange(len(field)) < (3 if len(field) == 12 else 1))
    for channel, roots in calc['channels'].items():
        bare = reference['channels'][channel]
        np.testing.assert_allclose(bare['energies'], roots['energies'], atol=1.e-7, rtol=0)
        for i, root in enumerate(roots['roots']):
            expected = directions @ _deltas(root).T
            if 'min_static' in root:
                np.testing.assert_allclose(root['min_static'], bare['lowest'], atol=1.e-7, rtol=0)
            errors = []
            for delta in reference['differences']:
                values = []
                for sample in delta['samples']:
                    point = sample['channels'][channel]
                    assert sample['occupied'] > .999 and abs(point['overlap'][i][i]) > .99
                    assert point['skew'] < 1.e-6 and point['lowest'] > .05
                    e0 = sample['ground_energy']
                    w = point['energies'][i]
                    values.append([e0, e0+w, w])
                values = np.array(values)
                assert values.shape == (2*len(field), 3)
                slope = (values[1::2]-values[::2])/(2*delta['step'])
                errors.append(slope-expected)
            yield (name, channel, i), field, np.array(errors)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_tda_microsoft_all_coordinates(device):
    native = _data(device)['cases']
    reference = _data('microsoft')['cases']
    for name in ('water', 'amidogen'):
        ref = reference[name]
        assert [x['step'] for x in ref['differences']] == [.004, .002, .001]
        np.testing.assert_array_equal(ref['directions'], np.eye(12))
        for key, field, errors in _check_samples(ref, native[name], name):
            assert abs(errors).max() < .003
            coarse, fine = (4*errors[1:]-errors[:-1])/3
            if key == ('amidogen', 'unrestricted', 1):
                # A step of .004 still has appreciable higher-order response.
                assert 1.e-4 < abs(coarse[field]).max() < 1.2e-4
            else:
                assert abs(coarse[field]).max() < 5.e-5
            assert abs(fine[field]).max() < 5.e-5
            assert abs(coarse[~field]).max() < 3.e-5
            assert abs(fine[~field]).max() < 8.e-5


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('name,channel,spin', [
    ('water', 'singlet', True), ('water', 'triplet', False), ('amidogen', 'unrestricted', None)])
def test_checkpoint_tda_gradients(name, channel, spin, device):
    checkpoint = os.environ.get(f'ELECTROLITES_SKALA_{device.upper()}')
    if not checkpoint:
        pytest.skip(f'set ELECTROLITES_SKALA_{device.upper()} to the verified checkpoint')
    data = _data(device)
    row = data['cases'][name]
    mol = gto.M(atom=row['atom'], spin=row['spin'], basis=data['basis'], verbose=0)
    mf = skala.ks(mol, checkpoint, device=device, level=data['level'])
    mf.conv_tol_grad = 1.e-7
    mf.kernel()
    td = mf.TDA()
    td.singlet, td.conv_tol, td.chkfile = spin, 3.e-7, None
    td.kernel(nstates=3)
    driver = td.Gradients()
    for index, ref in enumerate(row['channels'][channel]['roots']):
        result = driver.kernel(state=index+1, with_dipole=True, return_info=True)
        assert result['energy_error'] < 1.e-7 and result['translation_error'] < 1.e-6
        np.testing.assert_allclose(_deltas(result), _deltas(ref), atol=3.e-6, rtol=0)


def test_water_state_character_and_adiabatic_order():
    """Endpoint character and consecutive matches differ along this field path."""
    scan = _data('track_cuda')
    w = np.asarray(scan['energies'])
    change = np.subtract(scan['dipole'][1], scan['dipole'][0])
    field = np.asarray(scan['crossing'])
    np.testing.assert_allclose(field @ change, w[2]-w[1], atol=1.e-15, rtol=0)
    assert .008 < np.linalg.norm(field) < .0081
    assert [t['factor'] for t in scan['samples']] == list(np.arange(.25, 3.01, .25))
    for point in scan['samples']:
        assert max(point['error'], point['local_error']) < 2.e-14
        assert point['occupied'] > .99
        assert [a['state'] for a in point['local']] == [2, 3]
        for i, match in enumerate(point['local'], 1):
            assert match['overlap'] == abs(point['local_overlap'][i][i])
            assert match['overlap'] > .93 and match['margin'] > .1
        factor = point['factor']
        match = point['matches']
        overlap = abs(np.array(point['overlap'])[1:3, 1:3])
        if factor <= .5:
            assert [a['state'] for a in match] == [2, 3]
            assert min(overlap.diagonal()) > .8
        elif factor <= 2.5:
            assert all('ambiguous' in a['error'] for a in match)
            assert overlap.max() < .8
        else:
            assert [a['state'] for a in match] == [3, 2]
            assert min(overlap[::-1].diagonal()) > .8
    predicted = scan['samples'][3]
    assert predicted['energies'][2]-predicted['energies'][1] > .004


def test_nh2_angular_grid_dependence():
    """The root order stays fixed while the angular derivative changes."""
    data = _data('grid_cuda')
    mol = gto.M(atom=data['atom'], spin=data['spin'], verbose=0)
    xyz = mol.atom_coords()
    assert [row['level'] for row in data['cases']] == list(range(4))
    rotation = []
    for level, row in enumerate(data['cases']):
        assert .753 < row['spin_square'] < .755
        if level:
            assert row['matches'] == [1, 2]
            assert min(abs(np.diag(row['overlap'])[:2])) > .9995
        for root in row['roots']:
            for prefix in ('', 'excitation_'):
                angle = np.cross(xyz-xyz.mean(0), root[prefix+'gradient']).sum(axis=0)
                np.testing.assert_allclose(angle, root[prefix+'rotation_gradient'], atol=1.e-13, rtol=0)
        rotation.append(np.max(np.abs([r['excitation_rotation_gradient'] for r in row['roots']]), axis=1))
    assert rotation[1][0] > .08 and rotation[1][1] > .27
    assert max(rotation[2]) < .007 and max(rotation[3]) < .014


def test_tda_orca7_gradient_request():
    from benchmarks.skala_orca_tda_gradient import jobs
    rows = _data('orca7')['cases']
    assert rows.keys() == {'water-tda-0', 'amidogen-tda-0'}
    for key, text, *_ in jobs():
        row = rows[key]
        assert row['input'] == text and 'EnGrad' in text and 'iroot 1 tda true' in text
        assert row['status'] == 25 and not row['normal_termination'] and not row['gradient']
        assert 'not compatible with excited state calculations' in row['warning']


def test_nh2_rotation_slopes():
    data = _data('rotation_cuda')
    row = _data('grid_cuda')['cases'][1]
    assert data['level'] == row['level'] == 1
    np.testing.assert_array_equal(data['generator'], [[0, 0, 1], [0, 0, 0], [-1, 0, 0]])
    reference = np.array([r['excitation_rotation_gradient'][1] for r in row['roots']])
    steps = [.001, .00025, .0000625, .000015625]
    assert [b['step'] for b in data['differences']] == steps
    fixed, moving = [], []
    for b in data['differences']:
        for label, series in (('fixed', fixed), ('moving', moving)):
            lo, hi = b[label]
            for point in lo, hi:
                assert min(abs(np.diag(point['overlap'])[:2])) > .9999
                assert point['occupied'] > .99999 and max(point['residuals']) < 3.e-7
            series.append(np.subtract(hi['energies'], lo['energies'])[:2]/(2*b['step']))
    delta = abs(fixed-reference)
    assert (delta[0] > .005).all() and (delta[0] > delta[1]).all()
    assert (delta[1] > delta[2]).all() and (delta[2] < 8.e-5).all()
    assert (delta[3] > delta[2]).all()  # amplification of energy noise
    assert np.abs(moving).max() < 1.1e-4
