"""Skala moving-nuclei response, dispersion, checkpoint and archive controls."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto
from pyscf.hessian import thermo

from electrolites import _skala, skala
from electrolites.skala_hessian import _dispersion


def _archive(name, family='hessian'):
    path = Path(__file__).parents[1]/'benchmarks/data'/f'skala_{family}_{name}.json'
    return json.loads(path.read_text())


def test_dispersion(monkeypatch):
    """Two-body BJ including the coordination response and both cutoffs."""
    pytest.importorskip('pyscf.dispersion')
    pytest.importorskip('tad_dftd3')
    atoms = 'C 0 0 0; H .2 .4 1; O 0 .3 -1; F 1.5 0 .1'
    mol = gto.M(atom=atoms, verbose=0)
    h = _dispersion(mol)
    xyz = mol.atom_coords()
    np.testing.assert_allclose(h.sum(0), 0., atol=1.e-15)
    np.testing.assert_allclose(h, h.transpose(1, 0, 3, 2), atol=1.e-15)
    step = .0001
    for v in np.eye(xyz.size).reshape(-1, *xyz.shape):
        grads = []
        for sign in (-1, 1):
            shifted = mol.set_geom_(xyz+sign*step*v, unit='Bohr', inplace=False)
            grads.append(skala._d3(shifted, True)['gradient'])
        expected = (grads[1]-grads[0])/(2*step)
        np.testing.assert_allclose(np.einsum('ax,abxy->by', v, h), expected, rtol=0, atol=3.e-10)
    for distance in (40., 60.):
        mol = gto.M(atom=f'C 0 0 0; C 0 0 {distance}', unit='Bohr', verbose=0)
        with pytest.raises(ValueError, match='cutoff'):
            _dispersion(mol)
    mol = gto.M(atom='C 0 0 0; C 0 0 55', unit='Bohr', verbose=0)
    assert abs(_dispersion(mol)).max() > 1.e-12
    monkeypatch.setattr(skala, '_d3', lambda *_: dict(energy=1., gradient=0.))
    with pytest.raises(RuntimeError, match='differs'):
        _dispersion(mol)


@pytest.mark.parametrize('atom', ['Li 0 .1 0', 'He 0 .1 .2; H .2 -.1 1', 'Xe 0 0 0; H 1.6 .1 .2'])
def test_charge_sum_rule(monkeypatch, atom):
    torch = pytest.importorskip('torch')

    class Model:
        def get_exc(self, f):
            r = f['grid_coords']-f['coarse_0_atomic_coords'][0]
            value = f['density'].square()+f['kin']*.1+f['grad'].square().sum(1)
            return .0001*(f['grid_weights']*value*(-r.square().sum(1)).exp()).sum()

    monkeypatch.setattr(_skala, 'load', lambda *_: (Model(), torch.device('cpu')))
    heavy = atom.startswith('Xe')
    mol = gto.M(atom=atom, charge=1, basis='def2-svp' if heavy else '6-31g',
                ecp={'Xe': 'def2-svp'} if heavy else {}, verbose=0)
    mf = skala.ks(mol, None, level=0, with_d3=False)
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-8
    mf.kernel()
    assert mf.converged
    if mol.natm == 1:
        hess = mf.Hessian()
        h = hess.kernel()
        np.testing.assert_allclose(h, 0., atol=1.e-12)
        with pytest.raises(ValueError, match='at least two atoms'):
            hess.ir()
        apt = hess.dipole_derivative
    else:
        out = mf.ir(tol=1.e-10)
        apt = out['dipole_derivative']
        assert len(out['frequency']) == 1 and out['response_residual'] < 1.e-9
        if heavy:
            assert mol.atom_charge(0) == 26
            g = mf.nuc_grad_method().kernel()
            step = .0001
            dr = np.zeros((2, 3))
            dr[1, 0] = step
            scan = mf.nuc_grad_method().as_scanner()
            ep, gp = scan(mol.set_geom_(mol.atom_coords()+dr, unit='Bohr', inplace=False))
            assert scan.converged
            em, gm = scan(mol.set_geom_(mol.atom_coords()-dr, unit='Bohr', inplace=False))
            assert scan.converged
            assert abs((ep-em)/(2*step)-g[1, 0]) < 1.e-6
            np.testing.assert_allclose((gp-gm)/(2*step), out['hessian'][1, :, 0], atol=2.e-6, rtol=0)
    np.testing.assert_allclose(apt.sum(0), np.eye(3), atol=1.e-9, rtol=0)


def _finite_differences(record):
    """Rows alternate -h and +h, with all gradient components preceding the dipole."""
    assert [r['step'] for r in record['differences']] == [.004, .002, .001]
    directions = np.asarray(record['directions'])
    approx = []
    for pair in record['differences']:
        assert pair['min_overlap'] > .9998
        samples = np.asarray(pair['samples'])
        assert samples.shape == (2*len(directions), 3*directions.shape[1]+3)
        approx.append((samples[1::2]-samples[::2])/(2*pair['step']))
    return directions, np.array(approx)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_independent_curvature(device):
    ref = _archive('microsoft')
    calc = _archive(device)
    assert ref['reference'] and not calc['reference'] and calc['device'] == device
    assert ref['basis'] == calc['basis'] == 'def2-svp'
    assert ref['cases'].keys() == {'water-0', 'water-1', 'amidogen-0', 'amidogen-1', 'carbon-0'}
    for name, record in ref['cases'].items():
        row = calc['cases'][name]
        assert all(record[k] == row[k] for k in ('atom', 'spin', 'ngrid', 'level'))
        h = np.asarray(row['hessian'])
        apt = np.asarray(row['dipole_derivative'])
        d, diff = _finite_differences(record)
        mol = gto.M(atom=row['atom'], spin=row['spin'], verbose=0)
        n = mol.natm
        if row['level'] == 0:
            np.testing.assert_array_equal(d.reshape(3*n, -1), np.eye(3*n))
        # Richardson with .002/.001 bohr. Check each raw difference as well.
        ext = (4*diff[2]-diff[1])/3
        predicted = np.hstack((np.einsum('tax,abxy->tby', d, h).reshape(len(d), -1),
                               np.einsum('tax,axy->ty', d, apt)))
        np.testing.assert_allclose(ext[:, :-3], predicted[:, :-3], atol=4.e-5, rtol=0)
        np.testing.assert_allclose(ext[:, -3:], predicted[:, -3:], atol=2.e-4, rtol=0)
        if name == 'carbon-0':
            np.testing.assert_allclose(diff, 0., atol=1.e-10)
            np.testing.assert_allclose(predicted, 0., atol=1.e-10)
            continue
        assert abs(row['energy']-record['energy']) < 1.e-7
        np.testing.assert_allclose(row['gradient'], record['gradient'], atol=3.e-7, rtol=0)
        limits = ([.009, .003, .0007] if name == 'amidogen-1' else [.0004, .00015, .00015])
        for approx, atol in zip(diff, limits):
            np.testing.assert_allclose(approx, predicted, rtol=0, atol=atol)
        if row['level'] == 0:
            # Independently project a gradient-difference Hessian and dipole
            # slopes, without using the Electrolites modes or derivatives.
            hnum = ext[:, :-3].reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
            modes = thermo.harmonic_analysis(mol, .5*(hnum+hnum.transpose(1, 0, 3, 2)),
                                             mass=mol.atom_mass_list(isotope_avg=True))
            dip = np.einsum('max,axy->my', modes['norm_mode'], ext[:, -3:].reshape(n, 3, 3))
            intensities = 974.880127*np.einsum('my,my->m', dip, dip)
            np.testing.assert_allclose(row['frequency'], modes['freq_wavenumber'], atol=.05, rtol=0)
            np.testing.assert_allclose(row['ir_intensity'], intensities, atol=.01, rtol=0)


def test_grid_and_device_agreement():
    cpu, cuda = [_archive(d)['cases'] for d in ('cpu', 'cuda')]
    assert len(cpu) == 5 and len(cuda) == 15
    for key, row in cuda.items():
        assert 0 <= row['response_residual'] < 3.e-7
        for name in ('reciprocity_error', 'translation_error', 'charge_error', 'xc_skew'):
            assert row[name] < 3.e-7
        if key == 'carbon-0':
            assert row['d3_max'] == 0
            continue
        assert row['d3_max'] > 2.e-5
        h, apt = np.asarray(row['hessian']), np.asarray(row['dipole_derivative'])
        np.testing.assert_array_equal(h, h.transpose(1, 0, 3, 2))
        np.testing.assert_allclose(h.sum(0), 0., atol=2.e-7)
        np.testing.assert_allclose(apt.sum(0), 0., atol=3.e-7)
        if key in cpu:
            # Validate the level 1 open-shell difference with the
            # independent electric-field route below.
            apt_tol = 1.e-6 if key == 'amidogen-1' else 3.e-7
            for name, tol in (('hessian', 3.e-7), ('dipole_derivative', apt_tol),
                              ('frequency', .002), ('ir_intensity', .0002)):
                np.testing.assert_allclose(row[name], cpu[key][name], atol=tol, rtol=0)
    for name in ('water', 'amidogen'):
        rows = [cuda[f'{name}-{level}'] for level in range(7)]
        assert np.all(np.diff([row['ngrid'] for row in rows]) > 0)
        # Dense-grid changes remain measurable. Device agreement is a
        # separate validation from quadrature convergence.
        freq = np.array([row['frequency'] for row in rows])
        assert np.max(abs(freq[0]-freq[-1])) > 250.
        assert 1. < np.max(abs(freq[-2]-freq[-1])) < 8.


@pytest.mark.parametrize('name', ['water', 'amidogen'])
def test_field_reciprocity(name):
    nuclear, field = [], []
    for device in ('cpu', 'cuda'):
        row = _archive(device)['cases'][f'{name}-1']
        data = _archive(device, 'mixed')
        assert data['device'] == device and data['level'] == 1
        check = data['cases'][name]
        assert abs(row['energy']-check['energy']) < 1.e-10
        assert check['residual'] < 1.e-7 and check['charge_error'] < 2.e-7
        nuclear.append(np.asarray(row['dipole_derivative']))
        field.append(np.asarray(check['apt']))
        np.testing.assert_allclose(nuclear[-1], field[-1], atol=1.e-7, rtol=0)

    # Compare *signed* cross-device differences in both reciprocal solves.
    dn, df = nuclear[1]-nuclear[0], field[1]-field[0]
    np.testing.assert_allclose(dn, df, atol=1.e-7, rtol=0)
    controls = check['sensitivity']
    assert controls['dm_max'] < 2.e-8 and controls['nuclear_residual'] < 1.e-7

    def estimate(key):
        row = controls[key]
        return np.asarray(row['direct_apt'])+np.asarray(row['kernel_apt'])

    np.testing.assert_allclose(estimate('separate'), df, atol=1.e-7, rtol=0)
    if name == 'amidogen':
        # Evaluating at different SCF densities dominates the discrepancy.
        assert abs(df[0, 0, 0]) > 6.e-7
        assert abs(estimate('common')[0, 0, 0]) < 5.e-8


def test_carbon_orientation():
    cases = []
    for device in ('cpu', 'cuda'):
        path = Path(__file__).parents[1]/'benchmarks/data'/f'skala_carbon_{device}.json'
        record = json.loads(path.read_text())
        assert record['device'] == device and record['spin'] == 2
        cases.append(record['cases'])
    cpu, cuda = cases
    # A free-start carbon can choose another orientation or fail to
    # converge altogether. Keep that failure separate from controlled starts.
    assert not cuda['3']['default']['converged'] and cuda['3']['default']['energy'] is None
    assert abs(cpu['0']['default']['energy']-cuda['0']['default']['energy']) > 4.e-5
    for level in ('0', '1', '3'):
        for seed in ('100', '110', '111'):
            axis = np.array(list(seed), dtype=float)
            for dataset in cases:
                row = dataset[level][seed]
                assert row['converged'] and row['gap'] > .01
                assert 2. < row['s2'] < 2.02
                assert abs(np.dot(row['axis'], axis)/np.linalg.norm(axis)) > .999999
            for quantity in ('seed_xc', 'energy'):
                assert abs(cpu[level][seed][quantity]-cuda[level][seed][quantity]) < 1.e-7
    for dataset in cases:
        def spread(level, quantity):
            return np.ptp([dataset[level][seed][quantity] for seed in ('100', '110', '111')])
        assert spread('0', 'seed_non_xc') < 1.e-12
        assert spread('0', 'seed_xc') > .0003
        assert spread('0', 'energy') > .0002
        assert spread('3', 'energy') < .000006


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('name', ['water', 'amidogen', 'carbon'])
def test_checkpoint_hessian(name, device):
    checkpoint = os.environ.get(f'ELECTROLITES_SKALA_{device.upper()}')
    if not checkpoint:
        pytest.skip(f'set ELECTROLITES_SKALA_{device.upper()} to the 1.1 checkpoint')
    archive = _archive(device)
    row = archive['cases'][f'{name}-0']
    mol = gto.M(atom=row['atom'], basis=archive['basis'], spin=row['spin'], verbose=0)
    mf = skala.ks(mol, checkpoint, level=0, device=device)
    mf.conv_tol_grad = 1.e-7
    dm = None
    if mol.natm == 1:
        from benchmarks.skala_carbon import _orbitals
        core, p, _ = _orbitals(mol)
        dm = np.stack([core+p[:, :2] @ p[:, :2].T, core])
    mf.kernel(dm0=dm)
    assert mf.converged
    driver = mf.Hessian()
    h = driver.kernel()
    np.testing.assert_allclose(h, row['hessian'], atol=5.e-7, rtol=0)
    np.testing.assert_allclose(driver.dipole_derivative, row['dipole_derivative'],
                               atol=5.e-7, rtol=0)
    assert driver.response_residual < 1.e-6
    if mol.natm > 1:
        ir = driver.ir()
        np.testing.assert_allclose(ir['frequency'], row['frequency'], atol=.01, rtol=0)
        np.testing.assert_allclose(ir['ir_intensity'], row['ir_intensity'], atol=.001, rtol=0)
