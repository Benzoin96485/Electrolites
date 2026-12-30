"""DRACO reference data, charge providers and the complete molecular interface."""
from io import BytesIO
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.solvent import smd

from benchmarks.draco_compare import cds_control, compare, molecule, reference, solve, values
from benchmarks.draco_fd import check
from benchmarks.draco_orca import cases, deck
from electrolites import _draco_external as external, draco, draco_data, drop, moist


@pytest.fixture
def archive():
    path = draco_data.archive_path()
    if not path.is_file() and not os.getenv('ELECTROLITES_DRACO_DATA'):
        pytest.skip('optional DRACO v1.0.0 data')
    return path


def required(name):
    if not os.getenv('ELECTROLITES_'+name):
        pytest.skip('optional ELECTROLITES_'+name)
    return external.program(None, name)


def test_user_data(tmp_path, monkeypatch):
    monkeypatch.delenv('ELECTROLITES_DRACO_DATA', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    path = draco_data.archive_path()
    assert path.parent.parent == tmp_path
    # The missing-file path never attempts a download.
    monkeypatch.setattr(draco_data, 'urlopen', lambda *a, **kw: pytest.fail('network'))
    with pytest.raises(FileNotFoundError, match='--download'):
        draco.Draco.from_archive()
    path.parent.mkdir()
    path.write_bytes(b'unverified')
    with pytest.raises(ValueError, match='SHA256'):
        draco_data.download()
    assert path.read_bytes() == b'unverified'
    path.unlink()
    monkeypatch.setattr(draco_data, 'urlopen', lambda *a, **kw: BytesIO(b'bad bytes'))
    with pytest.raises(ValueError, match='SHA256'):
        draco_data.download()
    assert not path.exists()
    with pytest.raises(ValueError, match='missing'):
        draco_data._array('foo(1) = [ 5 ]', 'bar')
    with pytest.raises(ValueError, match='incomplete'):
        draco_data._array('foo(3) = [ 5, 1 ]', 'foo')
    raw = draco_data._array('foo(3) = [ 5.0_wp, & ! 3\n 1, smdstub ]', 'foo')
    assert np.isnan(raw[[0, 3]]).all()
    np.testing.assert_array_equal(raw[1:3], [5, 1])


def test_external_options(monkeypatch):
    for name in ('XTB', 'DRACO'):
        monkeypatch.delenv('ELECTROLITES_'+name, raising=False)
        with pytest.raises(FileNotFoundError, match='ELECTROLITES_'+name):
            external.program(None, name)
    with pytest.raises(FileNotFoundError, match='unavailable'):
        external.program('no-such-binary')
    with pytest.raises(ValueError, match='mapping'):
        draco.ExternalDraco(solvent='benzene')
    with pytest.raises(ValueError, match='positive'):
        draco.ExternalDraco(timeout=0.)
    with pytest.raises(ValueError, match='positive'):
        draco.Draco.from_archive(charges='ceh', step=np.nan)
    with pytest.raises(ValueError, match='choose'):
        draco.Draco.from_archive(charges='eeq', xtb='x')
    with pytest.raises(ValueError, match='C-PCM'):
        draco.Draco.from_archive(model='unavailable')
    with pytest.raises(ValueError, match='supplies its own'):
        draco.attach(None, data='x', executable='y')
    with pytest.raises(ValueError, match='even'):
        external.XTBCharges('x', .001)(np.array([1]), np.zeros((1, 3)), 0)
    with pytest.raises(ValueError, match='integer'):
        external.XTBCharges('x', .001)(np.array([1]), np.zeros((1, 3)), 1.5)
    mol = gto.M(atom='H 0 0 0', spin=1, verbose=0)
    with pytest.raises(NotImplementedError, match='spin'):
        draco.ExternalDraco(charges='ceh', executable='python')(mol)


def test_parse():
    s = '  AtomRadii( 1, 1.211 )\nAtomRadii(0, 1.000000001e+00)'
    np.testing.assert_allclose(external.parse(s, 2)*nist.BOHR, [1.000000001, 1.211], atol=1.e-14)
    for invalid in ('', 'AtomRadii(0, 1.22)', s+'\n'+s, s.replace('1.211', '-1'),
                    s.replace('1.211', 'nan'), s.replace(' 1,', ' 3,')):
        with pytest.raises(ValueError, match='DRACO'):
            external.parse(invalid, 2)


def test_ceh_lazy_jacobian(monkeypatch):
    z, x = np.array([1, 8, 1]), np.arange(9.).reshape(3, 3)
    dirs, q = [], [.2, -.4, .2]
    jac = np.arange(27.).reshape(3, 3, 3)

    def run(cmd, cwd, **kw):
        path = Path(cwd)
        dirs.append(path)
        assert (path/'solute.xyz').is_file()
        assert kw['env']['OMP_NUM_THREADS'] == '1'
        np.savetxt(path/'ceh.charges', q)
        if 'grad' in cmd:
            np.savetxt(path/'ceh.charges.numgrad', jac.ravel())
        return SimpleNamespace(returncode=0, stdout='normal termination of xtb')

    monkeypatch.setattr(external.subprocess, 'run', run)
    charges, pull = external.XTBCharges('dummy', .001)(z, x, 0)
    np.testing.assert_array_equal(charges, q)
    assert len(dirs) == 1
    for i in range(3):
        np.testing.assert_array_equal(pull(np.eye(3)[i]), jac[i])
    assert len(set(dirs)) == len(dirs) == 2
    assert all(not p.exists() for p in dirs)
    q[1] = -.2
    with pytest.raises(ValueError, match='charges'):
        external.XTBCharges('dummy', .001)(z, x, 0)


def test_provider_failures(monkeypatch):
    def run(*args, **kw):
        return SimpleNamespace(returncode=1, stdout='intentional')

    monkeypatch.setattr(external.subprocess, 'run', run)
    mol = molecule(reference()['eeq-cpcm-water-water'])
    with pytest.raises(RuntimeError, match='intentional'):
        draco.ExternalDraco(executable='python')(mol)
    with pytest.raises(RuntimeError, match='intentional'):
        external.XTBCharges('x', .001)(mol.atom_charges(), mol.atom_coords(), 0)


def test_controls_and_soln():
    original = list(smd.solvent_db['dimethylsulfoxide'])
    for charges, n in (('eeq', 48), ('ceh', 20)):
        first = reference(charges)
        controls = reference(charges, controls=True)
        assert set(first) == dict(cases(charges)).keys() and len(first) == n
        assert set(controls) == dict(cases(charges, controls=True)).keys()
        for key, item in first.items():
            tight = controls[key]
            assert tight['radii'] == item['radii'] and tight['points'] == item['points']
            assert 'ConvCheckMode 0' in deck(tight)
            assert ('gradient' in tight) == (charges == 'eeq')
            assert abs(tight['energy']-item['energy']) < 4e-11
            if 'gradient' in item:
                assert np.max(abs(np.array(tight['gradient'])-item['gradient'])) < 9.e-7
            if key+'-soln' not in controls:
                continue
            other = controls[key+'-soln']
            assert deck(other).replace(' soln 1.4783', '') == deck(tight)
            assert tight['soln'] == 1.417 and other['soln'] == original[0] == 1.4783
            assert tight['soln25'] == other['soln25'] == 1.4773
            assert tight['radii'] == other['radii'] and tight['dielectric'] == other['dielectric']
            delta = other['energy']-tight['energy']
            assert abs(delta - (other['cds']-tight['cds'])) < 2.e-12
            mol = molecule(tight)
            e0, g0 = cds_control(mol, tight)
            e1, g1 = cds_control(mol, other)
            assert abs(e1-e0-delta) < 2.e-9
            if 'gradient' in tight:
                dg = np.array(other['gradient'])-tight['gradient']
                assert np.max(abs(dg-(g1-g0))) < 5.e-9
    assert list(smd.solvent_db['dimethylsulfoxide']) == original


def test_callback_and_cavity():
    item = reference()['eeq-cpcm-water-water']
    mol = molecule(item, 'sto-3g')
    seen = []

    def callback(m, *, gradient=False):
        seen.append((m, gradient))
        return dict(energy=.02, **(dict(gradient=np.zeros((m.natm, 3))) if gradient else {}))

    sol = moist.Continuum(mol, nonelectrostatic=callback)
    assert sol._terms()['energy'] == .02
    assert sol._terms(True)['gradient'].shape == (3, 3)
    sol._terms()
    sol._terms(True)
    assert seen == [(mol, False), (mol, True)]
    moved = mol.set_geom_(mol.atom_coords()*1.01, unit='Bohr', inplace=False)
    sol.reset(moved)
    assert sol.cds is None
    sol._terms()
    assert seen[-1] == (moved, False)
    with pytest.raises(ValueError, match='per-atom'):
        drop.for_molecule(mol, method='ISWIG', width_table='jpcb2005')
    with pytest.raises(ValueError, match='ISWIG'):
        moist.attach(scf.RHF(mol), radii=object(), switch_cutoff=1.e-7)
    with pytest.raises(ValueError, match='switch_cutoff'):
        drop.spheres(mol.atom_coords(), item['radii'], switch_cutoff=0.)
    with pytest.raises(ValueError, match='width_table'):
        moist.attach(scf.RHF(mol), cavity='ISWIG', radii=object(), width_table='other')


def test_archive_and_tables(archive, monkeypatch, tmp_path):
    data = archive.read_bytes()
    monkeypatch.setattr(draco_data, 'urlopen', lambda *a, **kw: BytesIO(data))
    new = tmp_path/'cache'/'archive'
    assert draco_data.download(new) == new
    assert new.read_bytes() == data
    table = tmp_path/'data.f90'
    table.write_text(draco_data._read(new))
    saved = draco_data.parameters('smd', False, table)
    saved[1][8] = -1.
    for method in ('smd', 'cpcm', 'cosmo'):
        for water in (True, False):
            for q in ('eeq', 'ceh'):
                params, base = draco_data.parameters(method, water, table, q)
                assert set(params) == set(draco.SCALED)
                assert len(params[8]) == (3 if water else 4)
                assert np.isfinite(base[list(params)]).all()
                if method == 'smd':
                    assert base[8]*nist.BOHR == pytest.approx(1.52, abs=1e-8)
    mf = scf.RHF(molecule(reference()['eeq-cpcm-water-water']))
    with pytest.raises(ValueError, match='CDS'):
        draco.attach(mf, 'h2o', 'smd', nonelectrostatic='water')
    solvent = draco.attach(mf, 'h2o', 'C-PCM').with_solvent
    assert solvent.eps == smd.solvent_db['water'][5]
    assert solvent.lebedev_order == 23 and solvent.point_potential


@pytest.mark.parametrize('charges', ['eeq', 'ceh'])
def test_radii_vs_archive(charges, archive):
    if charges == 'ceh':
        required('XTB')
    for name, case in reference(charges).items():
        mol = molecule(case)
        provider = draco.Draco.from_archive(case['solvent'], case['model'], charges=charges)
        actual, _ = provider(mol)
        assert np.max(abs(actual-case['radii'])) < 5.e-8, name
        if charges == 'ceh':
            q, _ = provider.charges(mol.atom_charges(), mol.atom_coords(), mol.charge)
            assert np.max(abs(q-case['ceh'])) < 2.e-8, name
        surface = drop.spheres(mol.atom_coords(), actual, points=194,
                               width_table='jpcb2005', switch_cutoff=1.e-7)
        assert len(surface['area']) == case['points'], name


def test_charge_response(archive):
    required('XTB')
    case = reference('ceh')['ceh-cpcm-water-formate']
    mol = molecule(case)
    x = mol.atom_coords()
    charges = draco.Draco.from_archive(charges='ceh').charges
    _, pull = charges(mol.atom_charges(), x, -1)
    v = np.random.default_rng(13).normal(size=x.shape)
    v /= np.linalg.norm(v)
    h = .002
    qp, qm = (charges(mol.atom_charges(), x+s*h*v, -1)[0] for s in (1., -1.))
    for row, slope in zip(np.eye(mol.natm), (qp-qm)/(2.*h)):
        assert abs(np.sum(pull(row)*v)-slope) < 1.e-5
    assert np.max(abs(pull(np.ones(mol.natm)))) < 2.1e-6


@pytest.mark.parametrize('key', ['eeq-cpcm-water-amino', 'eeq-smd-dmso-formate',
                                 'ceh-smd-acetonitrile-ammonium'])
def test_molecular_reference(key, archive):
    charges = key[:3]
    if charges == 'ceh':
        required('XTB')
    keys = reference(charges, controls=True)
    case = keys.get(key+'-soln', keys[key])
    mol = molecule(case)
    data = values(solve(mol, case, matched=True))
    diff = compare(mol, case, data)
    assert diff['points'] == 0
    assert abs(diff['energy']) < 6.e-9
    assert abs(diff['dielectric']) < 1.e-8
    assert abs(diff['cds']) < 3.e-9
    if charges == 'eeq':
        assert diff['gradient'] < 3.e-7
        assert data['balance'] < 1.e-9
    else:
        assert data['balance'] < 2.e-7


@pytest.mark.parametrize('key', ['eeq-smd-dmso-formate', 'ceh-cpcm-acetonitrile-ammonium'])
def test_directional(key, archive):
    if key.startswith('ceh'):
        required('XTB')
    item = reference(key[:3])[key]
    result = check(item)
    assert max(map(abs, result['errors'])) < (2.e-7 if key.startswith('ceh') else 6.e-8)


def test_rebuild(archive):
    item = reference()['eeq-smd-acetonitrile-water']
    mol = molecule(item, 'sto-3g')
    original = solve(mol, item, matched=True)
    scanner = original.as_scanner()
    assert scanner.as_scanner() is scanner
    assert scanner.with_solvent is not original.with_solvent
    moved = mol.set_geom_(mol.atom_coords()*1.05, unit='Bohr', inplace=False)
    fresh = solve(moved, item, matched=True)
    assert scanner(moved) == pytest.approx(fresh.e_tot, abs=2.e-10)
    assert abs(fresh.e_tot-original.e_tot) > 1.e-5
    grad_scanner = original.nuc_grad_method().as_scanner()
    energy, grad = grad_scanner(moved)
    assert energy == pytest.approx(fresh.e_tot, abs=2.e-10)
    assert np.max(abs(grad-fresh.nuc_grad_method().kernel())) < 1.e-7
    for model, expected in ((scanner, moved), (original, mol)):
        s = model.with_solvent
        assert np.max(abs(s._host['R_J']-s.radii(expected)[0])) < 1.e-12
        assert s._terms()['energy'] == pytest.approx(
            draco.smd(expected, item['solvent'])['e_cds'], abs=1.e-12)


def test_standalone(archive):
    required('DRACO')
    item = reference()['eeq-smd-dmso-formate']
    mol = molecule(item)
    for method in ('cpcm', 'cosmo', 'smd'):
        for solvent in ('water', 'methanol', 'acetonitrile', 'dmso'):
            r, a = draco.Draco.from_archive(solvent, method)(mol)
            s, b = draco.ExternalDraco(solvent, method)(mol)
            assert np.max(abs(r-s)) < 5.e-8
            if solvent == 'dmso' and method == 'smd':
                for unit in np.eye(mol.natm):
                    assert np.max(abs(a(unit)-b(unit))) < 2.e-7
                with pytest.raises(ValueError, match='one finite'):
                    b(np.nan)
    result = check(reference('ceh')['ceh-cpcm-water-water'], standalone=True, basis='sto-3g')
    assert max(map(abs, result['errors'])) < 7.e-8


def test_iodine_cds_uses_atomic_numbers():
    """The C-PCM potential and the SMD elemental parameters need different charges."""
    cases_i = reference(iodine=True)
    assert len(cases_i) == 9
    for item in cases_i.values():
        if item['model'] != 'smd':
            continue
        mol = molecule(item)
        assert mol.atom_charges()[1] == 25
        n = mol.nelectron
        e, g = cds_control(mol, item)
        assert abs(e-item['cds']) < 2.e-9
        # The same element positions supplied without ECP data to CDS.
        all_electron = molecule(dict(item, ecp={}))
        assert all_electron.atom_charges()[1] == 53
        expected, deriv = cds_control(all_electron, item)
        assert e == pytest.approx(expected, abs=1.e-13)
        np.testing.assert_allclose(g, deriv, rtol=0., atol=1.e-12)
        assert mol.nelectron == n and mol.atom_charges()[1] == 25
    ghost = gto.M(atom='He 0 0 0; ghost-O 0 0 1', verbose=0)
    with pytest.raises(ValueError, match='ghost'):
        draco.smd(ghost, 'water')


def test_iodine_molecular(archive):
    item = reference(iodine=True)['eeq-smd-water-ch3i']
    mol = molecule(item)
    data = values(solve(mol, item, matched=True))
    diff = compare(mol, item, data)
    assert diff['points'] == 0
    assert diff['radii'] < 4.e-8
    assert abs(diff['energy']) < 3.e-9
    assert diff['gradient'] < 8.e-8
    assert mol.atom_charges()[1] == 25
