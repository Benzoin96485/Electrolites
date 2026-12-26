"""Self-consistent ALPB with independent energy and derivative controls."""
from collections import Counter
from importlib.util import find_spec
import json

import numpy as np
import pytest
from scipy.constants import Avogadro, R, physical_constants

from benchmarks.gfn_alpb import ARCHIVE, SMALL, cases, molecule
from electrolites import gfn_data, xtb

DATA = json.loads(ARCHIVE.read_text())
ACTIVE = [k.split('/')[1] for k, r in DATA.items()
          if k.startswith('solv/') and r['status'] != 'unrecognized']


@pytest.fixture
def gfn():
    for pkg in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4', 'dftd3'):
        if find_spec(pkg) is None:
            pytest.skip('install electrolites[gfn]')
    if not gfn_data.archive_path().is_file():
        pytest.skip('run python -m electrolites.gfn_data --download for ALPB data')
    from electrolites.gfn import GFN
    return GFN


def test_orca_startup_boundary():
    assert set(DATA) == {f'{g}/{m}_{n}_{s}' for g, m, n, s in cases()}
    assert Counter(v['status'] for k, v in DATA.items() if k.startswith('solv/')) == {
        'ok': 100, 'unrecognized': 4, 'startup failure': 25}
    assert Counter(v['status'] for k, v in DATA.items() if k.startswith('startup/')) == {
        'ok': 174, 'startup failure': 62, 'zero valence': 16, 'post-SCF failure': 4}
    for g, m, n, s in cases():
        r = DATA[f'{g}/{m}_{n}_{s}']
        if g == 'solv':
            expected = ('unrecognized' if s == 'ether' else
                        'startup failure' if m == 'spGFN1' and n == 'cuhp' else 'ok')
        else:
            atoms = 1+SMALL[n][2].count(';')
            expected = 'ok'
            if n in ('mg2p', 'na1'):
                expected = 'zero valence'
            elif s and (atoms == 1 or atoms == 2 and m.endswith('1')):
                expected = 'startup failure'
            elif n == ('he' if m.endswith('1') else 'h'):
                expected = 'post-SCF failure'
        assert r['status'] == expected
        assert ('energy' in r) == (expected == 'ok')


@pytest.mark.parametrize('key', ACTIVE)
def test_solvent_orca(gfn, key):
    method, name, solvent = key.split('_')
    r = DATA['solv/'+key]
    sp = method.startswith('sp')
    mol = molecule('solv', name)
    a = gfn(mol, int(method[-1]), solvent=solvent, spin_polarized=sp).run()
    assert a.converged and abs(sum(a.components.values())-a.e_tot) < 1.e-13
    grad = a.gradient()
    np.testing.assert_allclose(grad.sum(axis=0), 0., atol=5.e-12)
    assert abs(sum(a.charges)-mol.charge) < 1.e-10
    if r['status'] == 'ok':
        assert abs(a.e_tot-r['energy']) < 1.e-8
        np.testing.assert_allclose(grad, r['gradient'], atol=3.e-8, rtol=0)
        pop = np.asarray(r['populations'])
        np.testing.assert_allclose(a.charges, pop[:, 0], atol=7.e-7, rtol=0)
        if sp:
            np.testing.assert_allclose(a.spins, pop[:, 1], atol=1.e-6, rtol=0)
    else:
        assert method == 'spGFN1' and name == 'cuhp'
        assert np.isfinite(grad).all()


@pytest.mark.parametrize('key', ACTIVE)
def test_solvent_tblite(gfn, key):
    lib = pytest.importorskip('tblite.library')
    if lib.get_version() < (0, 8, 0):
        pytest.skip('requires tblite >= 0.8')
    method, name, solvent = key.split('_')
    sp = method.startswith('sp')
    i = int(method[-1])
    mol = molecule('solv', name)
    expansion = 'shared' if i == 1 else 'separate'
    a = gfn(mol, i, solvent=solvent, expansion=expansion, spin_polarized=sp).run()
    b = xtb.run(mol, i, model='alpb', solvent=solvent, grad=True,
                spin_polarized=sp, accuracy=1.e-4)
    assert abs(a.e_tot-b.energy) < 3.e-10
    np.testing.assert_allclose(a.gradient(), b.gradient, atol=5.e-10, rtol=0)
    np.testing.assert_allclose(a.charges, b.charges, atol=1.e-8, rtol=0)


@pytest.mark.parametrize('i,name,solvent,sp', [
    (1, 'water', 'acetonitrile', False), (2, 'water', 'water', False),
    (1, 'cuhp', 'methanol', True), (2, 'cuhp', 'CH2Cl2', True)])
def test_displacements(gfn, i, name, solvent, sp):
    mol = molecule('solv', name)
    kwargs = dict(backend='native', model='alpb', solvent=solvent,
                  spin_polarized=sp, state='reference', accuracy=.01)
    a = xtb.run(mol, i, grad=True, **kwargs)
    # For GFN2/water a 1e-4 Bohr step crosses the 1e-6 visibility
    # threshold of one quadrature point. Test the local derivative.
    b = xtb.run(mol, i, grad='central', step=2.5e-5, **kwargs)
    np.testing.assert_allclose(a.gradient, b.gradient, atol=3.e-9, rtol=0)
    assert a.state == 'reference' and a.solvent == solvent.lower()


@pytest.mark.parametrize('i,name', [(1, 'clm'), (2, 'na1'), (1, 'mg2p'), (2, 'h')])
def test_single_atom(gfn, i, name):
    mol = molecule('startup', name)
    mf = gfn(mol, i, solvent='water').run()
    a = mf._model.solvent
    params = gfn_data.alpb_parameters(i, 'water')
    eps, scale, offset = params['alpb'][:3]
    beta = .571412/eps
    z = mol.atom_charge(0)
    r = params['radii'][z-1]/.529177210903
    b = scale*(r-offset*.1/.529177210903)
    el = .5*mol.charge**2*(1/eps-1)*(1/b+beta/r)/(1+beta)
    assert abs(mf.components['electrostatic_solvation']-el) < 1.e-13
    assert abs(float(a.size)-r) < 1.e-13
    assert abs(float(a.born[0])-b) < 1.e-13
    rs = r+params['cds'][0]/.529177210903
    assert abs(float(a.surface[0])-4*np.pi*(rs**2+(.3/.529177210903)**2/5)) < 1.e-10
    np.testing.assert_allclose(mf.gradient(), 0., atol=1.e-14)


def test_solution_states(gfn):
    mol = molecule('solv', 'water')
    a, b, c = [gfn(mol, 2, solvent='H2O', state=s).run()
               for s in ('gsolv', 'bar1mol', 'reference')]
    kt = 298.15*R/(Avogadro*physical_constants['Hartree energy'][0])
    mass, rho, _ = gfn_data.alpb_parameters(2, 'water')['shift']
    assert abs(b.e_tot-a.e_tot-kt*np.log(R*298.15/100)) < 1.e-12
    assert abs(c.e_tot-b.e_tot-kt*np.log(1000*rho/mass)) < 1.e-12
    np.testing.assert_allclose(a.charges, b.charges, atol=1.e-12)
    np.testing.assert_allclose(b.gradient(), c.gradient(), atol=1.e-12)
    assert abs(a.e_tot-gfn(mol, 2).run().e_tot) > 1.e-4
    with pytest.raises(ValueError, match='solvent'):
        gfn(mol, 1, solvent='unknown')
    with pytest.raises(ValueError, match='requires a model'):
        gfn(mol, 1, state='reference')


def test_solvent_names():
    for alias, expected in [('MeCN', 'acetonitrile'), ('diethyl ether', 'ether'),
                            ('1,4-dioxane', 'dioxane'), ('octanol(wet)', 'woctanol'),
                            ('DCM', 'ch2cl2'), ('N,N-dimethylformamide', 'dmf')]:
        assert gfn_data.alpb_name(alias) == expected
    for unknown in ('water\nacetone', '', '1,3-dioxane', None, 3.5):
        with pytest.raises(ValueError, match='ALPB solvent'):
            gfn_data.alpb_name(unknown)
    for method in (0, 3, False):
        with pytest.raises(ValueError, match='require GFN1 or GFN2'):
            gfn_data.alpb_parameters(method, 'water')


@pytest.mark.parametrize('i', [1, 2])
def test_cuda_alpb(gfn, i):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    mol = molecule('solv', 'fecl2')
    a, b = [gfn(mol, i, device=d, solvent='dmso', spin_polarized=True).run()
            for d in ('cpu', 'cuda')]
    assert b._model.solvent.matrix.is_cuda
    assert abs(a.e_tot-b.e_tot) < 2.e-10
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=2.e-9, rtol=0)


def test_existing_native_archive(gfn):
    from pyscf import gto
    data = json.loads((ARCHIVE.parent/'xtb_orca7.json').read_text())
    n = 0
    for case in data['cases'].values():
        if case['family'] == 'external':
            continue
        charge, spin, geom = data['geometries_angstrom'][case['name']]
        mol = gto.M(atom=geom, charge=charge, spin=spin, verbose=0)
        r = xtb.run(mol, case['gfn'], model=case['model'], solvent=case['solvent'],
                    grad=True, backend='native', spin_polarized=case['family'] == 'sp')
        assert r.version == 'native'
        assert abs(r.energy-case['energy']) < 1.e-8
        np.testing.assert_allclose(r.gradient, case['gradient'], atol=8.e-8, rtol=0)
        n += 1
    assert n == 20


@pytest.mark.parametrize('key', [k for k, r in DATA.items()
                                 if k.startswith('startup/') and r['status'] != 'ok'])
def test_startup_controls_against_tblite(gfn, key):
    lib = pytest.importorskip('tblite.library')
    if lib.get_version() < (0, 8, 0):
        pytest.skip('requires tblite >= 0.8')
    method, name, solvated = key.split('/')[1].split('_')
    i, sp = int(method[-1]), method.startswith('sp')
    sol = 'water' if int(solvated) else None
    mol = molecule('startup', name)
    opts = dict(spin_polarized=sp, solvent=sol)
    a = gfn(mol, i, expansion='shared' if i == 1 else 'separate', **opts).run()
    b = xtb.run(mol, i, model='alpb' if sol else None, grad=True, accuracy=1.e-4, **opts)
    assert a.converged
    if i == 2 and name == 'o':
        assert 3.27e-4 < b.energy-a.e_tot < 3.28e-4
        symmetric = gfn(mol, i, resolve_degeneracy=False, **opts).run()
        assert abs(symmetric.e_tot-b.energy) < 2.e-9
    else:
        assert abs(a.e_tot-b.energy) < 2.e-9
    np.testing.assert_allclose(a.gradient(), b.gradient, atol=1.e-9, rtol=0)
