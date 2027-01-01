"""GFN-xTB backends, reference data, displaced geometries and failure handling."""
import json
from pathlib import Path
import os
import subprocess

import numpy as np
import pytest
from pyscf import gto
from scipy.constants import Avogadro, R, physical_constants

from electrolites import xtb

DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/xtb_orca7.json').read_text())
REF = DATA['cases']


def molecule(name='water'):
    charge, spin, geom = DATA['geometries_angstrom'][name]
    return gto.M(atom=geom, charge=charge, spin=spin, verbose=0)


def require_tblite(modern=False, ddx=False):
    lib = pytest.importorskip('tblite.library')
    if modern and lib.get_version() < (0, 8, 0):
        pytest.skip('parameterized or spin-polarized run requires tblite >= 0.8')
    if ddx and not lib.get_feature('ddx'):
        pytest.skip('tblite compiled without ddX')


def xtb_path():
    name = os.environ.get('ELECTROLITES_XTB')
    if not name:
        pytest.skip('set ELECTROLITES_XTB to an xtb 6.8.0 executable')
    return name


def test_reference_displaced_gradient():
    """The same mismatch is present without ORCA, specific to GFN0 solution."""
    checked = 0
    for case in REF.values():
        if 'fd_h1_x' not in case:
            continue
        checked += 1
        analytic = case['gradient'][1][0]
        assert abs(analytic-case['xtb_h1_x']) < 2e-8
        errors = np.array([(ep-em)/(2*h)-analytic for h, em, ep in case['fd_h1_x']])
        if case['gfn'] == 0 and case['model']:
            assert np.all(abs(errors) > 2e-4)
            assert abs(errors[-1]-errors[-2]) < 2e-6
        else:
            assert abs(errors[-1]) < 5e-7
            assert abs(errors[-1]) < .1*abs(errors[0])
    assert checked == 6


@pytest.mark.parametrize('key', sorted(REF))
def test_against_orca7(key, tmp_path):
    ref = REF[key]
    native = ref['family'] != 'external'
    polarized = ref['family'] == 'sp'
    if native:
        require_tblite(bool(ref['model'] or polarized))
        kwargs = dict(spin_polarized=polarized)
    else:
        kwargs = dict(backend='xtb', executable=xtb_path(), scratch=tmp_path)
    model, gfn = ref['model'], ref['gfn']
    analytic = model is None or (model in ('alpb', 'cosmo') and gfn != 0)
    mol = molecule(ref['name'])
    res = xtb.run(mol, gfn, model=model, solvent=ref['solvent'], grad=analytic, **kwargs)
    assert abs(res.energy-ref['energy']) < (1e-8 if native else 3e-10)
    assert res.version
    if analytic:
        np.testing.assert_allclose(res.gradient, ref['gradient'], rtol=0, atol=8e-8)
        np.testing.assert_allclose(res.gradient.sum(axis=0), 0., atol=1e-7)
    else:
        assert res.gradient is None
    if model == 'cpcmx':
        assert res.charges is None and res.orbital_energies is None
    else:
        assert res.charges.sum() == pytest.approx(mol.charge, abs=8e-8)
        if polarized:
            np.testing.assert_allclose(res.occupations.sum(axis=1), (4., 3.), atol=1e-8)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('gfn,model,polarized', [
    (1, None, False), (2, None, False), (1, 'alpb', True), (2, 'alpb', True),
    (1, 'ddcosmo', False), (2, 'ddcosmo', False)])
def test_analytic_vs_central(gfn, model, polarized):
    require_tblite(model is not None, model == 'ddcosmo')
    mol = molecule('amidogen' if polarized else 'water')
    kwargs = dict(accuracy=.001, model=model, solvent='water' if model else None,
                  spin_polarized=polarized)
    r = xtb.run(mol, gfn, grad=True, **kwargs)
    d = xtb.run(mol, gfn, grad='central', **kwargs)
    np.testing.assert_allclose(r.gradient, d.gradient, rtol=0, atol=1.5e-7)
    assert r.gradient_method == 'analytic' and d.gradient_method == 'central'


@pytest.mark.parametrize('gfn,model', [(0, 'alpb'), (0, 'cosmo'), (2, 'cosmo'), (2, 'cpcmx')])
def test_external_central_energy_gradient(gfn, model):
    kwargs = dict(backend='xtb', executable=xtb_path(), model=model, solvent='water')
    m = molecule()
    r = xtb.run(m, gfn, grad='central', **kwargs)
    if model == 'cpcmx':
        co = m.atom_coords()
        plus, minus = co.copy(), co.copy()
        plus[1, 0] += .0005
        minus[1, 0] -= .0005
        ep, em = (xtb.run(m.set_geom_(x, unit='Bohr', inplace=False), gfn, **kwargs).energy
                  for x in (plus, minus))
        ref = (ep-em)/.001
    else:
        h, em, ep = REF[f'water-external-{gfn}-{model}']['fd_h1_x'][-1]
        ref = (ep-em)/(2*h)
    assert abs(r.gradient[1, 0]-ref) < 6e-7
    assert r.gradient_method == 'central'


def test_alpb_states_and_relaxation():
    require_tblite(True)
    m = molecule()
    dg = xtb.solvation(m, solvent='Water', grad=True)
    assert dg.energy == pytest.approx(-.01451006682, abs=1e-9)
    assert dg.gradient[1, 0] == pytest.approx(-.0028619188, abs=5e-8)
    assert np.linalg.norm(dg.solution.charges - dg.gas.charges) > .02
    rt = R * 298.15
    shift = rt * np.log(rt / 100.) / (physical_constants['Hartree energy'][0] * Avogadro)
    for state, correction in [('bar1mol', shift), ('reference', .006824385555)]:
        r = xtb.run(m, model='alpb', solvent='water', state=state, grad=True)
        assert abs(r.energy-dg.solution.energy-correction) < 2e-11
        np.testing.assert_allclose(r.gradient, dg.solution.gradient, atol=1e-12, rtol=0)


def test_scanner_and_nonconvergence():
    require_tblite()
    m = molecule()
    old = m.atom_coords()
    scanner = xtb.as_pyscf_method(m).nuc_grad_method().as_scanner()
    e, g = scanner(m)
    moved = m.set_geom_(old*1.2, unit='Bohr', inplace=False)
    e2, g2 = scanner(moved)
    assert e2 > e and np.linalg.norm(g2-g) > .01
    np.testing.assert_allclose(old, m.atom_coords())
    with pytest.raises(RuntimeError, match='converged'):
        xtb.run(m, max_cycle=1)


def test_old_tblite_refuses_solvent(monkeypatch):
    lib = pytest.importorskip('tblite.library')
    monkeypatch.setattr(lib, 'get_version', lambda: (0, 4, 0))
    with pytest.raises(RuntimeError, match='0.8'):
        xtb.run(molecule(), model='alpb', solvent='water')


@pytest.mark.parametrize('args', [
    dict(gfn=3), dict(gfn=1.0), dict(gfn=True), dict(gfn=0), dict(backend='any'),
    dict(backend='xtb', spin_polarized=True), dict(grad='numerical'), dict(step=0.),
    dict(model='alpb'), dict(solvent='water'), dict(state='reference'), dict(model='cpcmx'),
    dict(model='alpb', solvent='--bad'), dict(model='alpb', solvent='ethanol X'),
    dict(model='alpb', solvent=3.5), dict(model='ddcosmo', solvent=float('inf')),
    dict(model='ddcosmo', solvent=1.), dict(backend='xtb', model='ddcosmo', solvent='water'),
    dict(backend='xtb', model='cpcmx', solvent='water', gfn=1),
    dict(backend='xtb', model='cpcmx', solvent='water', grad=True),
    dict(backend='xtb', gfn=0, model='cosmo', solvent=42., grad=True),
    dict(backend='xtb', gfn=0, model='alpb', solvent='water', grad=True),
    dict(temperature=0.), dict(temperature=np.inf), dict(max_cycle=0), dict(accuracy=np.nan)])
def test_request_validation(args):
    with pytest.raises(ValueError):
        xtb.run(molecule(), **args)


def test_invalid_molecule():
    ghost = gto.M(atom='H 0 0 0; ghost-H 0 0 1', spin=1, verbose=0)
    with pytest.raises(ValueError, match='real atoms'):
        xtb.run(ghost)
    mol = molecule()
    mol.spin = 1
    with pytest.raises(ValueError, match='inconsistent'):
        xtb.run(mol)
    mol.spin = 0
    mol._ecp = {'O': object()}
    with pytest.raises(ValueError, match='ECP'):
        xtb.run(mol)


def test_isolated_executable_and_output_checks(monkeypatch, tmp_path):
    """Exercise transport and rejection with no xtb installation."""
    from sys import executable
    mol = molecule()
    expected = mol.atom_coords()
    calls = []
    fault = None

    def invoke(args, cwd, **kwargs):
        d = Path(cwd)
        assert d.parent == tmp_path and d not in calls
        calls.append(d)
        assert not kwargs.get('shell')
        assert args[args.index('--uhf')+1] == '0' and args[args.index('--chrg')+1] == '0'
        lines = (d/'coord').read_text().splitlines()
        np.testing.assert_allclose([list(map(float, s.split()[:3])) for s in lines[1:-1]],
                                   expected, rtol=0, atol=1.e-14)
        info = {'total energy': -5., 'method': 'GFN2-xTB', 'number of unpaired electrons': 0,
                'xtb version': 'test', 'orbital energies / eV': [-20., -10., -9., -8., 0.],
                'fractional occupation': [2., 2., 2., 2., 0.], 'number of electrons': 8,
                'number of molecular orbitals': 5, 'partial charges': [-.4, .2, .2],
                'dipole / a.u.': [0., 0., 1.]}
        if fault == 'spin':
            info['number of unpaired electrons'] = 2
        if fault == 'charge':
            info['partial charges'][1] = 0.
        if fault == 'nan':
            info['orbital energies / eV'][2] = np.nan
        (d/'xtbout.json').write_text(json.dumps(info))
        out = 'convergence criteria satisfied after 3 iterations\n| TOTAL ENERGY -5.000000003 Eh |\n'
        if '--cosmo' in args:
            out += 'Solvation model: COSMO\n'
        if fault == 'scc':
            out = out.split('\n', 1)[1]
        out += 'abnormal termination of xtb\n' if fault == 'abort' else 'normal termination of xtb\n'
        coords = ''.join(f'{z} {x} {y} {w}\n' for z, (x, y, w) in zip([8, 1, 1], expected))
        if fault == 'stale':
            coords = '6' + coords[1:]
        (d/'coord.engrad').write_text('3\n-5.000000003\n'+'0.\n'*9+coords)
        return subprocess.CompletedProcess(args, int(fault == 'exit'), out)

    monkeypatch.setattr(subprocess, 'run', invoke)
    kw = dict(backend='xtb', executable=executable, scratch=tmp_path, grad=True)
    result = xtb.run(mol, **kw)
    assert result.energy == -5.000000003 and not result.gradient.any()
    for fault in ('exit', 'abort', 'spin', 'charge', 'nan', 'scc', 'stale'):
        with pytest.raises(RuntimeError):
            xtb.run(mol, **kw)
    fault = None
    with pytest.raises(RuntimeError, match='6.8.0'):
        xtb.run(mol, **kw, model='cosmo', solvent=42.)
    assert len(calls) == 9 and not list(tmp_path.iterdir())


@pytest.mark.parametrize('model,solvent', [('ddcosmo', 78.4), ('alpb', 'acetonitrile')])
def test_rotation_and_ion(model, solvent):
    require_tblite(True, model == 'ddcosmo')
    mol = molecule('ammonium')
    kw = dict(grad=True, model=model, solvent=solvent, accuracy=.001)
    r = xtb.run(mol, **kw)
    assert r.charges.sum() == pytest.approx(1., abs=1.e-10)
    q = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    m = mol.set_geom_(mol.atom_coords()@q + [1., 2., -.5], unit='Bohr', inplace=False)
    s = xtb.run(m, **kw)
    assert abs(s.energy-r.energy) < 1.e-9
    np.testing.assert_allclose(s.gradient, r.gradient@q, atol=2.e-7, rtol=0)


@pytest.mark.parametrize('gfn', [1, 2])
def test_external_alpb_reference_states(gfn):
    kw = dict(backend='xtb', executable=xtb_path(), model='alpb', solvent='water', grad=True)
    m = molecule()
    g = xtb.run(m, gfn, **kw)
    b = xtb.run(m, gfn, state='bar1mol', **kw)
    # xtb 6.8.0 differs slightly from the exact gas-law conversion in tblite.
    assert abs(b.energy-g.energy-.003031246336) < 5e-11
    np.testing.assert_allclose(b.gradient, g.gradient, atol=1.e-10, rtol=0)
