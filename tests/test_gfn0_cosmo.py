"""xTB GFN0 --cosmo is a P16 charge model in xTB 6.8.0."""
from functools import partial
from importlib.util import find_spec
import json

import numpy as np
import pytest

from benchmarks import gfn0 as gas, gfn0_alpb as alpb, gfn0_cosmo as bench
from electrolites import gfn0_data, xtb

CASES = bench.cases()
DATA = bench.load()


@pytest.fixture
def driver():
    if not gfn0_data.archive_path().is_file():
        pytest.skip('run python -m electrolites.gfn0_data --download for optional data')
    for dep in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4'):
        if find_spec(dep) is None:
            pytest.skip('install electrolites[gfn]')
    from electrolites.gfn0 import GFN0
    return partial(GFN0, model='xtb-cosmo')


def test_records_and_orca_driver():
    assert len(DATA) == 327
    orca = json.loads(bench.ORCA.read_text())
    old = json.loads(gas.ARCHIVE.with_name('xtb_orca7.json').read_text())['cases']
    orca['water-external-0-cosmo'] = old['water-external-0-cosmo']
    assert len(orca) == 4
    for result in orca.values():
        assert result['xtb'] == '6.8.0' and result['keywords'].startswith('GFN0-xTB DDCOSMO(')
        ext = DATA[result['name']+'_'+result['solvent']]
        assert abs(ext['energy']-result['energy']) < 1.e-10
        np.testing.assert_allclose(ext['gradient'], result['gradient'], atol=1.e-10, rtol=0)
    for key, (_, solvent, _) in CASES.items():
        expected = 'GFN-xTB/COSMO' if solvent in bench.DIELECTRICS else 'GFN-FF/ALPB+COSMO'
        assert DATA[key]['parameter'] == expected


def test_parameter_branches(driver):
    named = gfn0_data.xtb_cosmo_parameters('water')
    numeric = gfn0_data.xtb_cosmo_parameters(80.2)
    limit = gfn0_data.xtb_cosmo_parameters('INF')
    standard = gfn0_data.solvent_parameters('water')
    np.testing.assert_array_equal(named['alpb'], numeric['alpb'])
    np.testing.assert_array_equal(named['radii'], numeric['radii'])
    np.testing.assert_array_equal(named['cds'][1:95], standard['cds'][1:95])
    assert np.max(abs(named['cds']-numeric['cds'])) > 1.
    assert not np.any(named['cds'][95:])
    assert np.isinf(limit['alpb'][0])
    assert abs(limit['cds'][0]-2.94903643) < 1.e-12
    assert named['cds'][0] == numeric['cds'][0] == 1.3
    mol = gas.molecule(gas.cases()['water'])
    for label in (True, False, -1., 1., float('inf'), float('nan'), 'unknown', None):
        with pytest.raises(ValueError):
            driver(mol, solvent=label)
    with pytest.raises(ValueError, match='only ALPB'):
        driver(mol, solvent='water', state='reference')


def test_same_dielectric_different_cavity(driver):
    mol = gas.molecule(gas.cases()['water'])
    named = driver(mol, solvent='H2O').run()
    numeric = driver(mol, solvent=80.2).run()
    np.testing.assert_array_equal(named.charges, numeric.charges)
    np.testing.assert_array_equal(named.get_hcore(), numeric.get_hcore())
    assert abs(named.e_tot-numeric.e_tot-.006158086993) < 1.e-12
    for key in named.components:
        if key != 'cavity':
            assert abs(named.components[key]-numeric.components[key]) < 1.e-13
    assert abs(named.components['cavity']-.006459767538) < 1.e-12
    assert abs(numeric.components['cavity']-.000301680545) < 1.e-12
    assert abs(named.gradient()-numeric.gradient()).max() > 1.e-4


def test_named_infinite_dielectric_is_a_separate_parameter_set(driver):
    mol = gas.molecule(gas.cases()['ammonium'])
    finite = driver(mol, solvent=1.e9).run()
    special = driver(mol, solvent='infinity').run()
    assert finite.charge_stability().stable
    assert not special.charge_stability().stable
    assert abs(special.charge_stability().eigenvalues[0]+.06299816558) < 1.e-10


def molecular_check(driver, key, device='cpu'):
    case, name, h = CASES[key]
    assert not h
    mf = driver(gas.molecule(case), solvent=bench.solvent(name), device=device).run()
    g = mf.gradient()
    ref = DATA[key]
    errors = gas.errors(mf, g, ref)
    assert errors['energy'] < 1.e-10, (key, errors)
    assert max(errors[k] for k in ref['terms']) < 1.e-10, (key, errors)
    assert max(errors[k] for k in ('charges', 'dipole', 'occupations')) < 6.e-9, (key, errors)
    assert errors['levels_ev'] < (2.5e-6 if key == 'li2_water' else 1.e-7), (key, errors)
    direct, response, hb = alpb.discrepancy(mf)
    np.testing.assert_allclose(hb, 0., atol=1.e-14)
    np.testing.assert_allclose(g-ref['gradient'], direct+response, atol=1.e-10, rtol=0,
                               err_msg=key)
    if key == 'water_water':
        np.testing.assert_allclose([direct[1, 0], response[1, 0]],
                                   [-.005749358786, .005474149862], atol=1.e-12, rtol=0)


def test_all_named_and_numeric_central_molecules(driver):
    count = 0
    for key, (case, _, step) in CASES.items():
        if step or key.startswith('pair_') or ';' not in case[2]:
            continue
        molecular_check(driver, key)
        count += 1
    assert count == 191


@pytest.mark.parametrize('key,solvent', alpb.FD)
def test_external_energy_slopes(driver, key, solvent):
    label = key+'_'+solvent
    case = CASES[label][0]
    solve = partial(driver, solvent=solvent)
    g = solve(gas.molecule(case)).run().gradient()
    for step in (.001, .00025):
        slope = alpb.external_fd(DATA, label, step)
        assert abs(slope-g[1, 0]) < 2.e-8
        assert abs(slope-DATA[label]['gradient'][1][0]) > 1.e-7
    params = gfn0_data.xtb_cosmo_parameters(solvent)
    h = alpb.fixed_surface_step(case, solvent, parameters=params)
    assert gas.direction(case, solve, g, h) < 3.e-9


def test_ions_and_distant_pairs(driver):
    for key, (case, name, move) in CASES.items():
        if move or (';' in case[2] and not key.startswith('pair_')):
            continue
        params = gfn0_data.xtb_cosmo_parameters(name)
        model = driver(gas.molecule(case), solvent=name).run()
        ref = DATA[key]
        symbol = model.basis.symbols[0]
        if len(model.z) == 1:
            p = alpb.ion(symbol, model.charge, name, parameters=params)
            assert abs(p['hydrogen_bond']) < 1.e-14
            miss = p['electrostatic']+p['electrostatic_solvation']
            assert abs(model.e_tot-ref['energy']-miss) < 3.e-12
        else:
            r = np.linalg.norm(model.xyz[1]-model.xyz[0])
            e, g0, gs = alpb.pair(symbol, model.charge//2, name, r, parameters=params)
            assert abs(e-ref['terms']['electrostatic']) < 1.1e-8
            assert abs(g0-ref['gradient'][1][2]) < 5.e-13
            assert abs(model.gradient()[1, 2]-g0-gs) < 1.e-14


def test_specific_backend_and_metadata(driver):
    mol = gas.molecule(gas.cases()['water'])
    for gfn, backend, model in [(0, 'native', 'cosmo'), (1, 'native', 'xtb-cosmo'),
                                (2, 'native', 'xtb-cosmo'), (0, 'xtb', 'xtb-cosmo'),
                                (0, 'xtb', 'cosmo'), (2, 'tblite', 'xtb-cosmo')]:
        with pytest.raises(ValueError):
            xtb.run(mol, gfn, backend=backend, model=model, solvent='water', grad=True)
    kwargs = dict(gfn=0, backend='native', model='xtb-cosmo', solvent='water')
    result = xtb.solvation(mol, grad=True, **kwargs)
    assert result.solution.model == 'xtb-cosmo'
    assert result.solution.solvent == 'water'
    assert result.solution.gradient_method == 'analytic'
    assert abs(result.solution.energy-DATA['water_water']['energy']) < 1.e-10
    fd = xtb.run(mol, grad='central', step=5.e-5, **kwargs)
    np.testing.assert_allclose(result.solution.gradient, fd.gradient, atol=1.e-8, rtol=0)


def test_cuda(driver):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    for key in ('water_water', 'water_80.2', 'ammonium_infinity', 'probe_Rb_water', 'probe_Co_water'):
        molecular_check(driver, key, 'cuda')
