"""Independent ALPB energy, response, failure and limiting-case controls."""
from functools import partial
from importlib.util import find_spec
import json

import numpy as np
import pytest
from scipy.constants import Avogadro, R, physical_constants

from benchmarks import gfn0 as gas, gfn0_alpb as bench
from electrolites import gfn0_data, xtb
from electrolites.gfn_data import SOLVENTS

DATA = bench.load()
CASES = bench.cases()
ORCA = json.loads(gas.ARCHIVE.with_name('xtb_orca7.json').read_text())['cases']


@pytest.fixture
def driver():
    if not gfn0_data.archive_path().is_file():
        pytest.skip('run python -m electrolites.gfn0_data --download for optional data')
    for dep in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4'):
        if find_spec(dep) is None:
            pytest.skip('install electrolites[gfn]')
    from electrolites.gfn0 import GFN0
    return GFN0


def test_reference_cases():
    assert len(DATA) == 290
    assert {k for k, row in DATA.items() if 'error' in row} == bench.FAILED
    for key in bench.FAILED:
        assert DATA[key]['error'] == bench.SINGULAR
    for label in gas.ORCA:
        ref = ORCA[f'{label}-external-0-alpb']
        r = DATA[label+'_'+ref['solvent']]
        assert abs(r['energy']-ref['energy']) < 1.e-10
        np.testing.assert_allclose(r['gradient'], ref['gradient'], atol=1.e-10, rtol=0)
    assert len(bench.FD) == 10
    for name, sol in bench.FD:
        label = name+'_'+sol
        assert abs(DATA[label]['gradient'][1][0]-bench.external_fd(DATA, label)) > 1.e-6


def test_tables_and_named_solvents(driver):
    for s in SOLVENTS:
        params = gfn0_data.solvent_parameters(s)
        assert params['alpb'].shape == (97,)
        assert params['cds'].shape == (189,)
        assert params['alpb'][2] == 0.
    with pytest.raises(ValueError, match='ALPB solvent'):
        driver(gas.molecule(gas.cases()['water']), solvent='missing')
    with pytest.raises(ValueError, match='requires a model'):
        driver(gas.molecule(gas.cases()['water']), state='reference')


def molecular_check(driver, key, device='cpu'):
    case, solvent, h = CASES[key]
    assert not h and solvent != 'gas'
    ref = DATA[key]
    mf = driver(gas.molecule(case), solvent=solvent, device=device).run()
    gradient = mf.gradient()
    err = gas.errors(mf, gradient, ref)
    assert err['energy'] < 1.e-10, (key, err)
    assert max(err[k] for k in ref['terms']) < 1.2e-10, (key, err)
    assert max(err[k] for k in ('charges', 'dipole', 'occupations')) < 6.e-9, (key, err)
    assert err['levels_ev'] < (2.5e-6 if key == 'li2_water' else 1.e-7), (key, err)
    parts = bench.discrepancy(mf)
    np.testing.assert_allclose(gradient-ref['gradient'], sum(parts), atol=1.e-10, rtol=0,
                               err_msg=key)
    return parts


def test_all_printed_molecular_gradients(driver):
    checked = 0
    for key, (case, solvent, move) in CASES.items():
        if (move or solvent == 'gas' or key in bench.FAILED or key.startswith('pair_')
                or ';' not in case[2]):
            continue
        parts = molecular_check(driver, key)
        if key == 'water_water':
            np.testing.assert_allclose([d[1, 0] for d in parts],
                                       [-.01164316634, .01230277290, .00305011353], atol=1.e-11)
        if key == 'water_hexane':
            np.testing.assert_allclose(parts[2], 0., atol=1.e-14)
        checked += 1
    assert checked == 173


@pytest.mark.parametrize('name,solvent', bench.FD)
def test_displaced_external_energies(driver, name, solvent):
    key = name+'_'+solvent
    case = CASES[key][0]
    method = partial(driver, solvent=solvent)
    g = method(gas.molecule(case)).run().gradient()
    assert abs(bench.external_fd(DATA, key)-g[1, 0]) < 7.e-9
    step = bench.fixed_surface_step(case, solvent)
    assert gas.direction(case, method, g, h=step) < 3.e-9
    if key == 'water_hexane':
        assert step == 6.25e-6
        assert gas.direction(case, method, g, h=1.e-4) > 1.e-8


@pytest.mark.parametrize('solvent', bench.MEDIA)
def test_isolated_charge_dependence(driver, solvent):
    for symbol in ('Cl', 'Mg', 'Na'):
        for q in range(-1, 2 if symbol == 'Na' else 3):
            key = f'ion_{symbol}{q:+}_{solvent}'
            mol = gas.molecule(CASES[key][0])
            mf = driver(mol, solvent=solvent).run()
            p = bench.ion(symbol, q, solvent)
            for term in ('electrostatic', 'electrostatic_solvation', 'hydrogen_bond',
                         'cavity', 'shift'):
                assert abs(mf.components[term]-p[term]) < 2.e-14
            np.testing.assert_allclose(mf.charges, [q], atol=1.e-13, rtol=0)
            np.testing.assert_allclose(mf.gradient(), 0., atol=1.e-14)
            # The executable retains the nonpolar cavity and shift, but
            # omits all three charge-dependent terms in the isolated limit.
            ref = DATA[key]
            assert abs(ref['terms']['electrostatic']-p['cavity']-p['shift']) < 4.e-12
            missing = p['electrostatic']+p['electrostatic_solvation']+p['hydrogen_bond']
            assert abs(mf.e_tot-ref['energy']-missing) < 4.e-12
            if q:
                assert abs(missing) > .1
            vacuum = DATA[f'ion_{symbol}{q:+}_gas']['terms']['electrostatic']
            assert abs(vacuum-p['electrostatic']) < 2.e-8


@pytest.mark.parametrize('symbol,q', [('Cl', -1), ('Mg', 2)])
def test_born_limit_and_charge_odd_part(driver, symbol, q, monkeypatch):
    mol = gas.molecule(CASES[f'ion_{symbol}{q:+}_water'][0])
    original = gfn0_data.solvent_parameters('water')
    for eps in (80.2, 1.01, 1.0001, 1.):
        p = bench.ion(symbol, q, 'water', dielectric=eps)
        params = {k: np.copy(v) for k, v in original.items()}
        params['alpb'][0] = eps
        # Hold the cavity, EEQ constants and standard state fixed.
        params['cds'][95:] = 0.
        with monkeypatch.context() as patch:
            patch.setattr(gfn0_data, 'solvent_parameters', lambda _: params)
            mf = driver(mol, solvent='water').run()
        c = mf.components
        assert abs(c['electrostatic_solvation']-p['electrostatic_solvation']) < 1.e-14
        assert abs(c['electrostatic']-p['electrostatic']) < 1.e-14
        assert c['hydrogen_bond'] == 0.
    assert c['electrostatic_solvation'] == 0.
    # The odd-in-charge part isolates the electronegativity contribution.
    plus, minus = [bench.ion(symbol, s, 'water') for s in (1, -1)]
    assert abs(plus['electrostatic']-minus['electrostatic']-2*plus['linear']) < 1.e-14


@pytest.mark.parametrize('symbol,q', [('Cl', -1), ('Mg', 2)])
def test_distant_equal_ions(driver, symbol, q):
    for r in bench.RADII:
        for sol in bench.MEDIA:
            key = f'pair_{symbol}{r}_{sol}'
            mf = driver(gas.molecule(CASES[key][0]), solvent=sol).run()
            ref = DATA[key]
            e, g0, gsol = bench.pair(symbol, q, sol, r)
            terms = ('electrostatic', 'electrostatic_solvation', 'hydrogen_bond', 'cavity', 'shift')
            assert abs(sum(mf.components[k] for k in terms)-e) < 2.e-13
            assert abs(ref['terms']['electrostatic']-e) < 1.1e-8
            np.testing.assert_allclose(mf.charges, [q, q], atol=1.e-13, rtol=0)
            assert abs(ref['gradient'][1][2]-g0) < 6.e-13
            assert abs(mf.gradient()[1, 2]-g0-gsol) < 1.e-14
            assert abs(gsol) > 1.e-6


def test_rb_saturation_and_force_continuity(driver):
    for key in sorted(bench.FAILED):
        case = CASES[key][0]
        method = partial(driver, solvent='water')
        mf = method(gas.molecule(case)).run()
        r = np.linalg.norm(mf.xyz[0]-mf.xyz[1])
        b, x = bench.hydrogen_radius(r)
        assert np.tanh(x) == 1.
        assert abs(float(mf._model.solvent.born[1])/b-1.) < 5.e-13
        assert gas.direction(case, method, mf.gradient()) < 1.e-10
    rows = bench.saturation_scan()
    assert np.abs(rows[:, 1]).max() < 5.e-13
    for i in (0, 1, 2):
        left, right = rows[i], rows[-1-i]
        # Central energy slope and both one-sided derivatives remain
        # continuous across the binary64 tanh saturation boundary.
        width = right[0]-left[0]
        slope = (right[2]-left[2])/width
        assert abs(slope-rows[3, 3]) < 1.e-9
        assert abs(right[3]-left[3]) < .006*width


def test_native_api_and_state(driver):
    mol = gas.molecule(gas.cases()['water'])
    mf = driver(mol, solvent='H2O').run()
    solv = xtb.solvation(mol, 0, backend='native', solvent='water', grad=True)
    assert solv.solution.gradient_method == 'analytic'
    assert abs(solv.solution.energy-mf.e_tot) < 1.e-12
    np.testing.assert_allclose(solv.gradient, mf.gradient()-driver(mol).run().gradient(),
                               atol=1.e-12, rtol=0)
    with pytest.raises(ValueError, match='central'):
        xtb.run(mol, 0, backend='xtb', model='alpb', solvent='water', grad=True)
    b, c = [driver(mol, solvent='water', state=t).run() for t in ('bar1mol', 'reference')]
    kt = 298.15*R/(Avogadro*physical_constants['Hartree energy'][0])
    mass, rho, _ = gfn0_data.solvent_parameters('water')['shift']
    assert abs(b.e_tot-mf.e_tot-kt*np.log(R*298.15/100)) < 1.e-12
    assert abs(c.e_tot-b.e_tot-kt*np.log(1000*rho/mass)) < 1.e-12
    np.testing.assert_allclose(mf.gradient(), c.gradient(), atol=1.e-13, rtol=0)
    mf.solvent = 'hexane'
    with pytest.raises(RuntimeError, match='rerun'):
        mf.gradient()


def test_cuda(driver):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    for key in ('water_water', 'water_hexane', 'ammonium_octanol', 'cuhp_water', 'probe_Co_water'):
        molecular_check(driver, key, 'cuda')
    scan = bench.saturation_scan('cuda')
    np.testing.assert_allclose(scan[:, 2:], bench.saturation_scan()[:, 2:], atol=2.e-12, rtol=0)


def test_constrained_curvatures(driver):
    mf = driver(gas.molecule(gas.cases()['h2']), solvent='water').run()
    stability = mf.charge_stability()
    assert not stability.stable
    assert abs(stability.eigenvalues[0]+.07865331592759414) < 1.e-12
    direction, = stability.directions
    np.testing.assert_allclose(np.abs(direction), np.sqrt(.5), atol=1.e-14)
    assert abs(direction.sum()) < 1.e-14
    assert mf.charge_stability(dispersion=True).stable
    # Isolated ions have a constraint and no charge-transfer degrees of freedom.
    ion = driver(gas.molecule(gas.cases()['clm']), solvent='water').run()
    assert ion.charge_stability().stable
    assert ion.charge_stability().directions.shape == (0, 1)
    rb = driver(gas.molecule(gas.probes()['probe_Rb']), solvent='water').run()
    assert rb.charge_stability().eigenvalues[0] > .72
    assert rb.charge_stability().condition_number < 3.2
    am = driver(gas.molecule(gas.cases()['ammonium']), solvent='water').run()
    result = am.charge_stability()
    assert result.stable and .024 < result.eigenvalues[0] < .025
    np.testing.assert_allclose(result.directions.sum(1), 0., atol=1.e-13)
    np.testing.assert_allclose(result.directions@result.directions.T, np.eye(4), atol=1.e-13)
