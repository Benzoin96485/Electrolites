"""Frozen observations and independent evidence for NDO discrepancies."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ndo as bench
from electrolites._ndo_integrals import gamma, one_center
from electrolites.ndo import NDO

DATA = json.loads(bench.ARCHIVE.read_text())


def test_replay_separate_molecular_and_override_cases():
    err = bench.replay(DATA)
    assert len(DATA) == 518
    assert len(err['pre energy']) == 154 and max(err['pre energy']) < 7.e-6
    assert len(err['given0 energy']) == 16 and max(err['given0 energy']) < 6.2e-7
    assert len(err['CIS assigned energies']) == 1032
    assert max(err['CIS assigned energies']) < 3.3e-6
    assert max(err['summed strengths']) < 4.7e-5
    assert sum('failure' in d for d in DATA.values()) == 39


@pytest.mark.parametrize('family', ['fg', 'gd'])
def test_charged_hydrogen_and_independent_controls(family):
    errors = []
    for key, record in DATA.items():
        if not key.startswith(family+'/'):
            continue
        energy, expected, alternate = bench.hydrogen(record)
        mf = bench.reference(record['deck']).run()
        assert_allclose(mf.e_tot, energy, atol=5.e-13, rtol=0.)
        assert_allclose(energy, record['energy'], atol=5.1e-13, rtol=0.)
        assert_allclose(alternate, record['gradient'][1][2], atol=5.1e-13, rtol=0.)
        grad = mf.gradient()[1, 2]
        assert abs(grad-expected) < 4.e-5
        errors.append(abs(alternate-grad))
    assert len(errors) == (48 if family == 'fg' else 24)
    assert min(errors) > .02


def _displaced(mf, axis, step, alternate):
    """Diagnostic substitution in the pair energy, outside the SCF."""
    xyz = mf.mol.atom_coords()
    xyz[axis] += step
    mol = mf.mol.set_geom_(xyz, unit='Bohr', inplace=False)
    calc = NDO(mol, mf.method)
    dm = mf.make_rdm1()
    energy = calc.energy_tot(dm)
    if alternate:
        p = dm if mf.unrestricted else .5*dm[None]
        delta = (mf._fac*p.sum(axis=0)).diagonal()-mf._neutral
        for _, _, a, b, left, right, _, r in calc._pairs():
            ga, gb = (one_center(atom)[0].diagonal()*bench.EV for atom in (a, b))
            g_alt = calc.fgamma/(r+2/(ga[:, None]+gb))
            actual = gamma(a, b, r, calc.fgamma)[0]
            w = (np.outer(delta[left], delta[right])
                 - np.outer(mf._neutral[left], mf._neutral[right])
                 - mf._fac*(p[:, left, right]**2).sum(0))
            energy += np.sum(w*(g_alt-actual))
    return energy


@pytest.mark.parametrize('case', [k[5:] for k in DATA if k.startswith('fd/1/')])
def test_compare_reported_derivative_to_displaced_orca_energies(case):
    record = DATA['pre/'+case]
    mf = bench.reference(record['deck']).run()
    axis = bench.AXES[case.rsplit('_', 1)[1]]
    reported = np.asarray(record['gradient'])[axis]
    analytic = mf.gradient()[axis]
    quotients = [bench._central(DATA, case, i) for i in (1, 2, 3)]
    assert abs(analytic-quotients[-1]) < 1.5e-6
    extrapolated = (4*quotients[-1]-quotients[-2])/3
    assert abs(analytic-extrapolated) < 7.e-7
    spectral = mf.method.endswith('/S')
    alternative = (_displaced(mf, axis, .01, spectral)-_displaced(mf, axis, -.01, spectral))/.02
    assert abs(alternative-reported) < 1.e-6
    if spectral:
        assert reported*extrapolated < 0.
        assert abs(reported-extrapolated) > .7
    else:
        assert abs(reported-analytic) < 1.6e-4


@pytest.mark.parametrize('case,mult,missing', [('INDO_2_eth', 1, 2), ('INDO_2_eth', 3, 3),
                                              ('CNDO_S_coh2', 1, 2)])
def test_missing_roots_reappear_when_requesting_more_states(case, mult, missing):
    def observed(n):
        return np.array(DATA[f'cis{n}a1/'+case][str(mult)])[:, 0]/bench.EV

    mf = bench.reference(DATA['cis4a1/'+case]['deck']).run()
    all_roots = mf.cis(singlet=mult == 1).energies
    assert min(abs(observed(4)-all_roots[missing])) > .001
    assert_allclose(observed(4), np.delete(all_roots, missing)[:4], rtol=0., atol=1.e-7)
    for n in (8, 12):
        assert_allclose(observed(n), all_roots[:n], rtol=0., atol=2.e-7)


def test_reject_stale_input_and_false_success(tmp_path):
    deck = DATA['mp/AM1_water']['deck']
    (tmp_path/'calc.inp').write_text(deck)
    (tmp_path/'calc.out').write_text('Program Version 7.0.0 \n| 1> unrelated\n')
    with pytest.raises(ValueError, match='version or deck'):
        bench.extract(tmp_path, deck)
    lines = [f'| {i+1}> {line}' for i, line in enumerate(deck.splitlines())]
    text = 'Program Version 7.0.0 \n'+'\n'.join(lines)+'\n****END OF INPUT****\n'
    (tmp_path/'calc.out').write_text(text+'ORCA TERMINATED NORMALLY\n')
    with pytest.raises(ValueError, match='failure signature'):
        bench.extract(tmp_path, deck)
