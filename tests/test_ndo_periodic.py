"""Checks for 4d, Ca and iodine parameters, electron counts and root sets."""
from collections import Counter
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ndo as bench
from electrolites._ndo_parameters import parameters
from electrolites.ndo import NDO

DATA = json.loads(bench.EXTENDED.read_text())


def check_replay(backend):
    errors = bench.replay(DATA, backend)
    assert len(DATA) == 229
    assert Counter(v['failure'] for v in DATA.values() if 'failure' in v) == {
        'unconverged': 21, 'electron parity': 36}
    for subset, n in (('heavy1', 50), ('heavy1q', 34), ('heavy1d', 20)):
        err = errors[subset+' energy']
        assert len(err) == n and max(err) < 5.e-6
    assert len(errors['CIS assigned energies']) == 1122
    assert max(errors['CIS assigned energies']) < 3.7e-6
    assert max(errors['summed strengths']) < 3.5e-4
    unmatched = errors['ZrH4 unmatched 8-root spectrum']
    assert len(unmatched) == 4 and max(unmatched) > .03


def test_archive():
    check_replay('cpu')


@pytest.mark.parametrize('method', ['INDO_2', 'ZINDO_S'])
@pytest.mark.parametrize('symbol,core', [('Y', 3), ('Zr', 4)])
@pytest.mark.parametrize('n', [1, 2])
def test_correct_electron_and_ionic_charges(method, symbol, core, n):
    suffix = method+'_'+symbol.lower()+('2' if n == 2 else '')
    normal, population, fixed = [DATA['electron_'+k+'/'+suffix] for k in ('normal', 'sd', 'fixed')]
    assert normal['nel'] == population['nel'] == (core-1)*n
    assert fixed['nel'] == core*n
    mf = bench.reference(fixed['deck'])
    assert mf.nelectron == fixed['nel']
    assert_allclose(mf.energy_nuc(), fixed['nuclear'], atol=1.e-10, rtol=0.)
    assert normal['nuclear'] == population['nuclear']
    if n == 2:
        assert_allclose(normal['nuclear']/fixed['nuclear'], ((core-1)/core)**2, atol=1.e-10)
    # Adjusting shell occupations cannot be allowed to remove an electron.
    shifted = NDO(mf.mol, method, parameters={symbol: {'nd': float(core-2), 'ns': 2.}})
    assert shifted.nelectron == core*n
    assert shifted.energy_nuc() == mf.energy_nuc()


@pytest.mark.parametrize('method,mult,indices,shift', [
    ('CNDO_2', '1', [6, 7], .017847), ('CNDO_2', '3', [2, 3], .891980),
    ('ZINDO_1', '1', [7], .040779), ('ZINDO_1', '3', [6], .008377)])
def test_zrh4_cis_root_set_recovers_with_more_roots(method, mult, indices, shift):
    small, medium, large = [DATA[k+'/'+method+'_zrh4'] for k in ('newcis', 'larger16', 'larger28')]
    obs = [np.array(v[mult])[:, 0]/bench.EV for v in (small, medium, large)]
    expected = np.zeros(8)
    expected[indices] = shift
    assert_allclose((obs[0]-obs[2][:8])*bench.EV, expected, atol=6.e-7, rtol=0.)
    assert_allclose(obs[1], obs[2][:16], atol=1.e-7, rtol=0.)
    mf = bench.reference(large['deck']).run()
    assert_allclose(mf.cis(28, singlet=mult == '1').energies, obs[2], atol=4.e-6, rtol=0.)


@pytest.mark.parametrize('case', ['heavy1/INDO_2_hi', 'heavy1/ZINDO_S_cah2', 'heavy1/INDO_2_agcl',
                                  'heavy1q/INDO_2_yf3', 'heavy1q/ZINDO_1_zrh4', 'heavy1/INDO_2_cdh2'])
def test_heavy_gradients(case):
    record = DATA[case]
    mf = bench.reference(record['deck'])
    mf.kernel(bench.determinant(record), mom=True)
    xyz, dm = mf.mol.atom_coords(), mf.make_rdm1()
    direction = np.random.default_rng(301).normal(size=xyz.shape)
    direction /= np.linalg.norm(direction)
    step = .001
    values = []
    for factor in (-2, -1, 1, 2):
        mol = mf.mol.set_geom_(xyz+step*factor*direction, unit='Bohr', inplace=False)
        moved = NDO(mol, mf.method)
        values.append([moved.energy_tot(dm), moved.kernel(dm, mom=True)])
    derivative = np.dot([1, -8, 8, -1], values)/(12*step)
    assert_allclose(derivative, np.sum(mf.gradient()*direction), atol=3.e-9, rtol=0.)


def test_element_and_parameter_boundaries():
    with pytest.raises(ValueError, match='no NDO parameters'):
        parameters('I', 'ZINDO/S')
    with pytest.raises(ValueError, match='no NDO parameters'):
        parameters('Ca', 'INDO/2')
    assert parameters('I', 'INDO/2').core == 7
    ca = parameters('Ca', 'INDO/S')
    assert ca.core == 2
    assert ca == parameters('Ca', 'INDO/S', {'betas': -2., 'betap': -2.})
    with pytest.raises(ValueError, match='positive'):
        parameters('O', 'INDO/S', {'betap': -2.})
    for valence, symbol in enumerate('Y Zr Nb Mo Tc Ru Rh Pd Ag Cd'.split(), 3):
        atom = parameters(symbol, 'ZINDO/1')
        assert (atom.core, atom.nbf) == (valence, 9)
        assert [s[0] for s in atom.shells] == [5, 5, 4]
