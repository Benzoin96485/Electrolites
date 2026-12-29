"""Molecular interaction factors and atomic basis replacements."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ndo as bench
from electrolites._ndo_integrals import resonance
from electrolites._ndo_parameters import parameters
from electrolites.ndo import NDO
from test_ndo import make


DATA = json.loads(bench.CUSTOM.read_text())


def test_custom_decks():
    errors = bench.replay(DATA)
    assert len(errors['custom energy']) == len(DATA) == 72
    assert max(errors['custom energy']) < 3.8e-6


@pytest.mark.parametrize('method,u', [('CNDO_1', -13.06), ('INDO_2', -17.371)])
@pytest.mark.parametrize('coeff', [.8, 1.3])
def test_hydrogen_charge_and_overlap_powers(method, u, coeff):
    row = DATA[f'custom/{method}_h2_{round(100*coeff)}']
    mf = bench.reference(row['deck'])
    r = .74/bench.BOHR
    t = 1.2*r
    overlap = np.exp(-t)*(1+t+t*t/3)
    gamma = (1-np.exp(-2*t)*(1+11*t/8+3*t*t/4+t**3/6))/r
    energy = (1/r+(2*u-18*coeff**2*overlap)/bench.EV
              + .5*coeff**4*5*1.2/8-1.5*gamma)
    assert_allclose([row['energy'], mf.kernel()], energy, rtol=0., atol=6.e-13)


@pytest.mark.parametrize('case', ['INDO_2_co_s2', 'INDO_2_co_p2', 'INDO_2_cuh_cd2',
                                  'INDO_2_cuh_80', 'ZINDO_S_cu2_all', 'INDO_2_pd2_all'])
def test_custom_gradients(case):
    record = DATA['custom/'+case]
    mf = bench.reference(record['deck'])
    mf.kernel(bench.determinant(record), mom=True)
    xyz = mf.mol.atom_coords()
    density = mf.make_rdm1()
    grad = mf.gradient()
    direction = np.array([.31, .17, -.52])
    points = []
    step = .0005
    for offset in (-2, -1, 1, 2):
        displaced = xyz.copy()
        displaced[1] += offset*step*direction
        mol = mf.mol.set_geom_(displaced, unit='Bohr', inplace=False)
        points.append(mf.reset(mol).energy_tot(density))
    fd = np.dot([1, -8, 8, -1], points)/(12*step)
    assert_allclose(grad[1] @ direction, fd, rtol=0., atol=3.e-9)


@pytest.mark.parametrize('name,entries', [
    ('SS_SIGMA', [(0, 0)]), ('SP_SIGMA', [(0, 3), (3, 0)]), ('SD_SIGMA', [(0, 6), (6, 0)]),
    ('PP_SIGMA', [(3, 3)]), ('PP_PI', [(1, 1), (2, 2)]),
    ('PD_SIGMA', [(3, 6), (6, 3)]), ('PD_PI', [(1, 7), (2, 5), (7, 1), (5, 2)]),
    ('DD_SIGMA', [(6, 6)]), ('DD_PI', [(5, 5), (7, 7)]), ('DD_DELTA', [(4, 4), (8, 8)])])
def test_single_local_channel(name, entries):
    a, b = [parameters(z, 'INDO/2') for z in ('Cu', 'Sc')]
    direction = np.array([0., 0., 4.1])
    base, _ = resonance(a, b, direction)
    mf = NDO(make('INDO_2_cuh').mol, interaction_factors={name.lower(): .31})
    h, dh = mf._resonance(a, b, direction)
    reverse, dr = mf._resonance(b, a, -direction)
    expected = base.copy()
    for i, j in entries:
        assert abs(base[i, j]) > 1.e-7
        expected[i, j] *= .31
    assert_allclose(h, expected, atol=2.e-15)
    assert_allclose(h.T, reverse, atol=2.e-15)
    assert_allclose(-dh.swapaxes(-1, -2), dr, atol=2.e-15)


def test_custom_guards():
    mol = make('INDO_2_co').mol
    for kw in ({'pp_pi': .6, 'interaction_factors': {'PP_PI': .6}},
               {'interaction_factors': {'DD_PI': 1, 'dd_pi': 1}},
               {'interaction_factors': {'FF_SIGMA': 2}}, {'interaction_factors': ('sp',)},
               {'interaction_factors': {'SS_SIGMA': np.nan}}):
        with pytest.raises(ValueError):
            NDO(mol, **kw)
    for options in ({'zs1': 0.}, {'Cs1': 0.}, {'nzs': 2}, {'NZP': 3},
                    {'NzP': 2, 'zp2': -.3, 'cp2': .2}, {'cp2': 1}, {'nzp': 1.5},
                    {'zs1': 1.4, 'Zs1': 1.5}, {'zd1': 1.}):
        with pytest.raises(ValueError):
            NDO(mol, parameters={'C': options})
    assert parameters('Y', 'INDO/2', {'NZD': 1, 'cD1': 1.}).shells[2] == (4, 3.83698, 1.)
