"""Independent ORCA component controls and open-shell graph limits on the CPU."""
import numpy as np
import pytest

from benchmarks.hfld_led import CASES, calculate, inputs, run


def test_orca_mechanism_ledger():
    for ref in CASES.values():
        # The four printed mechanism energies are rounded to 1 nEh.
        disp = ref['local_dipole'] + ref['cross']
        assert abs(disp + ref['weak'] - ref['dispersion']) < 2.1e-9
        assert abs(disp + ref['to_first'] + ref['to_second'] - ref['strong']) < 2.1e-9
        assert abs(ref['hf'] + ref['dispersion'] - ref['total']) < 1e-9


def test_water_hydroxyl_screening_controls():
    normal, small, full = [CASES['water_oh_'+k] for k in ('fixed', 'limit', 'nopno')]
    assert small['input'].replace('TCutPNO 1e-14', 'TCutPNO 0') == full['input']
    assert normal['weak'] < -1e-5
    for term in ('strong', 'singles', 'weak', 'dispersion'):
        assert abs(small[term]-full[term]) < 1e-9
    # The ROHF guess must reach the UHF solution used by the ORCA control.
    mf, groups, opts = inputs('water_oh_nopno')
    assert abs(mf.e_tot-full['hf']) < 1e-8
    assert groups == [[0, 1, 2], [3, 4]]
    assert opts['LMP2_MODE'] == 'iterative'
    assert opts['T_CUT_PNO'] == opts['T_CUT_PNO_MP2'] == 0.


@pytest.mark.parametrize('name', [
    'water_fixed', 'water_limit_fixed', 'water_dm',
    'he2_limit_pm', 'hydrogen_limit_pm', 'water_limit_pm', 'water_pm', 'heh', 'hehshort', 'heh2',
])
def test_energies_and_mechanisms(name):
    row = run(name, localizer=None if name.endswith('_pm') else 'boys_scdm')
    assert row['components_passed'], row['errors']


@pytest.mark.parametrize('name', ['h3', 'heoh'])
def test_open_shell_ld_independent_of_singles(name):
    # This smaller assertion deliberately covers LD alone. Strong doubles
    # and singles in these systems still disagree with ORCA.
    row = run(name, localizer='boys_scdm')
    assert abs(row['errors']['dispersion']) <= 1e-8


@pytest.mark.parametrize('rohf', [True, False])
def test_open_shell_weak_and_external_domains(rohf):
    mf, _, opts = inputs('heh2', rohf=rohf)
    for cut, count in [(0., 3), (2e-4, 1), (1., 0)]:
        s, x, ld = calculate(mf, [[0], [1], [2]], dict(opts, T_CUT_PAIRS=cut),
                             gpu=False, localizer='boys')
        if not count:
            assert s.fragment_plan.weak_only and 'ccsd' not in s.e
            assert abs(ld - s.e['lmp2']) < 1e-12
            continue
        graph = s.pair_domains
        assert graph.edges.sum() == 2*count
        assert graph.external.sum() == (6 if count == 3 else 0)
        assert (abs(graph.weak.sum()) > 1e-8) == (count == 1)
        assert abs(graph.weak.sum()-s.e['weak']) < 1e-12
        assert abs(x.pairs.sum()-s.e['lccsd']) < 1e-10
        for k, t in s.T2.items():
            if not graph.edges[s._sp(k)]:
                np.testing.assert_allclose(t, 0., atol=1e-14, rtol=0.)
