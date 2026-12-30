"""Frozen ORCA 7.0.0 controls for the one-electron DKH hyperfine model."""
import numpy as np
import pytest

from benchmarks import dkh_hfc_orca as audit


def test_archive():
    data = audit.archive()
    assert data['version'] == 'ORCA 7.0.0'
    records = data['records']
    assert len(records) == len(list(audit.inputs())) == 86
    failures = {k for k, row in records.items() if 'failed' in row}
    assert failures == {f'{s}/z4.0_{i}' for s in ('more', 'nucorb') for i in (1, 2)}
    for k, row in records.items():
        if k in failures:
            assert 'raw' not in row and row['iterations'] == 128 and row['residual'] > .6
            continue
        assert np.isclose(np.trace(row['raw'])/3, row['ORB'][-1]+row['DIA'][-1],
                          atol=1.01e-4, rtol=0.)
    # Same ground state, looser response residual in the default calculation.
    a, b = (records[f'{group}/ph2_dkh11'] for group in ('pilot', 'tight'))
    assert abs(a['energy']-b['energy']) < 1.e-11
    assert b['residual'] < 1.e-12 < 1.e-6 < a['residual']
    assert abs(a['ORB'][-1]-b['ORB'][-1]) > 40.


def test_reverse_response_on_identical_decks():
    decks = dict(audit.inputs())
    data = audit.archive()['records']
    pairs = 0
    for key, text in decks.items():
        if not key.startswith('nucorb/'):
            continue
        forward, = [k for k, t in decks.items()
                    if t == text.replace(' AvoidSOC0Resp true\n', '')]
        a, b = data[forward], data[key]
        assert abs(a['energy']-b['energy']) < 1.e-10
        if 'failed' in a:
            assert 'failed' in b
            continue
        np.testing.assert_allclose(a['raw'], b['raw'], rtol=0., atol=3.e-6)
        assert max(a['residual'], b['residual']) < 1.e-12
        pairs += 1
    assert pairs == 32


def test_reject_bad_inputs(tmp_path):
    deck = next(iter(audit.inputs()))[1]
    (tmp_path/'calc.inp').write_text(deck+' ')
    with pytest.raises(ValueError, match='input mismatch'):
        audit.parse(tmp_path, deck)
    (tmp_path/'calc.inp').write_text(deck)
    (tmp_path/'calc.out').write_text('ORCA TERMINATED NORMALLY\n')
    with pytest.raises(ValueError, match='mismatched ORCA'):
        audit.parse(tmp_path, deck)


@pytest.mark.parametrize('group,zeta,r', [
    (name, x, r) for name, cases in audit.MODELS.items() for x, r in cases])
def test_p_shell(group, zeta, r):
    result = audit.pcheck(audit.archive()['records'], group, zeta, r)
    assert result['energy'] < 3.e-11
    assert result['gap'] > 1.e-3
    assert result['h_coeff'] < .001
    assert abs(result['mixed']-result['direct']) < .0001
    if zeta == 4.:
        assert result['failed'] and 'orbital_2' not in result
        return
    # Check the two operators separately using unrounded AO densities.
    assert abs(result['soc_ratio']-result['soc_four_ao']) < 2.e-12
    assert abs(result['noc_ratio']-result['noc_four_ao']) > 8.e-5
    assert abs(result['noc_ratio']-result['noc_reversed']) < 1.6e-8
    assert abs(result['noc_ratio']+result['noc_four_ao']-2.) < 3.e-8
    if zeta >= 3.:
        assert abs(result['noc_ratio']-result['noc_reversed']) < 1.e-12
    # Both ORB values are printed to four decimal places. Only the
    # diagnostic ratio with the reversed NOC correction fits these pairs.
    assert abs(result['positive']-result['orbital_2']) > .004
    assert abs(result['reversed']-result['orbital_2']) < 1.01e-4
    assert abs(.5*result['direct']-result['dia']) < 5.1e-5


def test_first_and_second_order_on_same_orbitals():
    data = audit.archive()['records']
    first, second = [audit.compare(data, 'tight', 'base', tag) for tag in ('dkh21', 'dkh22')]
    assert max(abs(x['energy']) for x in (first, second)) < 1.e-10
    assert first['difference'] < 1.e-9
    assert first['dia'] == first['orca_dia'] == 0.
    assert 2.e-5 < second['difference'] < 3.e-5
    assert abs(.5*second['dia']-second['orca_dia']) < 1.e-10
