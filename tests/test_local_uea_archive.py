"""Acceptance rules for the ORCA UHF-EA controls."""
import json
import numpy as np
import pytest

from benchmarks.local_uea import DATA, _cases, _extract


def test_unrestricted_ea_archive():
    data = json.loads(DATA.read_text())
    ext = data['external']
    assert set(ext) == set(_cases()) and len(ext) == 50
    assert all(('energy' in row) == (row['status'] == 'normal') for row in ext.values())
    aborted = [k for k, v in ext.items() if 'before_abort' in v]
    assert len(aborted) == 14
    for key in aborted:
        row = ext[key[:-2]]
        assert ext[key]['before_abort'] == row.get('energy', row.get('printed'))
    assert ext['BT5repeatBeta'] == ext['BT5longBeta']
    assert ext['BT5longBeta']['residual'] > 100
    assert ext['BT5longBeta']['fake_roots'] == [1, 2, 3, 4, 5]
    assert ext['BT5nofakeBeta']['status'] == 'EOM failed to converge'
    for spin, nearest in [('alpha', 14), ('beta', 4)]:
        row = data['host']['0_'+spin]
        assert row['dense']['iterative_error'] < 1e-8
        w = np.array(row['dense']['energy'])
        assert max(row['dense']['imag']) < 1e-10
        np.testing.assert_allclose(w[:5], row['canonical']['energy'], rtol=0, atol=1e-7)
        np.testing.assert_allclose(row['bt']['residue'], row['canonical']['residue'],
                                   rtol=0, atol=1e-6)
        for tag, target in [('BTzero', nearest), ('RIunfiltered', 3)]:
            x = ext[tag+spin.capitalize()]['energy']
            assert np.argmin(abs(x[2]-w)) + 1 == target
            np.testing.assert_allclose(x, w[[0, 1, target-1]], rtol=0, atol=2e-4)


@pytest.mark.parametrize('warning,residual,expected', [
    ('', '0.000000000100', 'normal'),
    ('', '113.648984909284', 'unresolved residual'),
    ('Faking convergence for IROOT =  1', '0.000000000000', 'early stop reported as converged'),
])
def test_normal_termination_is_insufficient(tmp_path, warning, residual, expected):
    (tmp_path / 'test.inp').write_text('NRoots 1\n')
    (tmp_path / 'test.out').write_text(f"""Program Version 7.0.0
|  1> NRoots 1
|  2> ****END OF INPUT****
{warning}
  4 0.0000000003 {residual} 0.002
 *** CONVERGENCE OF RESIDUAL NORM REACHED ***
IROOT= 1: 0.20 au
Percentage singles character=   14.5
ORCA TERMINATED NORMALLY
""")
    row = _extract(tmp_path, 'control')
    assert row['status'] == expected and ('energy' in row) == (expected == 'normal')
    (tmp_path / 'test.inp').write_text('NRoots 2\n')
    with pytest.raises(ValueError, match='input and output disagree'):
        _extract(tmp_path, 'control')
