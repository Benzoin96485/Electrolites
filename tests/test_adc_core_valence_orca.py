"""Synthetic parser checks for the unsupported ORCA core diagnostics."""
import pytest

from benchmarks.adc_core_valence_orca import input_deck, read


def test_termination_and_labels(tmp_path):
    path = tmp_path / 'target'
    path.mkdir()
    (path / 'adc.inp').write_text(input_deck(path.name))
    (path / 'status').write_text('0')
    output = path / 'adc.out'
    text = ('The EOM iterations have converged\nADC(2) RESULTS (RHS)\n'
            + ''.join(f'IROOT= {i}: 0.5 au {e} eV\n 0.2 1 -> 6\n -0.6 3 -> 5\n'
                      for i, e in enumerate([3., 4., 2., 1.], 1)))
    output.write_text(text+'Error, in SVD compression\nORCA finished by error termination in MDCI\n')
    row = read(path)
    assert row['svd_error'] and not row['completed'] and 'ev' not in row
    output.write_text(text+'SPECTRUM FOR RIGHT TRANSITION MOMENTS\n'
                      + ''.join(f'  0-1A  ->  {i}-1A   {e}.01\n'
                                for e, i in enumerate([4, 3, 1, 2], 1))
                      + 'ORCA TERMINATED NORMALLY\n')
    row = read(path)
    assert row['completed'] and row['ground_rows'] == 4 and row['excited_rows'] == 0
    assert row['right_ev'] == [3.01, 4.01, 2.01, 1.01]
    assert row['leading'] == [[3, 5, -.6]]*4
    (path / 'adc.inp').write_text(input_deck('frozen'))
    with pytest.raises(ValueError, match='input file'):
        read(path)
