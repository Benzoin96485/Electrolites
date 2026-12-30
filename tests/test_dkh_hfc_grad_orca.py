"""Do the archived SOC0 displacements test the same operator convention?"""
import numpy as np
import pytest

from benchmarks import dkh_hfc_grad_orca as bench


def test_displacements():
    archive = bench.archive()
    assert archive['version'] == 'ORCA 7.0.0'
    assert archive['step_bohr'] == bench.STEP
    assert len(archive['records']) == 72
    rows = np.array(list(archive['records'].values()))
    assert rows.shape == (72, 12)
    assert np.isfinite(rows).all()
    assert np.all((rows[:, 1] >= 0.) & (rows[:, 1] < 1.e-12))
    assert len(set(dict(bench.inputs()).values())) == 72


@pytest.mark.parametrize('case', bench.CASES)
def test_one_electron(case):
    row = bench.compare(bench.archive()['records'], 'base', case, fresh=True)
    assert row['energy'] < 1.e-9
    assert row['local_fd'] < 2.e-9
    assert row['prediction'] < 1.e-11
    assert row['predicted_stencil'] < 1.e-10
    if case in ('dkh11', 'dkh21'):
        assert row['mixed_iso'] == 0.
        assert row['full'] < 2.e-9
    else:
        assert row['full'] > 3.e-4
        # Half a mixed derivative alone still misses a resolvable contribution.
        assert 50*row['change'] < row['half'] < 2.e-6
        # The separate DIA line prints four decimals after scaling by 1e6.
        rounding_bound = (1+8+8+1)*.5e-10/(12*bench.STEP)
        assert abs(row['printed_dia'] - .5*row['mixed_iso']) < rounding_bound
