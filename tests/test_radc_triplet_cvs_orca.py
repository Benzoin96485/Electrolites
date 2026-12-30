"""Native core probes remain separate from the numerical triplet control."""
from hashlib import sha256
import json
import re

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.radc_triplet_cvs_orca import DATA, inputs, read


def test_native_spin_and_core_controls():
    rows = json.loads(DATA.read_text())
    decks = dict(inputs())
    assert [r['case'] for r in rows] == [*decks, 'spin-controls']
    all_e, docvs, target, full, steom, ref = rows
    for row in rows[:-1]:
        assert row['input_sha256'] == sha256(decks[row['case']].encode()).hexdigest()
        assert re.fullmatch('[a-f0-9]{64}', row['output_sha256'])
        assert row['version'] == '7.0.0' and row['status'] == 0
    assert docvs['right_length'] == all_e['right_length']
    for row in (all_e, docvs, target):
        assert row['normal'] and not row['svd_error']
        assert len(row['roots']) == len(row['right_length']) == 4
        assert max(x[-1] for x in row['right_length']) > .05
        for i, mult, ev, _ in row['right_length']:
            assert mult == 1 and row['roots'][i-1]['leading'][0] != 0
            assert min(abs(np.array(ref['singlet_ev'])-ev)) < 4.e-4
            assert min(abs(np.array(ref['triplet_ev'])-ev)) > .1
    assert not full['normal'] and full['svd_error'] and not full['roots']
    assert steom['normal'] and len(steom['roots']) == 4
    for root in steom['roots']:
        assert root['spin_square'] == 2. and root['active_percent'] > 99.
        assert root['ev'] > 500. and root['leading'][0] == 0
    assert_allclose(ref['core_ev'], ref['projected_core_ev'], rtol=0., atol=1.e-9)
    assert max(ref['errors'].values()) < 1.e-7


def test_zero_exit_error_and_modified_input(tmp_path):
    text = dict(inputs())['full']
    (tmp_path/'calc.inp').write_text(text)
    (tmp_path/'rc').write_text('0')
    (tmp_path/'calc.out').write_text('Error, in SVD compression\nerror termination in MDCI\n')
    row = read(tmp_path, text)
    assert not row['normal'] and row['svd_error'] and not row['roots']
    with pytest.raises(ValueError, match='differs'):
        read(tmp_path, text+' ')
