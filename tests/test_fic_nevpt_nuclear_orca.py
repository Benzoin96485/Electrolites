"""Independent ORCA 7.0.0 energy differences for the CASSCF nuclear gradient."""
import json

import pytest

from benchmarks.fic_nevpt_nuclear_orca import DATA, replay


@pytest.mark.parametrize('frozen', [0, 1])
def test_orca_seventh_order(frozen):
    report = replay(json.loads(DATA.read_text()), frozen)
    print(report)
    # Nine decimals in each increment allow 1.875e-7 Eh/bohr roundoff
    # after extrapolation. The twelve-decimal total is more discriminating.
    assert report['order_errors'][-1] < 2e-7
    assert report['total_errors'][-1] < 2e-9
    assert report['total_errors'][1] < .26*report['total_errors'][0]
