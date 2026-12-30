"""Controls for the full-space and strictly positive PNO cutoffs."""
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import dlpno_fragment_field_null as null
from benchmarks import dlpno_fragment_field_orca as native


@pytest.mark.parametrize('geometry', ['full', 'tilted'])
@pytest.mark.parametrize('kind', ['rohf', 'uhf'])
def test_loss_of_one_beta_direction(kind, geometry):
    archive = Path(native.__file__).parent/'data'/'dlpno_fragment_field_orca.json'
    records = json.loads(archive.read_text())
    fields = records['fields_au']
    base = f'{geometry} {kind} mp2 '
    energies = records['energies_Eh']
    pnos = records['open_mp2_PNOs']

    def series(control):
        values = energies[base+control]
        return native._compare(dict(zip(fields, values, strict=True)).__getitem__)

    # Same native input, changing only TCutPNO from 1e-14 to zero.
    projected, full = series('expanded'), series('zero')
    assert pnos[base+'expanded'] == [12, 13, 13]
    assert pnos[base+'zero'] == records['open_mp2_nrPAOs']
    np.testing.assert_allclose(energies[base+'zero'], energies[base+'canonical'],
                               atol=1.1e-12, rtol=0.)
    assert energies[base+'decoupled'] == energies[base+'decoupled-zero']
    row = null.check(kind, geometry, backend='cpu' if kind == 'uhf' else None)
    assert row['smallest_retained'] > 1.e-10
    assert abs(row['uncoupled_error']) < 1.e-14
    assert abs(row['loss']-(projected['energy']-full['energy'])) < 1.e-11
    assert abs(row['projected']-row['full']-row['loss']) < 1.e-15
    change = projected['extrapolations'][0]-full['extrapolations'][0]
    assert abs(change-row['dipoles']['loss']) < 4.e-9
    if kind == 'rohf':
        return
    for name, energy in row['ump2'].items():
        assert abs(energy['error']) < 1.e-10
        assert abs(energy['dipole']-row['dipoles'][name]) < 2.e-8
    change = row['ump2']['projected']['dipole']-row['ump2']['full']['dipole']
    assert abs(change-row['dipoles']['loss']) < 1.e-9


def test_scalar_controls_and_open_shell_rank_parser():
    raw = """
Average number of nrPAOs per pair:
alpha/alpha:             13.0
beta/beta:               -nan
alpha/beta (alpha):      13.0
alpha/beta (beta):       14.0

Average number of PNOs per pair:
alpha/alpha:             12.0
beta/beta:               -nan
alpha/beta (alpha):      13.0
alpha/beta (beta):       13.0
"""
    assert native._open_ranks(raw) == dict(nrpaos=[13, 13, 14], pnos=[12, 13, 13])
    a = native.deck('uhf', 'mp2', .0001)
    assert a.replace('TCutPNO 1e-14', 'TCutPNO 0.0') == native.deck('uhf', 'mp2', .0001, 'zero')
    assert a != native.deck('uhf', 'mp2', .0001, geometry='tilted')
    assert 'FCut 1.0' in native.deck('rohf', 'mp2', 0., 'decoupled-zero')
    assert '%mp2' not in native.deck('rohf', 'mp2', 0., 'canonical')
    assert 'DLPNO-CCSD' in native.deck('rhf', 'ccsd', 0.)
    assert 'TolE 1e-13' in native.deck('uhf', 'mp2', 0., 'canonical', tol_e=1.e-13)
    with pytest.raises(ValueError):
        native.deck('uhf', 'mp2', 0., tol_e=0.)
    with pytest.raises(ValueError):
        native.deck('rhf', 'ccsd', 0., 'zero')
    report = native._compare(lambda x: -2.+3*x+1.e5*x**3)
    np.testing.assert_allclose(report['extrapolations'], -3., atol=3.e-12, rtol=0.)
