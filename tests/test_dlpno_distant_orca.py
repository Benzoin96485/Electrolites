"""Integrity of the historical ORCA 7.0.0 controls, independent of our solver."""
import json
from pathlib import Path

import pytest

from benchmarks.dlpno_distant_orca import cases, compare, ledger_cases, read


def test_archive_separates_dipole_screen_from_crude_elimination():
    # A later line can share the label of the first dipole-only report.
    text = """Program Version 7.0.0
Total Energy : -132.10977908241 Eh
TCutPre = 1e-6
16 OF   36 PAIRS WERE SKIPPED
sum of pair energies estimated for screened out pairs ... -0.000000456709 Eh
sum of pair energies estimated for screened out pairs ... -0.000001500000 Eh
FINAL SINGLE POINT ENERGY -132.523194929064
ORCA TERMINATED NORMALLY"""
    parsed = read(text, off=False)
    assert parsed['dipole'] == -4.56709e-7
    assert parsed['skipped'] == [16] and parsed['candidates'] == [36]
    with pytest.raises(ValueError, match='Incomplete'):
        read(text.split('ORCA TERMINATED')[0], off=False)


def test_archive_differences_isolate_the_reference_change():
    path = Path(__file__).parents[1]/'benchmarks/data/dlpno_distant_orca7.json'
    archive = json.loads(path.read_text())
    rows = archive['runs']
    assert set(rows) == set(dict(cases()))
    assert {r['version'] for r in rows.values()} == {'7.0.0'}
    calc = compare(rows)
    assert calc == archive['comparison']
    for d in (10, 14):
        ref = rows[f'bare{d}_reg']
        assert ref['skipped'] == [16]
        assert abs(calc[f'he{d}']['double_difference']) < 1.e-11
        for name in ('rad', 'far', 'rev', 'qro'):
            key = f'{name}{d}'
            item = calc[key]
            assert rows[key+'_reg']['skipped'] == [32]
            assert item['strong_delta'] == 0.
            # Observed discrepancy in these archived runs. This number is
            # deliberately not an acceptance target for Electrolites.
            assert abs(item['double_difference']-3*ref['dipole']) < 3.e-12


def test_archived_hfld_and_led_controls_distinguish_energy_and_decomposition():
    path = Path(__file__).parents[1]/'benchmarks/data/dlpno_distant_ledger_orca7.json'
    rows = json.loads(path.read_text())['runs']
    assert set(rows) == set(dict(ledger_cases()))
    for name, value in rows.items():
        if name.startswith('off-'):
            continue
        other = rows['off-'+name]
        assert abs(value['scf']-other['scf']) < 1.e-10
        if name.startswith('led-closed'):
            # The weak total has nine decimal places in ORCA 7.0.0.
            assert abs(value['weak_residual']-value['dipole']) < 5.1e-10
            assert abs(other['weak_residual']) < 5.1e-10
            assert value['inter_weak'] == 0. and other['inter_weak'] < 0.
    hf = rows['hfld-closed-14']
    other = rows['off-hfld-closed-14']
    assert hf['dipole'] < 0. and abs(hf['scf']-hf['total']) < 1.e-12
    assert abs(other['total']-other['scf']+6.1943e-8) < 1.e-12
