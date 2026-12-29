"""ORCA 7 SOC plot controls. The tests use no external executables."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import cas_xray as bench, cas_xray_mapspc as plot, cas_xray_rixs as legs


def test_weight_roundtrip(tmp_path):
    src = tmp_path/'original'
    src.write_text(plot.probe([1, 1j]))
    dest = tmp_path/'copy'
    e, raw = bench.read_rixs(src)
    assert_allclose((e-e[0])*plot.EV, [0., 2., 472., 472.7], atol=2.e-9, rtol=0.)
    assert_allclose(raw[0][-1][:, 0, 1], [1.e-3, 1.e-3j])
    w = np.array([[1.e-6, -1.e-6]])
    plot.replace_weights(src, dest, w)
    en, changed, weights = bench.read_rixs(dest, weights=True)
    np.testing.assert_array_equal(weights, w)
    np.testing.assert_array_equal(e, en)
    np.testing.assert_array_equal(raw[0][-1], changed[0][-1])
    assert src.read_text() == plot.probe([1, 1j])
    before, after = src.read_text().split(), dest.read_text().split()
    assert [j-len(before) for j, (a, b) in enumerate(zip(before, after, strict=True))
            if a != b] == [-2]
    with pytest.raises(FileExistsError):
        plot.replace_weights(src, dest, w)


def test_bad_scattering_files(tmp_path):
    f = tmp_path/'in'
    text = plot.probe([1, 1j])
    rows = text.splitlines()
    for invalid in (text.replace('socrixs', 'rixs'), text.replace('2 1\n', '2 0\n', 1),
                    text.replace('1 2 0 1', '1 3 0 1'), text.replace('\n3 ', '\n2 '),
                    text.replace('\n3 ', '\n3.5 '), text.replace('-100.0 ', 'nan '),
                    text.replace('1.000000000000e-06', 'nan'), text.removesuffix('-1\n'),
                    '\n'.join(rows[:6]+[line.rsplit(None, 1)[0] for line in rows[6:8]]+['-1'])):
        f.write_text(invalid)
        with pytest.raises(ValueError):
            bench.read_rixs(f)


def test_two_poles(tmp_path):
    # At the first pole the relative phase between the two inverse
    # complex denominators is neither 0 nor pi.
    x = np.array([472., 472.35])
    loss = np.array([2., 3.])
    f = tmp_path/'case'
    planes = {}
    for phase in (1, -1, 1j, -1j):
        f.write_text(plot.probe([1, phase]))
        e, raw, w = bench.read_rixs(f, weights=True)
        planes[phase] = plot.model(e, raw, w, (x, loss))
    equal, opposite, plus, minus = (planes[k] for k in (1, -1, 1j, -1j))
    for p in (opposite, plus, minus):
        assert_allclose(p[2:], equal[2:])
    assert_allclose(plus[0], minus[0])
    assert_allclose(plus[0], plus[2])
    assert abs(plus[1, 0, 0]-minus[1, 0, 0]) > .8*plus[2, 0, 0]
    r = .2/abs(.7-.2j)
    assert_allclose(equal[0, 0, 0]/equal[2, 0, 0], (1+r)**2/(1+r*r))
    assert_allclose(equal[1, 0, 0]/equal[2, 0, 0], (1+3*r*r)/(1+r*r))
    damping = np.exp(-((e[1]-e[0])*plot.EV-loss)**2)
    assert_allclose(equal[2]/equal[3], np.broadcast_to(damping, equal[3].shape))


def test_plane_validation(tmp_path):
    grid = np.linspace(0., 1., 41)
    mesh = np.stack(np.meshgrid(grid, grid, indexing='ij'), -1).reshape(-1, 2)
    table = np.column_stack([mesh, np.ones(len(mesh))])

    def write(part, data):
        np.savetxt(tmp_path/('case'+plot.SUFFIX+'.'+part+'_rixs.dat'), data)

    write('total', table)
    write('direct', table*[1, 1, -.5])
    write('interference', table*[1, 1, 1.5])
    window = (0., 1., 0., 1.)
    _, total, direct = plot.read_maps(tmp_path, window)
    assert total.shape == direct.shape == (41, 41)
    assert np.all(direct == -.5)
    write('direct', table)
    with pytest.raises(ValueError, match='inconsistent'):
        plot.read_maps(tmp_path, window)
    for bad in (table[:-1], table[::-1], table*[1, 1, np.nan]):
        write('total', bad)
        with pytest.raises(ValueError, match='unexpected'):
            plot.read_maps(tmp_path, window)


def test_archived_plot_checks():
    report = json.loads(plot.DATA.read_text())
    controls = report['controls']
    assert len(controls) == 10
    for c in controls.values():
        assert max(c['modulus'], c['direct']) < 1.e-9
    assert controls['single']['complex_pole'] < 1.e-10
    assert controls['equal']['complex_pole'] > .45
    assert controls['opposite']['complex_pole'] > 1.
    assert controls['q5']['bare_loss'] < .002
    assert controls['q02']['bare_loss'] > .2
    assert controls['equal'] == controls['common_phase'] == controls['soc']
    cases = report['cases']
    phase = json.loads(legs.DATA.read_text())
    assert set(cases) == set(phase)
    assert sum(r['negative_weights'] for r in cases.values()) == 94388
    assert sum(r['negative_direct'] for r in cases.values()) == 3261
    for key, row in cases.items():
        assert row['products'] == phase[key]['products']
        assert row['signed'] < 1.e-10
        assert max(row['modulus'], row['direct'], row['copy_direct']) < 1.e-9
        assert row['bare_loss'] > .01
        assert row['copy_total'] == row['negative_copy'] == 0
    assert cases['ti/xas_l']['negative_direct'] == 954
    assert cases['ti/xas_l']['complex_pole'] > .22
    assert cases['nh2/xas']['negative_direct'] == 1362
