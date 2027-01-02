"""Finite-wavelength absorption differences for the two circular polarizations."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.adc_ops import reference, real_space
from benchmarks import ops_wave_ecd as bench
from electrolites import ops, xas, ecd


def _root(spin, tda, **kw):
    mf = bench.stable(reference(spin, **kw))
    td = mf.TDA() if tda else mf.TDHF()
    td.set(nstates=3, conv_tol=1.e-9, max_cycle=160, lindep=1.e-14)
    td.kernel()
    assert np.all(td.converged)
    return td


def _density(td):
    mf = td._scf
    x, y = td.xy[0]
    if td.mol.spin:
        return sum(c[:, n:] @ (a-b).T @ c[:, :n].T for c, n, a, b in
                   zip(mf.mo_coeff, td.mol.nelec, x, y))
    c = mf.mo_coeff
    n = td.mol.nelec[0]
    return 2*c[:, n:] @ (x-y).T @ c[:, :n].T


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('tda', [True, False])
def test_real_space(spin, tda):
    td = _root(spin, tda)
    opts = dict(semiclassical=True, multipoles=False, angular_points=50)
    lines = ops.analyze(td, **opts)
    method = 'cis' if tda else 'quadratic'
    pairs = ops.transient(td, method=method, return_density=True, **opts)
    for s, dm in [(lines, _density(td)), (pairs, pairs['transition_density'][0])]:
        direct = real_space(td.mol, s['energy'][0], dm, s['origin'])
        for key in ('R_semiclassical', 'df_semiclassical', 'f_semiclassical', 'f_velocity'):
            assert_allclose(s[key][0], direct[key], atol=1.e-7, rtol=0.)
        assert 'R_velocity' not in s
        assert np.all(abs(s['df_semiclassical']) <= s['f_semiclassical'])
        assert_allclose(s['R_semiclassical_cgs'], s['R_semiclassical']*ecd.AU2CGS_R)
    assert 'R_semiclassical' not in ops.analyze(td, semiclassical=False)


@pytest.mark.parametrize('spin', [0, 1])
def test_mirror_and_translation(spin):
    def sticks(**options):
        td = _root(spin, True, **options)
        args = dict(semiclassical=True, angular_points=26)
        return ops.analyze(td, **args), ops.transient(td, **args)

    a = sticks()
    b = sticks(rotation=np.diag([-1., 1., 1.]))
    c = sticks(shift=np.array([1.3, -1., .4]))
    for original, mirror, shifted in zip(a, b, c):
        assert np.max(abs(original['R_semiclassical'])) > 1.e-5
        for key in ('R_semiclassical', 'df_semiclassical', 'f_semiclassical'):
            sign = 1. if key == 'f_semiclassical' else -1.
            assert_allclose(original[key], sign*mirror[key], rtol=0., atol=2.e-8)
            assert_allclose(original[key], shifted[key], rtol=0., atol=2.e-8)
        energy = original['energy_ev']
        grid = np.linspace(energy.min()-.5, energy.max()+.5, 100)
        y = ecd.spectrum(original, grid, gauge='semiclassical')
        assert_allclose(y, -ecd.spectrum(mirror, grid, gauge='semiclassical'), atol=5.e-7)
        legacy = dict(e_ev=energy, R_semiclassical_cgs=original['R_semiclassical_cgs'])
        assert_allclose(y, ecd.spectrum(legacy, grid, gauge='semiclassical'))


@pytest.mark.parametrize('spin', [0, 1])
def test_gpu_core_pairs(spin):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    mf = bench.stable(reference(spin))
    window = (0, 1, -1, -1)
    if spin:
        window = window, window
    for tda in (True, False):
        spec = []
        for m in (mf, mf.to_gpu()):
            td = m.TDA() if tda else m.TDHF()
            td.nstates = 3
            a = xas.analyze(td, window, semiclassical=True, transient='all' if tda else None)
            spec.append([a, a['transient']] if tda else [a])
        for left, right in zip(*spec):
            assert right['backend'] == 'gpu'
            for key in ('f_semiclassical', 'R_semiclassical', 'df_semiclassical'):
                assert_allclose(left[key], right[key], atol=2.e-8, rtol=0.)


@pytest.mark.parametrize('key', dict(bench.inputs()))
def test_orca_full_and_tda(key):
    data = json.loads(bench.DATA.read_text())
    assert {name: row['input'] for name, row in data.items()} == dict(bench.inputs())
    delta = bench.deviations(bench.calculate(key), data[key])
    assert delta['scf'] < 2.e-9
    for mode in ['ground', 'transient'] if key.endswith('_tda') else ['ground']:
        core = '_core_' in key and mode == 'ground'
        assert delta[mode]['energy_ev'] < (6.e-5 if core else 2.e-6)
        assert delta[mode]['f_semiclassical'] < 1.e-6
        for field in ['R_velocity_cgs', 'R_semiclassical_cgs']:
            assert delta[mode][field] < (3.e-5 if core else .003)
    if key == 'rhf_core_td':
        assert .0040 < delta['ground']['change'] < .0041
