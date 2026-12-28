"""Regression tests for the matched, energy-only directional diagnostic."""
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'benchmarks'))
    import dlpno_selection_curvature
    return dlpno_selection_curvature


def test_curvature_units_sign_additivity_and_mass(probe):
    v = np.array([[1., 1., 0.], [0., -1., 1.]])
    u, m = probe.direction(v * 7., [2., 6.])
    np.testing.assert_allclose(u, v / 2.)
    assert m == pytest.approx(4.)

    def values(t):
        return dict(hf=t + .5*t**2, mp2=-2.*t**2, ccsd=-t**2, triples=-.5*t**2)

    z = probe.curvature(values(-.125), values(0.), values(.125), .125, m)
    assert z['terms_cm2'] == pytest.approx(dict(hf=probe.CM2/4, mp2=-probe.CM2,
                                               post_mp2=probe.CM2/2, triples=-probe.CM2/4))
    assert z['slope_hartree_per_bohr'] == pytest.approx(1.)
    assert z['total_cm2'] == pytest.approx(-probe.CM2 / 2)
    assert z['projected_cm'] == pytest.approx(-np.sqrt(probe.CM2 / 2))
    for bad in [np.zeros_like(v), v[:1], np.full_like(v, np.nan)]:
        with pytest.raises(ValueError):
            probe.direction(bad, [1., 1.])
    with pytest.raises(ValueError, match='positive mass'):
        probe.direction(v, [1., -1.])
    with pytest.raises(ValueError, match='positive finite'):
        probe.curvature({}, {}, {}, 0., m)


def test_fixed_center_energy_and_transported_frame(probe):
    from electrolites.dlpno.selection import evaluate
    mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', basis='sto-3g', verbose=0)
    mf = probe.reference(mol)
    center, result = probe.local(mf, 'normal')
    assert center['hf'] + center['ccsd'] + center['triples'] == pytest.approx(
        result.energy, abs=2.e-12)
    ref = result.selection
    np.testing.assert_allclose(probe.transport(mf, ref), ref._decode()['lmo'], atol=1.e-10)

    y = mol.atom_coords()
    y[1, 0] += .001
    moved = probe.reference(mol.set_geom_(y, unit='Bohr', inplace=False))
    c = probe.transport(moved, ref)
    np.testing.assert_allclose(c.T @ moved.get_ovlp() @ c, np.eye(c.shape[1]), atol=1.e-12)
    _, z = probe.local(moved, 'normal', ref, projected=True)
    np.testing.assert_allclose(z.selection._decode()['lmo'], c, atol=1.e-12)
    assert z.selection._decode()['choices'] == ref._decode()['choices']
    _, relaxed = probe.local(moved, 'normal', ref)
    standard = probe.LocalDLPNO(moved, triples='t1', lmo_cut=1.e-6, pao_cut=1.e-6,
                                E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10, MAXITER=150)
    assert relaxed.energy == pytest.approx(evaluate(standard, ref).energy, abs=2.e-12)

    case, = probe.study(mol, [[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]],
                        [16., 1., 1.], [.001], ['normal', 'tight'], anchor=ref, isolate=True)
    assert sum(case['boys']['orbital_shares']) == pytest.approx(1.)
    assert 0 <= case['boys']['squared_projection'] <= 1. + 1.e-12
    cases = case['cases']
    assert set(cases) == {'canonical'} | {p + suffix for p in ('normal', 'tight')
                                         for suffix in ('', '_transport', '_soft', '_rest')}
    for data in cases.values():
        assert data['error_cm2']['hf'] == 0.
        assert sum(data['error_cm2'].values()) == pytest.approx(
            data['total_cm2'] - cases['canonical']['total_cm2'], abs=1.e-7)


def test_rotation_split_uses_the_tangent_and_is_sign_invariant(probe):
    from scipy.linalg import expm
    low = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 0.]])
    high = np.roll(np.roll(low, 1, axis=0), 1, axis=1)
    a = expm(.02 * low - .05 * high)
    for d in (low, -low):
        u, v = probe.split_rotation(a, d)
        np.testing.assert_allclose(u, expm(.02 * low), atol=1.e-12)
        np.testing.assert_allclose(v, expm(-.05 * high), atol=1.e-12)
    with pytest.raises(ValueError, match='real occupied rotation'):
        probe.rotation_log(np.diag([-1., 1.]))


def test_adaptive_inactive_aliases_first_level(probe):
    import json

    mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', basis='sto-3g', verbose=0)
    case, = probe.study(mol, [[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]],
                        [16., 1., 1.], [.001], ['normal'], adaptive=True, response_step=.001)
    json.dumps(case, allow_nan=False)
    for name in ['adaptive', 'all_pairs', 'response', 'joint']:
        assert case['plans'][name]['extra_rank'] == 0
        assert case['cases'][name] == case['cases']['normal']
