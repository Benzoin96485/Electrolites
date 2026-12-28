"""Check internal differences against independent Cartesian harmonic analysis."""
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto
from pyscf.hessian import thermo


@pytest.fixture
def spectra(monkeypatch):
    # Some environments install another package named 'benchmarks'.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'benchmarks'))
    import dlpno_selection_spectrum
    return dlpno_selection_spectrum


@pytest.mark.parametrize('unstable', [False, True])
def test_signed_modes_and_cartesian_steps(spectra, unstable):
    mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', verbose=0)
    x = mol.atom_coords()
    mass = np.array([15.994915, 1.007825, 2.014102])
    rng = np.random.default_rng(37)
    h = rng.normal(size=(x.size, x.size))
    h = h.T @ h / x.size
    if unstable:
        v = x.copy()
        v[0] = -v[1] - v[2]
        h -= 2 * np.outer(v.ravel(), v.ravel())
    expected = thermo.harmonic_analysis(
        mol, h.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3), mass=mass,
        imaginary_freq=False)['freq_wavenumber']
    calls = []

    def gradient(y):
        calls.append(y.copy())
        return (h @ (y - x).ravel()).reshape(x.shape)

    result = spectra.spectrum(x, mass, gradient, .001)
    assert len(calls) == result['gradient_calls'] == 6
    np.testing.assert_allclose(np.linalg.norm(calls - x, axis=(1, 2)), .001)
    np.testing.assert_allclose(result['frequencies_cm'], expected, atol=1.e-7, rtol=1.e-10)
    assert result['imaginary'] == int(unstable)
    assert result['relative_asymmetry'] < 1.e-11


def test_asymmetric_response_and_invalid_frame(spectra):
    x = np.eye(3)
    mass = np.array([16., 1., 1.])
    b = spectra.internal_frame(x, mass)
    m = np.repeat(mass, 3)
    np.testing.assert_allclose(b.T @ (m[:, None] * b), np.eye(3), atol=1.e-14)
    h = np.eye(3)
    h[1, 0] = .25
    jac = (m[:, None] * b) @ h @ (b.T * m)
    result = spectra.spectrum(x, mass, lambda y: (jac @ (y-x).ravel()).reshape(3, 3), .0001)
    assert result['max_asymmetry'] == pytest.approx(.25)
    with pytest.raises(ValueError, match='nonlinear'):
        spectra.internal_frame(np.arange(9).reshape(3, 3), mass)
    with pytest.raises(ValueError, match='positive masses'):
        spectra.internal_frame(x, [1., 0., 1.])
    with pytest.raises(ValueError, match='positive displacement'):
        spectra.spectrum(x, mass, lambda y: y, 0.)


def test_freeze_checks_the_same_coordinates_before_acceptance(spectra, monkeypatch):
    from types import SimpleNamespace

    # Move the minimum on the first verification. The second proposal
    # must be checked again before any Hessian displacements are taken.
    records = []
    monkeypatch.setattr(spectra, 'emit', lambda **record: records.append(record))
    monkeypatch.setattr(spectra, 'initial_frame', lambda mol: (np.eye(9), np.eye(9)))
    monkeypatch.setattr(spectra, 'reference', lambda mol: mol)
    monkeypatch.setattr(spectra, 'driver', lambda mol: mol)
    origin = []

    def sample(mol, ref, *, gradient, refresh):
        x = mol.atom_coords()
        if not origin:
            origin.append(x.copy())
        center = origin[0].copy()
        center[0, 0] += .0002 if refresh or ref == 2 else .0001
        g = x - center
        return SimpleNamespace(energy=float(np.sum(g*g)/2), gradient=g,
                               selection=2 if refresh or ref == 2 else 1, changes=())

    monkeypatch.setattr(spectra, 'evaluate', sample)
    spectra.run(SimpleNamespace(xyz=None, basis='sto-3g', mode='dynamic', masses=None,
                                max_steps=6, tolerance=5.e-7, freeze_below=.001, steps=[.001]))
    points = [p for p in records if 'iteration' in p]
    assert [p['verification'] for p in points] == [False, False, True, False, True]
    for j in (2, 4):
        np.testing.assert_array_equal(points[j-1]['xyz_bohr'], points[j]['xyz_bohr'])
    assert points[2]['gmax'] > 5.e-7 > points[4]['gmax']
    assert [p['branch'] for p in records if 'branch' in p] == ['replay', 'rescreen']


def test_planar_labelled_branch_probe(spectra):
    mol = gto.M(atom='O .6 0 0; C -.6 0 0; H -1 .9 0; H -1 -.9 0', verbose=0)
    x = mol.atom_coords()
    _, dv = spectra._volume(x)
    target = 1.e-6 * dv
    model = spectra.LinearizedGap.fit(mol, -2.e-6, target)
    assert model.residual_rms > 1.e-6
    probe = spectra.VolumeProbe.from_gap(mol, model, target)
    assert probe.residual_rms < 1.e-15
    np.testing.assert_allclose(probe.at(mol)[1], target, atol=1.e-15)

    def at(y):
        return probe.at(mol.set_geom_(y, unit='Bohr', inplace=False))

    x[2, 2] += .002
    v, g = at(x)
    assert at(x * [1, 1, -1])[0] == pytest.approx(2 * model.value - v, abs=1.e-14)
    for j in range(x.size):
        dx = np.zeros_like(x)
        dx.flat[j] = 1.e-5
        fd = (at(x + dx)[0] - at(x - dx)[0]) / 2.e-5
        assert fd == pytest.approx(g.flat[j], abs=1.e-13)
