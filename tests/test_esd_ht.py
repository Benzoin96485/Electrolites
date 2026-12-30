"""Gaussian transition sums and the two distinct ORCA 7.0.0 HT anomalies."""
import json

import numpy as np
import pytest
from pyscf.data import nist

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks import esd_ht
from electrolites import chiroptical, vibronic

FIXTURE = json.loads(esd_ht.DATA.read_text())
CASES = FIXTURE['cases']
FREQ = FIXTURE['frequency']


@pytest.mark.parametrize('key', CASES)
def test_one_mode_sum(key, spectral_backend):
    row = CASES[key]
    grid = np.linspace(19000., 61000., 2101)
    fc, ht, _, rate = esd_ht.profiles(FREQ, dict(row, grid=grid))
    k = np.zeros(6)
    k[esd_ht.MODE] = row['shift']
    absorption = row['key'] in ('ABS', 'ECD')
    mu, d = esd_ht.moments(row)
    args = (FREQ, k, 40000.)
    opts = dict(grid=grid, sigma=40., gamma=0., temperature=0., backend=spectral_backend,
                dipole_origin='excited' if absorption else 'ground')
    if len(mu) == 3:
        r = vibronic.spectrum(*args, mu, dipole_derivative=d, **opts)
        channel = 'absorption' if absorption else 'fluorescence'
        value = r['radiative_rate']
    else:
        r = chiroptical.spectrum(*args, mu[:3], mu[3:], dipole_derivative=d[:, :3],
                                 magnetic_derivative=d[:, 3:], **opts)
        channel = 'cd' if absorption else 'cpl'
        value = r['differential_rate']
    scale = (nist.ALPHA if len(mu) == 6 else 1.) if absorption else nist.HARTREE2J/nist.HARTREE2WAVENUMBER
    for suffix, expected in (('_fc', fc), ('_ht', ht), ('', fc+ht)):
        np.testing.assert_allclose(r[channel+suffix]/scale, expected,
                                   atol=2e-10*max(abs(expected)), rtol=0.)
    if rate is not None:
        # Both endpoints lie more than 8 sigma beyond every enumerated line.
        assert value == pytest.approx(rate, rel=1e-10)


def test_observed_line_shapes_and_rate_sign():
    for key, row in CASES.items():
        errors = esd_ht.compare(FREQ, row)
        assert errors['fc'] < 7.e-6
        if row['key'] in ('ABS', 'FLUOR'):
            assert errors['gaussian'] < 1.e-4
        else:
            assert errors['gaussian'] > 1.5
            reverse = row['key'] == 'CPF' and row['shift'] != 0.
            assert errors['dispersion_reverse' if reverse else 'dispersion'] < 7.e-4
            if reverse:
                assert errors['dispersion'] > 1.5
                assert errors['reversed_rate'] == pytest.approx(errors['printed'], rel=3.e-5)
                assert abs(errors['printed']-errors['gaussian_rate']) > 16000
        if key == 'CPP1/0.0':
            assert errors['integrated'] < 0. < errors['printed']
            assert errors['gaussian_rate'] == pytest.approx(errors['printed'], rel=3.e-5)


def test_regenerate_inputs(tmp_path):
    esd_ht.inputs(FIXTURE, tmp_path)
    assert len(list(tmp_path.glob('*/*/calc.inp'))) == 30
    for folder in tmp_path.glob('*/*'):
        assert (folder/'gs.hess').read_text() == FIXTURE['surfaces']['0.0']
        shift = folder.name.rsplit('-', 2)[0] if folder.parent.name == 'shift' else '0.0'
        assert (folder/'es.hess').read_text() == FIXTURE['surfaces'][shift]
        assert 'npoints '+folder.name.split('-')[-1] in (folder/'calc.inp').read_text()
