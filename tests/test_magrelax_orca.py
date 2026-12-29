"""Replay ORCA 7.0.0 output on independently specified spin-phonon models."""

import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data import nist

from benchmarks.magrelax_orca import ARCHIVE, SPIN, system
from electrolites import aniso, magrelax as mr

DATA = json.loads(ARCHIVE.read_text())


def test_one_and_two_phonon_networks():
    for n, rows in DATA["networks"].items():
        t, single, double, combined = np.array(rows).T
        model = mr.SpinPhononModel(*system(int(n)))
        out = model.sweep(t, min_gap=.001, raman=mr.RamanGrid(1, 300, 400, scheme="orca"))
        assert_allclose([r.one_phonon.gap_rate for r in out], single, rtol=5e-6)
        assert_allclose([r.two_phonon.gap_rate for r in out], double, rtol=9e-6)
        assert_allclose([r.gap_rate for r in out], combined, rtol=6e-6)


def test_activated_rates():
    t, rates, times = np.array(DATA["activated"]).T
    v = np.zeros((3, 3, 3))
    v[0, 0, 2] = v[0, 2, 0] = v[1, 1, 2] = v[1, 2, 1] = .01
    m = mr.SpinPhononModel([0., 0., 100.], [100., 100., 120.], v)
    # At 1 K the difference in k_B accumulates over 144 thermal units.
    actual = m.sweep(t)
    assert_allclose([r.gap_rate for r in actual], rates, rtol=2.2e-4)
    assert_allclose([r.gap_time for r in actual], times, rtol=2.2e-4)


def test_mode_order_grid():
    v = np.zeros((3, 2, 2))
    v[0, 0, 1] = v[0, 1, 0] = .01
    v[1, 1, 1] = .2
    nu = np.array([10, 25, 40])
    for n, both in DATA["raman_61K"].items():
        grid = mr.RamanGrid(1, 300, int(n), scheme="orca")
        for order, ref in zip(([0, 1, 2], [1, 0, 2]), both):
            r = mr.rates([0, 15], nu[order], v[order], 61, raman=grid)
            assert_allclose(r.two_phonon.gap_rate, ref, rtol=3.5e-6)


def test_field_factor_control():
    # CODATA 2022, independent of the PySCF constants used in the library.
    electron_g = 2.00231930436092
    mu_b_cm = .46686447719
    for spin, orbital, x, y, z, observed in DATA["fields"]:
        field = np.array([x, y, z])
        so = aniso.SpinOrbitModel(np.zeros(2), spin*SPIN, orbital*SPIN)
        physical = (electron_g*spin + orbital) * mu_b_cm * np.linalg.norm(field)
        r = mr.SpinPhononModel.from_spin_orbit(so, [10], SPIN[:1]).rates(5, field=field)
        assert_allclose(r.total.energies_cm[1], physical, rtol=2e-8)
        half_spin = (electron_g*spin/2 + orbital) * mu_b_cm * np.linalg.norm(field)
        assert_allclose(observed, half_spin, rtol=1.5e-6)
    assert_allclose(DATA["native"]["nh2"]["fields"],
                    [[0, 0, 1, .467406], [0, 0, -1, .467406], [0, 0, 0, 0.],
                     [1, 0, 0, .467406], [0, 1, 0, .467406]], atol=1e-10)


def test_serialized_operators_and_molecular_rates():
    cm = nist.HARTREE2WAVENUMBER
    for name, data in DATA["native"].items():
        nu = np.array(data["nu"])
        raw = [np.array(re) + 1j*np.array(im) for re, im in data["matrices"]]
        herm = [(x + x.conj().swapaxes(-1,-2))/2 for x in raw]
        changes = [np.max(abs(a-b)) for a, b in zip(raw, herm)]
        assert_allclose(changes, data["max_correction_h_v_ops"], atol=1e-30)
        assert max(changes) < 7e-17
        assert data["defect_lx"] > 100 * data["tolerance"]
        h, deriv, op = herm
        # These are file replay controls. The standard field and true
        # laboratory moments are independently checked above.
        model = mr.SpinPhononModel.from_hamiltonian(
            h*cm, nu, deriv * cm * np.sqrt(cm/(2*nu))[:, None, None],
            moment=aniso.GE*.5*op[:3] + op[3:])
        t, refs = np.array(data["rates"]).T
        actual = model.sweep(t, field=(.123, .056, .31), min_gap=.001)
        assert_allclose([r.gap_rate for r in actual], refs, atol=0., rtol=4e-6)
        if name == "ch2":
            assert data["commutator_error"] > .99
            assert data["printed_h_real"][0][2] != 0
            assert data["h_row_norm_cm"][2] == data["v_max_by_column"][2] == 0
            assert actual[0].total.stationary_count > 1
        else:
            assert data["commutator_error"] < 1e-6
