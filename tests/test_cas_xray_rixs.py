"""Two-leg phase checks, independent of an ORCA installation."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import cas_xray_rixs as audit
from benchmarks._orca_property import read_array


def test_transition_labels_and_complex_components():
    # Paired real/imaginary columns straddle an eight-column panel boundary.
    # Transition lines are in energy order, not in final state order.
    text = """$CASSCF_Absorption_Spectrum
 &RelCorrection [&Type "Integer"] 2 "SOC"
 &Representation [&Type "String"] "Length"
 &NTrans [&Type "Integer"] 2
 &ExcitationEnergies [&Type "ArrayOfDoubles", &Dim (2,11)]
 0 1 2 3 4 5 6 7

0 30. 0 0 0 91 1 2 3
1 31. 0 0 0 2 0 0 0
 8 9 10

0 4 5 6
1 -1 1 0
 &States [&Type "ArrayOfIntegers", &Dim (2,4)]
 0 1 2 3

0 1 -1 4 -1
1 0 -1 3 -1
$End
"""
    rows = audit.absorption(text.replace('"Length"', '"Velocity"')+text)
    assert set(rows) == {(1, 4), (0, 3)}
    assert rows[0, 3][0] == 31.
    assert_allclose(rows[0, 3][1], [0, -1j, 1])
    assert_allclose(rows[1, 4][1], [1+2j, 3+4j, 5+6j])
    for bad in (text+text, text.replace('91 ', '90 '), text.replace('8 9 10', '8 10 9'),
                text.replace('1 0 -1 3', '1 1 -1 4'), text.replace('2,4', '2,3'),
                text.replace('31.', 'nan'), text.split('1 0 -1')[0]+'$End'):
        with pytest.raises(ValueError):
            audit.absorption(bad)
    with pytest.raises(ValueError, match='one States'):
        read_array(text, 'States2', 2, 4)


def test_two_photon_product_is_invariant_to_intermediate_phases():
    rng = np.random.default_rng(9382)
    a, b = rng.standard_normal((2, 7, 3))
    phases = np.exp(1j*rng.uniform(-np.pi, np.pi, len(a)))
    # Same intermediate-state phase on both legs, as in the file hypothesis.
    incoming = a*phases[:, None]
    outgoing = b*phases[:, None]
    weights = np.linspace(.3, 1., len(a))
    target = weights[:, None, None]*a[:, :, None]*b[:, None, :]
    pairs = weights[:, None, None]*incoming[:, :, None]*outgoing[:, None, :]
    raw = pairs.copy()
    raw[:, 0, 0] = (1+1j)*raw[:, 0, 0].real
    e = np.arange(len(a)+2, dtype=float)
    v = np.arange(2, len(e))
    lines = {(0, j): (j*audit.HARTREE2EV, x) for j, x in zip(v, incoming)}
    checks, restored, corrected = audit.diagnose(e, [(0, 1, v, raw)], lines)
    assert checks['factor'] < 1e-14
    assert_allclose(restored[0][-1], pairs, atol=2e-14)
    assert_allclose(corrected[0][-1], target, atol=2e-14)
    assert abs(pairs.sum(axis=0)-target.sum(axis=0)).max() > .1
    with pytest.raises(ValueError, match='missing SOC'):
        audit.diagnose(e, [(0, 1, v, raw)], {})
    wrong = dict(lines)
    wrong[0, 2] = (2*audit.HARTREE2EV, incoming[1])
    with pytest.raises(ValueError, match='inconsistent'):
        audit.diagnose(e, [(0, 1, v, raw)], wrong)
    wrong[0, 2] = (3*audit.HARTREE2EV, incoming[0])
    with pytest.raises(ValueError, match='inconsistent'):
        audit.diagnose(e, [(0, 1, v, raw)], wrong)


def test_complex_factor_and_dark_component():
    rng = np.random.default_rng(24)
    z, y = rng.standard_normal((2, 4, 3))+1j*rng.standard_normal((2, 4, 3))
    z[-1] = 0
    a = z[:, :, None]*y[:, None, :]
    a[-1] = 1.e-12j
    result, fit, opposite, dark = audit.factors(a, z)
    assert fit == 1.e-12 and opposite > 1.
    np.testing.assert_array_equal(dark, [False, False, False, True])
    assert_allclose(result[:-1], z[:-1, :, None].conj()*y[:-1, None, :], atol=2e-14)
    np.testing.assert_array_equal(result[-1], a[-1])


def test_independent_singlet_reconstruction():
    rng = np.random.default_rng(819)
    # A real orthogonal change of coordinates and unknown sign per line
    # preserve the normalized unconjugated self-product of a vector.
    c = rng.normal(size=(9, 3))+1j*rng.normal(size=(9, 3))
    x = c @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    x[1::2] *= -1
    y = rng.normal(size=(9, 3))+1j*rng.normal(size=(9, 3))
    v = np.arange(61, 70)
    lines = ['Eigenvectors:']
    for j, row in zip(v, c):
        lines.append(f' STATE {j}: 1.')
        for root, z in enumerate(row, start=18):
            lines.append(f' 0. {z.real:.14f} {z.imag:.14f} : 1 {root} 0 0')
    raw = [(0, 1, v, x[:, :, None]*y[:, None, :])]
    info, fixed = audit.singlet_projection('\n'.join(lines), raw)
    assert info['rank'] < 1.e-14 and info['phase_modulus'] < 1.e-14
    assert_allclose(fixed[0][-1], x[:, :, None].conj()*y[:, None, :], atol=1.e-12)
    with pytest.raises(ValueError, match='missing bright'):
        audit.singlet_projection('Eigenvectors:', raw)


def test_reference_cases():
    data = json.loads(audit.DATA.read_text())
    assert set(data) == {name+'/'+step for name, row in audit.inputs().items()
                         for step in row['runs']}
    assert sum(row['products'] for row in data.values()) == 204480
    for key, row in data.items():
        assert row['factor'] < 1.e-8
        assert row['dark_max'] < 1.e-8
        assert row['real_xx'] < 1.e-10
        assert row['map']['direct_sum'] < 1.e-12
        assert row['map']['grouping'] < 1.e-9
        assert row['gram_error']['conjugated'] < 1.e-6
        assert row['map']['conjugated'] < 1.e-6
        assert row['common_poles'] < 1.e-6
        assert row['gpu']['relative_to_cpu'] < 1.e-8
        assert row['gpu']['conjugated'] < 1.e-6
        if key.startswith('mno4/'):
            assert row['rank'] < 1.e-10
            assert row['phase_modulus'] < 1.e-3
            assert row['map']['singlets'] < 1.e-6
            assert row['map']['restored'] > .01
        if key in ('ti/xas_l', 'nh2/xas'):
            assert row['opposite'] > 1.e-3
            assert row['levels']['restored'] > .005
            assert row['levels']['conjugated'] < 1.e-6
            assert row['gram_imag']['restored'] > .01
            assert row['gram_imag']['conjugated'] < 1.e-8
