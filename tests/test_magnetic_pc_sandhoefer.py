"""Cross-check the Pauli products, the B11 reading and the ORCA rotation controls."""
import json

import numpy as np
import pytest

from benchmarks import magnetic_pc_sandhoefer as audit
from electrolites import magnetic_pc

FRAMES = json.loads(audit.ARCHIVE.read_text())['frames']


@pytest.mark.parametrize('case', audit.CASES)
def test_independent_pauli_projection_and_component_order(case):
    helper, order, dm, energy = audit.one_electron(case)
    direct, alt, literal = audit.operators(helper, order)
    spin, _ = magnetic_pc.magnetic_operators(helper, 0, picture_change=order)
    # All nine operators, even where an expectation would vanish by symmetry.
    np.testing.assert_allclose(direct, spin, atol=3.e-10, rtol=1.e-12)
    np.testing.assert_allclose(alt, alt.swapaxes(-1, -2), atol=3.e-10, rtol=1.e-12)
    if literal is not None:
        assert np.max(abs(literal - literal.swapaxes(-1, -2))) > .01
        if order == 1:
            np.testing.assert_allclose(audit._sym(literal), 1.5 * direct - .5 * alt,
                                       atol=1.e-11, rtol=1.e-12)
    else:
        assert not case.startswith('dkh') or case.endswith('_gauss')
    row = FRAMES['heh3'][case]
    assert abs(energy - row[0]) < 1.e-10
    target = audit.unpack(row)
    a, b = np.einsum('kabij,ji->kab', np.stack([direct, alt]), dm)
    predicted = audit.mirrored(a, b, helper.method)
    np.testing.assert_allclose(predicted, target, atol=2.e-10, rtol=0)
    assert abs(np.trace(a - target)) < 4.e-10
    if order:
        assert abs(np.trace(b - target)) > 1.e-3
        sd = np.max(abs(audit.components(a - target)[1]))
        sd_alt = np.max(abs(audit.components(b - target)[1]))
        if case.startswith('dkh'):
            assert sd > 1.e-6 and sd_alt < 3.e-8
        else:
            assert sd < 3.e-8 and sd_alt > 1.e-6


@pytest.mark.parametrize('case', audit.ROTATED_CASES)
def test_rigid_rotations_on_a_second_one_electron_system(case):
    for rotation in audit.ROTATIONS.values():
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2.e-15)
        assert np.linalg.det(rotation) == pytest.approx(1.)
    errors = audit.rotation_errors(FRAMES, case)
    # The first column compares ORCA against itself. The component choice
    # was fixed on HeH3 before evaluating any of these CLi3 inputs.
    if case == 'nr0':
        assert max(errors[:, 0]) < 2.e-10
    else:
        assert min(errors[1:, 0]) > 4.e-6
    assert max(errors[:, 1]) < 1.e-9
    assert max(errors[:, 2]) < 2.e-9


@pytest.mark.parametrize('label,case', [('nh2', 'dkh21'), ('ph2', 'dkh11'),
                                        ('ph2', 'dkh22'), ('ph2', 'dkh22_gauss'),
                                        ('ph2', 'x2c2')])
def test_full_molecular_tensor(label, case):
    row = json.loads(audit.ref.DATA.read_text())['examples'][label + '_' + case]
    helper, order, dm, energy = audit.molecular(label, case)
    assert abs(energy - row[0]) < 1.e-8
    direct, alt, literal = audit.tensors(helper, order, dm)
    target = audit.unpack(row)
    iso, sd = audit.components(direct - target)
    iso_alt, sd_alt = audit.components(alt - target)
    assert abs(iso) < 3.e-6 and abs(iso_alt) > .01
    if case.startswith('dkh'):
        assert np.max(abs(sd)) > 3.e-4
        assert np.max(abs(sd_alt)) < 1.e-6
        if literal is not None:
            assert np.max(abs(audit.components(literal - target)[1])) > 3.e-4
    else:
        assert np.max(abs(sd)) < 1.e-6
        assert np.max(abs(sd_alt)) > .003


def test_input_identity_and_incomplete_output(tmp_path):
    audit.reference(tmp_path, collect=False)
    inputs = list(tmp_path.glob('*/calc.inp'))
    assert len(inputs) == len(audit.CASES) + len(audit.ROTATIONS) * len(audit.ROTATED_CASES)
    assert len(set(path.read_text() for path in inputs)) == len(inputs)
    with pytest.raises(ValueError, match='incomplete'):
        audit.parse(inputs[0], 'dkh11', 'heh3')
    for path in inputs:
        path.write_text('different input')
    with pytest.raises(ValueError, match='input mismatch'):
        audit.reference(tmp_path, collect=True)
