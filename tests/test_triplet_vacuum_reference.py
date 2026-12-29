"""An RHF integral reconstruction separate from the archived ORCA gradients."""
from dataclasses import replace
import json

import numpy as np
import pytest

from benchmarks import triplet_vacuum_reference as vac


def test_vacuum_reference():
    data = json.loads(vac.ARCHIVE.read_text())
    rows = {r['case']: r for r in vac.replay(data)}
    assert rows.keys() == vac.CASES.keys()
    for row in rows.values():
        assert row['overlap'] > .9998
        assert row['max_energy_error'] < 1.e-8
        assert abs(row['recomputed'] - row['stationary']) < 5.e-9
        assert abs(row['recomputed'] - row['archived']) < 8.e-8
        assert abs(row['analytic'] - row['recomputed'] - row['predicted']) < 8.e-7

    def difference(name):
        r = rows[name]
        return r['analytic'] - r['recomputed']

    # These are observations about this specific archived ORCA 7.0.0 run.
    assert abs(difference('hf-t1-vac')) < 5.e-8
    assert abs(difference('hf-t2-vactda')) < 1.e-6
    assert abs(difference('hf-t2-vac') - .01437599) < 1.e-7
    assert abs(difference('hf-t3-vac') + .00247310) < 1.e-7
    assert abs(difference('h2s-t4-vactda')) < 1.e-6
    # Only at root four do the repeated-record and previous-root
    # hypotheses first disagree. Changing NRoots must not remove the effect.
    for system in ('hf', 'h2s'):
        name = system + '-t4-vac'
        assert abs(difference(name)) > .01
        assert abs(difference(name) - rows[name]['previous']) > .003
        assert abs(difference(name) - difference(name + 'roots6')) < 1.e-7


def test_occupied_and_virtual_basis_changes():
    ref = vac.reference(1, 0.)
    rng = np.random.default_rng(21)
    u, v = (np.linalg.qr(rng.normal(size=(n, n)))[0]
            for n in (ref.occ.shape[1], ref.vir.shape[1]))
    rotation = np.kron(u, v)
    rotated = replace(ref, occ=ref.occ @ u, vir=ref.vir @ v,
                      a=rotation.T @ ref.a @ rotation, b=rotation.T @ ref.b @ rotation)
    o, virt = vac.overlaps(ref, rotated)
    np.testing.assert_allclose(np.kron(o, virt), rotation, atol=1.e-12, rtol=0.)
    moved = vac.reference(2, .002)
    for tda in (False, True):
        e, x, y = vac.solve(ref, tda)
        target = vac.stationary(rotated, x[:, 1], y[:, 1], rotation.T, tda)
        assert abs(target - ref.energy - e[1]) < 1.e-11
        assert abs(vac.metric_norm(ref, ref, x[:, 1], y[:, 1]) - 1.) < 1.e-11
        a = vac.metric_norm(ref, moved, x[:, 1], y[:, 1])
        b = vac.metric_norm(rotated, moved, rotation.T @ x[:, 1], rotation.T @ y[:, 1])
        assert abs(a - b) < 1.e-12


def test_wrong_probe_order_is_rejected():
    data = json.loads(vac.ARCHIVE.read_text())
    data['steps'][1:3] = reversed(data['steps'][1:3])
    with pytest.raises(ValueError, match='step sizes'):
        list(vac.replay(data))
