"""Reproduce the independent UHF exchange diagnostic from archived energies."""
import json

import numpy as np
import pytest

from benchmarks.regmp2_kappa import (HOLDOUT, PATH, cases, reference, replay, same_spin,
                                     stored_frames)
from electrolites.oomp2 import MP2


def test_external_components_and_limits():
    data = json.loads(PATH.read_text())
    for name, p, kappa in cases():
        obs = data[name]
        theory = replay(p, kappa, stored_frames(data, name))
        for key in ('ref', 'total', 'aa', 'bb', 'ab'):
            if key not in obs:
                assert p.restricted and key in ('aa', 'bb', 'ab')
                continue
            change = 'change' if key == 'total' else key+'_change'
            error = obs[key]-theory[key]-theory.get(change, 0.)
            assert abs(error) < 3.e-9, (name, key, error)
        if kappa in (1.1, 1.45):
            mp = reference(p)
            physical = MP2(mp._scf, mp.auxbasis, frozen=p.frozen, kappa=kappa).run()
            assert abs(physical.e_tot-theory['total']) < 1.e-10
    assert abs(data['h2o-1.1']['total']-data['h2o_r-1.1']['total']) > 2.e-4
    assert data['h2-1.1']['total'] < data['h2-100.0']['total']-1.e-4
    assert data['o2-1.45']['total']-replay(HOLDOUT['o2'], 1.45)['total'] > 3.e-5


@pytest.mark.parametrize('tag,spread', [('hf', 129.332546), ('o2', 681.604319)])
def test_rotated_diatomics(tag, spread):
    data = json.loads(PATH.read_text())
    for kappa in (.81, 100.):
        group = [(n, p) for n, p, k in cases() if n.startswith(tag+'_') and k == kappa]
        energies = [data[n]['total'] for n, p in group]
        physical = [replay(p, kappa)['total'] for n, p in group]
        assert len(group) == 4
        assert np.ptp(physical) < 2.e-10
        assert np.ptp([data[n]['ref'] for n, p in group]) < 1.e-10
        assert np.ptp([data[n]['ab'] for n, p in group]) < 1.e-9
        if kappa == .81:
            assert abs(np.ptp(energies)*1.e6-spread) < 1.e-5
        else:
            assert np.ptp(energies) < 3.e-10


def test_nuclear_and_field_derivatives():
    from benchmarks import regmp2_response as check

    data = json.loads(check.PATH.read_text())
    for name, mol, frozen, kind in check.cases():
        _, err, shift = check.comparison(mol, frozen, kind, data[name])
        if kind == 'kappa' and mol.spin:
            assert np.min(abs(err)) > 2.e-4
        else:
            assert not np.any(shift)
        np.testing.assert_allclose(err, shift, rtol=0, atol=2.e-8, err_msg=name)


@pytest.mark.parametrize('a', [.19, .66, 1.37])
def test_degenerate_rotation(a):
    # A common occupied and virtual energy. A legal change of virtual basis
    # preserves the energy, but changes the diagnostic exchange term.
    b = np.random.default_rng(57).normal(size=(3, 2, 7))
    u = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    d = np.ones((3, 2))
    e, delta = same_spin(b, d, .9)
    ex, dx = same_spin(np.einsum('iaQ,ab->ibQ', b, u), d, .9)
    assert abs(ex-e) < 1.e-12
    assert abs(dx-delta) > 1.e-4
