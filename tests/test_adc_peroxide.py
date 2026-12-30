"""Rounded H2O2 geometry, state following, reference integrals and the ECD controls."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_peroxide as p
from benchmarks.adc_ops import peroxide, solver
from electrolites import adc_ops


def test_reference(tmp_path):
    path = tmp_path/'orbitals.npz'
    mol = p.molecule(p.CENTER, 'sto-3g')
    assert_allclose(mol.atom_coords(), peroxide().atom_coords(), atol=1.e-13)
    mf = p.reference(mol, path)
    cached = p.reference(mol, path)
    assert cached.converged and cached.e_tot == mf.e_tot
    np.testing.assert_array_equal(cached.mo_coeff, mf.mo_coeff)
    with pytest.raises(ValueError, match='mismatch'):
        p.reference(p.molecule(p.CENTER-p.HALF, 'sto-3g'), path)
    with np.load(path) as data:
        bad = dict(data)
    bad['occ'][:] = 0.
    np.savez(path, **bad)
    with pytest.raises(ValueError, match='invalid'):
        p.reference(mol, path)


def test_transition_density_overlap():
    a = solver(p.reference(p.molecule(p.CENTER, 'sto-3g')), nroots=4)
    b = solver(p.reference(p.molecule(p.CENTER+p.HALF, 'sto-3g')), nroots=4)
    x = p.States.from_solver(a._adc_es)
    y = p.States.from_solver(b._adc_es)
    assert x.parity() == y.parity()
    assert min(x.match(y)) > .99
    assert_allclose(x.match(p.States(x.mol, -x.dm)), 1., atol=1.e-12)
    with pytest.raises(RuntimeError, match='unresolved'):
        x.match(p.States(y.mol, y.dm[::-1]))
    with pytest.raises(ValueError, match='same number'):
        x.match(p.States(y.mol, y.dm[:1]))
    with pytest.raises(ValueError, match='dark'):
        p.States(x.mol, x.dm*0.).parity()
    result = adc_ops.analyze(a, origin=(0., 0., 0.))
    keys = ('energy_ev', 'R_length_cgs', 'R_velocity_cgs', 'f_length', 'f_velocity')
    spectrum = np.column_stack([result[k] for k in keys])
    spectrum[:, 3:] *= 1000.
    assert_allclose(spectrum, p.properties(a._adc_es, a._adc_es.X), atol=2.e-10, rtol=0.)


def test_archive():
    data = json.loads(p.DATA.read_text())
    r = p.summarize(data)
    assert r['overlap'] > .99990 and r['cart_overlap'] > .99995
    assert data['ri']['parity'] == 'ABBAABABB'
    assert data['cartesian'][1]['nao'] == 220 and data['frozen']['frozen'] == 2
    assert np.all(np.array(r['geometry'][:3]) < [.0075, .127, .132])
    assert r['minimum'][0] > 6.095 and r['maximum'][2] < -13.4
    assert np.all(np.asarray(r['adcc']) < [2.e-10, 8.e-6, 1.3e-5, 5.e-6, 4.e-6])
    assert max(r['conventional_velocity'].values()) < -12.8
    data['spherical'].pop()
    with pytest.raises(ValueError, match='incomplete'):
        p.summarize(data)
