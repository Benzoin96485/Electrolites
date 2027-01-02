"""Rebuild the two-electron virtual block at the density used for response."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import two_electron_tpss as bench
from electrolites import _vcd, vibrations as vib


@pytest.mark.parametrize('name', bench.CASES)
def test_reconverged_energy_and_dipole(name):
    row = bench.check(name)
    assert row['current']['max_apt'] < 1.e-7
    assert row['current']['max_curvature'] < 1.e-7
    if name in ('pbe', 'four'):
        assert row['delta'] is None
    if name in ('exchange', 'scan', 'pbe', 'four'):
        assert row['original']['max_apt'] < 1.e-7


@pytest.mark.parametrize('name', ['na', 'h3', 'j', 'jk'])
def test_reuse_and_immutability(name):
    mf = bench.solve(name)
    before = [x.copy() for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.make_rdm1())]
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        q = solvent._intermediates['q_sym'].copy()
    native = vib.ir(mf)
    adjoint = vib.ir_tensors(mf)
    options = dict(ecp_path='center') if name == 'na' else {}
    vcd = vib.vcd_tensors(mf, grid_response=True, **options)
    for r in (adjoint, vcd):
        assert_allclose(r['apt'], native['apt'], atol=1.e-8, rtol=0.)
    if options:
        _, h = _vcd.response(mf, True, 1.e-10, 80, grid_response=True, **options)
    else:
        h = _vcd.nuclear_hessian(mf)
    assert_allclose(h, native['hessian'], atol=1.e-9, rtol=0.)
    for got, prev in zip((mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.make_rdm1()), before):
        np.testing.assert_array_equal(got, prev)
    if solvent is not None:
        np.testing.assert_array_equal(solvent._intermediates['q_sym'], q)


def test_axis_resolved():
    values = bench.check('na', axes=True)['current']
    assert np.shape(values['apt']) == (9, 3)
    assert values['max_apt'] < 1.e-7
    assert values['max_curvature'] < 1.e-7


def reference(fock, energy):
    return SimpleNamespace(mo_coeff=np.eye(4), mo_occ=np.array([0., 2., 0., 0.]),
                           mo_energy=np.array(energy), mol=SimpleNamespace(nelectron=2),
                           get_fock=lambda dm: fock, make_rdm1=lambda: np.diag([0., 2., 0., 0.]))


@pytest.mark.parametrize('gap', [0., 1.e-13])
def test_degenerate_virtuals(gap):
    v = np.array([[.6, .8, 0.], [0., 0., 1.], [-.8, .6, 0.]])
    levels = np.array([.2, .2+gap, .7])
    fock = np.diag([0., -.3, 0., 0.])
    ix = np.array([0, 2, 3])
    fock[np.ix_(ix, ix)] = (v*levels) @ v.T
    obj = reference(fock, [.4, -.3, .5, .6])
    old_c, old_e = obj.mo_coeff, obj.mo_energy
    assert _vcd._pair_virtuals(obj, 'MGGA', np, None) > 1.e-4
    np.testing.assert_array_equal(old_c, np.eye(4))
    np.testing.assert_array_equal(old_e, [.4, -.3, .5, .6])
    np.testing.assert_array_equal(obj.mo_coeff[:, 1], old_c[:, 1])
    assert_allclose(obj.mo_energy[ix], levels, atol=1.e-13, rtol=0.)
    assert_allclose(obj.mo_coeff.T @ fock @ obj.mo_coeff, np.diag(obj.mo_energy), atol=1.e-14)
    changed = obj.mo_coeff
    assert _vcd._pair_virtuals(obj, 'MGGA', np, None) < 1.e-12
    assert obj.mo_coeff is changed


def test_reject_invalid_virtuals():
    for bad in (np.nan, -.5):
        obj = reference(np.diag([.2, -.3, bad, .8]), [.2, -.3, .3, .8])
        with pytest.raises(ValueError, match='finite'):
            _vcd._pair_virtuals(obj, 'MGGA', np, None)
        obj = reference(np.diag([.2, -.3, .3, .8]), [.2, -.3, bad, .8])
        with pytest.raises(ValueError, match='finite'):
            _vcd._pair_virtuals(obj, 'MGGA', np, None)
