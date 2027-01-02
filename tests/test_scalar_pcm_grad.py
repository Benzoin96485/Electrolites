"""The reaction field polarizes the solute outside the scalar decoupling."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

from benchmarks import scalar_pcm_grad as demo
from electrolites import efg_hfc as eh, mossbauer
from electrolites.scalar_rel import scalar_relativistic


@pytest.mark.parametrize('label', demo.CASES)
def test_reoptimized_pcm(label):
    for errors in demo.compare(**demo.CASES[label]).values():
        assert max(errors.values()) < 2.e-8


@pytest.mark.parametrize('options', [
    dict(fit=True, outer=True),
    dict(closed=True, method='dkh1', atomic=True, pcm='SS(V)PE', surface='SWIG'),
    dict(method='x2c', xc='pbe0', grid_response=False, h=.0002),
])
def test_other_paths(options):
    err, = demo.compare(steps=(1,), **options).values()
    assert max(err.values()) < 5.e-8


@pytest.mark.parametrize('only_dfj', [False, True])
def test_cache_and_projection(only_dfj):
    mf = demo.solve(0., method='dkh2', xc='pbe0', fit=True, only_dfj=only_dfj)
    fit, cderi = mf.with_df, mf.with_df._cderi
    pcm = mf.with_solvent
    cache = pcm._intermediates
    saved = {k: cache[k].copy() for k in ('q', 'v_grids', 'q_sym', 'dm')}
    before = (pcm.e, mf.e_tot, pcm.equilibrium_solvation, pcm.surface)
    axes = np.stack([demo.ref.DIRECTION, np.zeros((3, 3)), -3.*demo.ref.DIRECTION])
    indices = [2, 0]
    rows = eh.gradients(mf, indices, tol=1.e-11)
    electric = eh.efg_grad(mf, indices, directions=axes, tol=1.e-11)
    magnetic = eh.hfc_grad(mf, indices, directions=axes, tol=1.e-11)
    assert [row['atom'] for row in rows] == indices
    for r, a, b in zip(rows, electric, magnetic):
        assert r['grid_response'] and r['response_residual'] < 1.e-8
        assert r['solvent'] == a['solvent'] == b['solvent'] == dict(
            method='COSMO', eps=80.151, equilibrium=True, surface='ISWIG', lebedev_order=11)
        for key in ('dV_el', 'dV_nuc', 'dV', 'drho0', 'dA', 'dA_antisym', 'drho_spin'):
            p = r['prefactor'] if key.startswith('dA') else 1.
            projected = np.tensordot(axes, r[key], axes=((1, 2), (0, 1)))
            value = (a if key in a else b)[key]
            assert_allclose(value/p, projected/p, atol=5.e-9, rtol=0)
            assert_allclose(r[key].sum(axis=0)/p, 0., atol=2.e-8, rtol=0)
    assert mf.with_df is fit and mf.with_df._cderi is cderi
    assert pcm._intermediates is cache and pcm.surface is before[-1]
    assert (pcm.e, mf.e_tot, pcm.equilibrium_solvation) == before[:3]
    for k, v in saved.items():
        np.testing.assert_array_equal(cache[k], v)


def test_no_reaction_field_limit():
    gas = demo.solve(0., pcm=None)
    wet = demo.solve(0., eps=1.)
    polarized = demo.solve(0.)
    a, b, c = [demo.response(mf)[0] for mf in (gas, wet, polarized)]
    assert 'solvent' not in a and b['solvent']['eps'] == 1.
    for key in ('dV', 'drho0', 'dA', 'drho_spin'):
        p = b['prefactor'] if key == 'dA' else 1.
        assert_allclose(a[key]/p, b[key]/p, atol=1.e-9, rtol=0)
        assert np.max(abs((b[key]-c[key])/p)) > 1.e-7


def test_stale_solvent():
    mf = demo.solve(0., pcm='IEF-PCM')
    model = mf.with_solvent
    for attr, value in [('method', 'SS(V)PE'), ('eps', 2.), ('vdw_scale', 1.25),
                        ('r_probe', .25), ('surface_discretization_method', 'SWIG'),
                        ('lebedev_order', 17), ('e', float(model.e)+.001)]:
        stale = copy(mf)
        stale.with_solvent = copy(model)
        setattr(stale.with_solvent, attr, value)
        with pytest.raises(ValueError, match='PCM'):
            demo.response(stale)
    model.frozen = True
    with pytest.raises(ValueError, match='frozen'):
        demo.response(mf)
    model.frozen = False
    model.frozen_dm0_for_finite_difference_without_response = mf.make_rdm1()
    with pytest.raises(ValueError, match='frozen'):
        demo.response(mf)
    del model.frozen_dm0_for_finite_difference_without_response
    fresh = demo.attach(demo.solve(0., pcm=None))
    with pytest.raises(ValueError, match='converge'):
        demo.response(fresh)
    fresh.with_solvent.kernel(fresh.make_rdm1())
    with pytest.raises(ValueError, match='converge'):
        demo.response(fresh)
    model.reset(mf.mol.set_geom_(mf.mol.atom_coords()+.1, unit='Bohr', inplace=False))
    with pytest.raises(ValueError, match='inconsistent'):
        demo.response(mf)


def test_hf1e_shortcut_is_not_equilibrium():
    mol = demo.solve(0., single=True).mol
    mf = demo.attach(scalar_relativistic(scf.UHF(mol), 'x2c')).run()
    with pytest.raises(ValueError, match='HF1e'):
        demo.response(mf)


def test_finite_iron_calibration():
    x = demo.iron
    mf = x.iron('dkh22_gauss', prepare=demo.wet_iron)
    options = dict(geometry='model', calibration=x.standard(mf), spin=x.FE_SPIN)
    r, = mossbauer.gradients(mf, directions=x.FE_DIR, **options)
    assert r['solvent']['method'] == 'C-PCM'
    assert r['splitting_status'] == 'regular'
    assert_allclose(r['d_isomer_shift_mm_s'], -.41*r['drho0'], atol=1.e-13, rtol=0)
    gas = x.iron('dkh22_gauss')
    with pytest.raises(ValueError, match='protocol'):
        mossbauer.gradients(gas, directions=x.FE_DIR, **options)
