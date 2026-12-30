"""Equilibrium point-potential C-PCM for scalar Hamiltonians."""
from functools import partial

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import scalar_cpcm_orca as wet
from benchmarks import scalar_point_potential as demo
from electrolites import efg_hfc, mossbauer, scalar_point_potential as point, td_point_potential
from electrolites.scalar_rel import scalar_relativistic


@pytest.mark.parametrize('case', demo.CASES)
def test_reoptimized_energy_and_probes(case):
    results = demo.model.compare(**demo.options(case), gradient=point.scf_gradient)
    for errors in results.values():
        assert errors['energy'] < 1.e-8
        assert max(errors.values()) < 2.e-8


def test_projected_after_cartesian():
    mf = demo.model.solve(0., **demo.options('nh2-dkh2'))
    old = mf.with_solvent._intermediates
    before = {k: old[k].copy() for k in ('q', 'dm', 'v_grids')}
    u = demo.model.ref.DIRECTION
    axes = np.stack([np.zeros_like(u), 2*u, -u, u[::-1]])
    full = efg_hfc.gradients(mf, [2, 0], tol=1.e-11)
    electric = efg_hfc.efg_grad(mf, [2, 0], directions=axes, tol=1.e-11)
    spin = efg_hfc.hfc_grad(mf, [2, 0], directions=axes, tol=1.e-11)
    assert [r['atom'] for r in full] == [2, 0]
    for row, a, b in zip(full, electric, spin, strict=True):
        assert row['solvent'] == a['solvent'] == b['solvent']
        assert row['solvent']['solute_potential'] == 'point'
        assert row['grid_response'] and row['response_residual'] < 1.e-8
        for key in ('dV', 'dV_el', 'dV_nuc', 'drho0', 'dA', 'dA_antisym', 'drho_spin'):
            p = row['prefactor'] if key.startswith('dA') else 1.
            expected = np.tensordot(axes, row[key], axes=((1, 2), (0, 1)))
            result = (a if key in a else b)[key]
            assert_allclose(result/p, expected/p, atol=2.e-8, rtol=0)
            assert_allclose(row[key].sum(axis=0)/p, 0., atol=2.e-8, rtol=0)
    assert mf.with_solvent._intermediates is old
    for k, value in before.items():
        np.testing.assert_array_equal(value, old[k])


def test_fixed_grid():
    errors, = demo.model.compare(**demo.options('nh2-dkh2'), grid_response=False,
                                 gradient=point.scf_gradient, h=.0002, steps=(1,)).values()
    assert max(errors.values()) < 5.e-8


def test_unit_dielectric():
    gas = demo.model.solve(0., pcm=None)
    wet = demo.model.solve(0., prepare=partial(point.attach, eps=1.))
    assert_allclose(gas.e_tot, wet.e_tot, atol=1.e-11, rtol=0)
    assert_allclose(gas.nuc_grad_method().kernel(), point.scf_gradient(wet),
                    atol=1.e-9, rtol=0)
    for a, b in zip(demo.model.response(gas), demo.model.response(wet), strict=True):
        for key in ('dV', 'drho0', 'dA', 'drho_spin'):
            p = a['prefactor'] if key == 'dA' else 1.
            assert_allclose(a[key]/p, b[key]/p, atol=1.e-9, rtol=0)


def test_driver_lifetime():
    gas = demo.model.solve(0., pcm=None)
    h = gas.with_x2c
    saved = gas.mo_coeff.copy()
    wet = point.attach(gas, lebedev_order=11)
    assert wet.with_x2c is not h and wet.with_x2c.settings() == h.settings()
    assert gas.converged and not wet.converged and wet.mo_coeff is None
    with pytest.raises(ValueError, match='converge'):
        point.scf_gradient(wet)
    wet.run()
    assert wet.converged and wet.undo_solvent().with_x2c is wet.with_x2c
    dup = wet.copy()
    assert dup.with_solvent is not wet.with_solvent
    assert dup.with_x2c is not wet.with_x2c
    assert_allclose(point.scf_gradient(wet), point.scf_gradient(dup), atol=1.e-12)
    other = gas.mol.set_geom_(gas.mol.atom_coords()+.03, unit='Bohr', inplace=False)
    dup.reset(other)
    assert not dup.converged and dup.with_x2c.mol is other and dup.with_solvent.mol is other
    assert wet.converged and wet.with_x2c.mol is gas.mol
    np.testing.assert_array_equal(gas.mo_coeff, saved)
    dup.run()
    assert_allclose(point.scf_gradient(wet), point.scf_gradient(dup), atol=2.e-8, rtol=0)
    assert h._built_settings == h.settings()


def test_no_crossing_point_and_native_or_td():
    x = demo.model.solve(0., **demo.options('nh2-x2c'))
    for call in (x.TDA, x.TDDFT, x.TDHF, x.to_gpu, x.undo_x2c, x.Hessian,
                 x.density_fit, x.nuc_grad_method, x.gen_response, x.to_cpu):
        with pytest.raises(NotImplementedError):
            call()
    gas = x.undo_solvent()
    with pytest.raises(NotImplementedError):
        td_point_potential.attach(gas)
    with pytest.raises(ValueError, match='vacuum'):
        point.attach(x)
    with pytest.raises(NotImplementedError, match='scalar_relativistic'):
        point.attach(scf.UHF(x.mol))
    with pytest.raises(NotImplementedError):
        point.attach(gas.density_fit())
    mol = gto.M(atom='H 0 0 0', basis='6-31g', spin=1, verbose=0)
    with pytest.raises(NotImplementedError):
        point.attach(scalar_relativistic(scf.UHF(mol)))
    with pytest.raises(ValueError, match='scalar'):
        point.scf_gradient(gas)
    x.with_solvent.eps = 3.
    with pytest.raises(ValueError, match='stale'):
        demo.model.response(x)
    x.with_solvent.eps = wet.EPS
    x.with_solvent.build()
    with pytest.raises(ValueError, match='surface'):
        demo.model.response(x)


def test_bad_state():
    x = demo.model.solve(0., **demo.options('nh2-x2c'))
    h = x.with_x2c
    h.light_speed += 1.
    with pytest.raises(ValueError, match='scalar'):
        point.scf_gradient(x)
    h.light_speed -= 1.
    h.external = object()
    with pytest.raises(ValueError, match='external'):
        point.scf_gradient(x)
    h.external = None
    x.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        point.scf_gradient(x)
    x.with_solvent.frozen = False
    x.max_memory = 1.e-6
    with pytest.raises(MemoryError):
        demo.model.response(x)


def test_calibration_is_specific_to_the_solute_model():
    iron = wet.ref
    x = iron.iron('dkh22_gauss', prepare=point.attach)
    g = iron.iron('dkh22_gauss', prepare=demo.model.wet_iron)
    cal = iron.standard(x)
    options = dict(geometry='model', spin=iron.FE_SPIN, calibration=cal)
    with pytest.raises(ValueError, match='protocol'):
        mossbauer.gradients(g, directions=iron.FE_DIR, **options)
    r, = mossbauer.gradients(x, directions=iron.FE_DIR, **options)
    assert r['solvent']['solute_potential'] == 'point'
    assert_allclose(r['d_isomer_shift_mm_s'], -.41*r['drho0'], atol=1.e-13, rtol=0)


def test_wet_iron_archive():
    with np.load(wet.ARCHIVE, allow_pickle=False) as data:
        for case in wet.MODELS:
            for i in wet.ref.FE_STEPS:
                v, q = data[f'vq_{case}_{i}'].T/1.e9
                row = data[f'row_{case}_{i}']
                assert len(v) == len(data[f'geo_{i}'])
                assert_allclose(.5*wet.FACTOR*(v @ q), row[-1], atol=5.e-9, rtol=0)
        a, b = [wet.compare(data, 'dkh22_gauss', flag) for flag in (False, True)]
    assert a['static']['energy'] > 5.e-5 and b['static']['energy'] < 3.e-8
    assert a['static']['potential'] > 2.e-3 and b['static']['potential'] < 1.e-8
    assert b['static']['charge'] < 2.e-8 and b['overlap'] > .99
    assert a['slopes'][0]['efg'] > 1.e-5 and b['slopes'][0]['efg'] < 5.e-7
    assert b['slopes'][0]['sd'] > 8.e-5 and b['slopes'][0]['mirror'] < 5.e-7
    for r in (a, b):
        assert r['slopes'][0]['internal'] < 2.e-6
