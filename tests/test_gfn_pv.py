"""Static pV energy, SCF invariance and geometry derivatives in GFN1/2."""
import numpy as np
import pytest

from benchmarks import gfn_pv_orca as ref
from electrolites import pressure, xtb
from electrolites.moist_radii import RadiiSet
from test_gfn import gfn, require_data


def water():
    return ref.molecule(ref.SYSTEMS['water'])


@pytest.mark.parametrize('level', (1, 2))
@pytest.mark.parametrize('cavity', ('DROP', 'CFC-DROP', 'ISWIG'))
def test_pv_fixed_density_and_linear_pressure(gfn, level, cavity):
    mol = water()
    settings = dict(cavity=cavity)
    base = gfn(mol, level).run()
    zero = gfn(mol, level, pv=0., pressure_options=settings).run()
    a, b = [gfn(mol, level, pv=p, pressure_options=settings).run() for p in (5., 25.)]
    assert base.with_pressure is None and 'pv' not in base.components
    assert zero.e_tot == base.e_tot and zero.components['pv'] == 0.
    for mf in (a, b):
        assert mf.converged and mf.cycles == base.cycles
        assert abs(sum(mf.components.values())-mf.e_tot) < 1.e-14
        np.testing.assert_array_equal(mf.make_rdm1(), base.make_rdm1())
        np.testing.assert_array_equal(mf.get_fock(), base.get_fock())
        for attr in ('mo_energy', 'mo_occ', 'charges', 'spins'):
            np.testing.assert_array_equal(getattr(mf, attr), getattr(base, attr))
    e = pressure.GPA*zero.with_pressure.volume()
    assert abs((b.e_tot-a.e_tot)/20.-e) < 1.e-14
    assert abs(b.components['pv']-25.*e) < 1.e-14
    g = pressure.GPA*zero.with_pressure.surface.volume_gradient()
    np.testing.assert_allclose((b.gradient()-a.gradient())/20., g, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(b.gradient().sum(0), 0., atol=2.e-11, rtol=0.)


@pytest.mark.parametrize('level,options', [
    (1, dict(cavity='ISWIG', cut_a=1.e-8, lebedev_order=17)),
    (2, dict(cavity='DROP', wleb_prune=0, drop_tolerance=1.e-13,
             radii_table=RadiiSet('bondi'))),
    (2, dict(cavity='CFC-DROP', cfc={'c': 6.}, lebedev_order=17)),
])
def test_analytic_gradient_and_adapter(gfn, level, options):
    mol = water()
    opts = dict(backend='native', pv=17., pressure_options=options)
    a = xtb.run(mol, level, grad=True, **opts)
    d = xtb.run(mol, level, grad='central', step=1.e-4, **opts)
    assert a.pv == 17. and a.volume > 0. and a.gradient_method == 'analytic'
    assert d.gradient_method == 'central' and d.pv_energy == a.pv_energy
    assert abs(a.pv_energy-17.*a.volume*pressure.GPA) < 1.e-14
    np.testing.assert_allclose(a.gradient, d.gradient, atol=3.e-8, rtol=0.)
    scan = xtb.as_pyscf_method(mol, level, **opts).nuc_grad_method().as_scanner()
    moved = mol.set_geom_(1.03*mol.atom_coords(), unit='Bohr', inplace=False)
    energy, grad = scan(moved)
    b = xtb.run(moved, level, grad=True, **opts)
    assert b.volume != a.volume and abs(energy-b.energy) < 1.e-12
    np.testing.assert_allclose(grad, b.gradient, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('level', (1, 2))
def test_sp_oh_finite_occupation_transfer(gfn, level):
    require_data()
    mol = ref.molecule(ref.SYSTEMS['oh'])
    gas = gfn(mol, level, spin_polarized=True).run()
    loaded = gfn(mol, level, pv=25., spin_polarized=True).run()
    work = loaded.components['pv']
    assert abs(loaded.e_tot-gas.e_tot-work) < 1.e-12
    np.testing.assert_allclose(loaded.occupations, gas.occupations, atol=1.e-9, rtol=0.)
    if level == 1:
        assert loaded.initial_energy is None
    else:
        assert abs(loaded.initial_energy-gas.initial_energy-work) < 1.e-12
        assert loaded.e_tot < loaded.initial_energy-2.e-4


def test_stability_and_minimum_include_work(gfn):
    mol = ref.molecule(ref.SYSTEMS['oh'])
    gas = gfn(mol, 2, resolve_degeneracy=False).run()
    wet = gfn(mol, 2, pv=25., resolve_degeneracy=False).run()
    work = wet.components['pv']
    a, b = gas.stability(), wet.stability()
    assert not a.stable and not b.stable
    np.testing.assert_allclose(a.eigenvalues, b.eigenvalues, atol=1.e-10)
    for step in (0., .002):
        assert abs(b.trial(step).energy-a.trial(step).energy-work) < 1.e-10
    result = wet.minimum()
    target = gfn(mol, 2).run()
    assert result.stability.stable
    assert abs(result.mf.e_tot-target.e_tot-work) < 1.e-10
    assert abs(result.mf.components['pv']-work) < 1.e-14


def test_restart_and_stale_settings(gfn):
    options = {'cavity': 'CFC-DROP', 'cfc': {'c': 4.}}
    mf = gfn(water(), 2, pv=12., pressure_options=options).run()
    v = mf.with_pressure.volume()
    options['cfc']['c'] = 6.
    assert mf.pressure_options['cfc']['c'] == 4.
    mf.pv = 6.
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
    mf.run()
    assert abs(mf.with_pressure.volume()-v) < 1.e-12
    mf.pressure_options['cfc']['c'] = 6.
    with pytest.raises(RuntimeError, match='model changed'):
        mf.get_fock()
    mf.run()
    assert abs(mf.with_pressure.volume()-v) > .01
    mf.with_pressure.pv = 1.
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()


@pytest.mark.parametrize('kw', [
    dict(pv=-1.), dict(pv=True), dict(pv='1GPa'), dict(pv=np.nan), dict(pv=np.inf),
    dict(pressure_options={}), dict(pv=1., pressure_options=3),
    dict(pv=2., solvent='water'), dict(pv=1., model='xtb-cosmo', solvent='water'),
    dict(pv=1., pressure_options=dict(gostshyp=2.)),
    dict(pv=1., pressure_options=dict(cavity='ISODENSITY')),
    dict(pv=1., pressure_options=dict(cavity='ISWIG', wleb_prune=2)),
    dict(pv=1., pressure_options=dict(cavity='ISWIG', blend=(1., 2., 3.))),
    dict(pv=1., pressure_options=dict(cavity='CFC-DROP', cut_f=1.e-10)),
])
def test_gfn_rejects_unsupported_settings(gfn, kw):
    with pytest.raises(ValueError):
        gfn(water(), **kw)


@pytest.mark.parametrize('backend,level', [('tblite', 1), ('xtb', 2), ('native', 0)])
def test_wrong_driver(backend, level):
    with pytest.raises(ValueError, match='pV work'):
        xtb.run(water(), level, backend=backend, pv=1.)
