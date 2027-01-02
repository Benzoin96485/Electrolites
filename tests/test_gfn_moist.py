"""Valence effective cores, electrostatic derivatives and local stability."""
import numpy as np
import pytest

from benchmarks import gfn_moist_orca as ref
from electrolites import xtb
from electrolites.moist_radii import RadiiSet
from test_gfn import gfn, require_data


def molecule(name='water'):
    return ref.pv.molecule(ref.pv.SYSTEMS[name])


@pytest.mark.parametrize('model', ref.METHODS)
@pytest.mark.parametrize('point', (True, False))
def test_density_and_field_derivatives(gfn, model, point):
    import torch
    case = ref.Case(2, model, point=point)
    mol = molecule()
    mf = gfn(mol, 2, **ref.settings(case)).run()
    sol = mf.with_solvent
    np.testing.assert_array_equal(sol.core, [6., 1., 1.])
    np.testing.assert_array_equal(sol.mol.atom_charges(), [8, 1, 1])
    assert sol.mol.nao == mf.basis.nao != mol.nao
    assert sol.point_potential == point
    np.testing.assert_allclose(sol.mol.atom_coords(), mf.xyz, atol=1.e-14, rtol=0.)
    dm = mf.make_rdm1()
    energy, v = sol.kernel(dm)
    assert abs(energy-mf.components['moist']) < 1.e-13
    assert abs(energy-(mf.e_tot-gfn(mol, 2).run().e_tot)) > 1.e-8
    assert abs(energy-.5*sol._fields[0]@sol.charges(dm)) < 1.e-13
    # Compare the packed functional with independent AO operator and
    # linear-response implementations, including the normal-field channel.
    m = mf._model
    gas = gfn(mol, 2)._model
    base = gas.fock(gas.populations(mf._dm))
    wet = m.fock(m.populations(mf._dm))
    np.testing.assert_allclose(mf._numpy(wet-base), v, atol=1.e-12, rtol=0.)
    d = m.value(dm).requires_grad_()
    value = m.moist.energy(d)
    op, = torch.autograd.grad(value, d, create_graph=True)
    direction = np.random.default_rng(17).normal(size=dm.shape)
    direction += direction.T.copy()
    hv, = torch.autograd.grad(op, d, grad_outputs=m.value(direction))
    np.testing.assert_allclose(mf._numpy(op), v, atol=1.e-13, rtol=1.e-10)
    np.testing.assert_allclose(mf._numpy(hv), sol._B_dot_x(direction), atol=1.e-12, rtol=1.e-10)
    np.testing.assert_allclose(mf.gradient().sum(0), 0., atol=1.e-10)


@pytest.mark.parametrize('level,model,options', [
    (1, 'moist-iefpcm', dict(point_potential=False, cavity='ISWIG', cut_a=1.e-8)),
    (2, 'moist-dpcm', dict(cavity='CFC-DROP', cfc={'c': 6.})),
    (1, 'moist-lpb', dict(ionic_strength=.15, temperature=310.)),
    (2, 'moist-nle', dict(point_potential=False, correlation_length=22., refractive_index=1.4)),
])
def test_combined_analytic_gradient(gfn, level, model, options):
    mol = molecule()
    kw = dict(backend='native', pv=2., gostshyp=3., model=model, solvent='water',
              moist_options=dict(lebedev_order=17, **options))
    a = xtb.run(mol, level, grad=True, **kw)
    b = xtb.run(mol, level, grad='central', step=.0001, **kw)
    assert a.gradient_method == 'analytic' and b.gradient_method == 'central'
    assert a.moist_energy < 0. and a.gostshyp_energy > 0. and a.pv_energy > 0.
    assert abs(a.moist_energy-b.moist_energy) < 1.e-13
    np.testing.assert_allclose(a.gradient, b.gradient, atol=5.e-8, rtol=0.)


@pytest.mark.parametrize('model', ref.METHODS)
def test_oh_branches(gfn, model):
    require_data()
    mol = molecule('oh')
    kw = ref.settings(ref.Case(2, model, 'oh'))
    symmetric = gfn(mol, 2, **kw).run()
    assert symmetric.stability().eigenvalues[0] < -.69
    kw['resolve_degeneracy'] = True
    ground = gfn(mol, 2, **kw).run()
    assert abs(ground.initial_energy-symmetric.e_tot) < 1.e-12
    assert ground.stability().eigenvalues[0] > 3.e-5
    assert .95 < ground.mo_occ[1, 2] < .98
    assert .00036 < symmetric.e_tot-ground.e_tot < .00057
    kw['temperature'] = 600.
    heated = gfn(mol, 2, **kw).run()
    assert heated.stability().stable and heated.initial_energy is None
    assert .5 < heated.mo_occ[1, 2] < .505


def test_polarization_and_solvation(gfn):
    mol = molecule()
    kw = dict(model='moist-cpcm', backend='native', grad=True, solvent='Water')
    sol = xtb.solvation(mol, 2, **kw)
    assert sol.solution.volume > 0. and sol.solution.pv_energy is None
    assert sol.solution.solvent == 'water' and sol.gas.moist_energy is None
    assert sol.solution.moist_energy < sol.energy < 0.
    dry = gfn(mol, 2, model='moist-cpcm', solvent=1.).run()
    assert dry.components['moist'] == 0.
    assert abs(dry.e_tot-sol.gas.energy) < 1.e-12
    np.testing.assert_allclose(dry.gradient(), sol.gas.gradient, rtol=0., atol=1.e-10)
    opts = dict(model='moist-iefpcm', solvent=78.355)
    a = gfn(mol, 2, **opts).run()
    b = gfn(mol, 2, model='moist-iefpcm', solvent='water').run()
    assert a.e_tot == b.e_tot
    np.testing.assert_array_equal(a.make_rdm1(), b.make_rdm1())
    scan = xtb.as_pyscf_method(mol, 2, backend='native', **opts).nuc_grad_method().as_scanner()
    moved = mol.set_geom_(1.03*mol.atom_coords(), unit='Bohr', inplace=False)
    energy, grad = scan(moved)
    direct = gfn(moved, 2, **opts).run()
    assert abs(energy-direct.e_tot) < 1.e-12 and abs(energy-a.e_tot) > 1.e-6
    np.testing.assert_allclose(grad, direct.gradient(), atol=1.e-11, rtol=0.)


def test_shared_cavity_restart_and_stale_options(gfn):
    opts = dict(cavity='CFC-DROP', cfc={'c': 4.}, radii_table=RadiiSet('bondi'))
    mf = gfn(molecule(), 1, pv=5., gostshyp=1., pressure_options=opts,
             model='moist-iefpcm', solvent='water').run()
    assert mf.with_solvent._host is mf.with_pressure.surface
    opts['cfc']['c'] = 6.
    assert mf.pressure_options['cfc']['c'] == 4.
    dm = mf.make_rdm1()
    mf.moist_options = dict(point_potential=False)
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
    mf.run(dm)
    assert not mf.with_solvent.point_potential
    mf.with_solvent.eps = 20.
    with pytest.raises(RuntimeError, match='model changed'):
        mf.get_fock()
    mf.run()
    mf.solvent = 'thf'
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
    mf.run()
    assert mf.with_solvent.eps == 7.4257


def test_nle_source_and_lpb_limits(gfn):
    mol = molecule()
    opts = dict(solvent='water', model='moist-nle')
    kw = dict(correlation_length=21., eps_inf=1.8)
    default = gfn(mol, 2, **opts, moist_options=kw).run()
    potential = gfn(mol, 2, **opts, moist_options=dict(kw, nle_source='potential')).run()
    assert default.with_solvent.nle_source == 'mixed'
    assert abs(potential.e_tot-default.e_tot) > 1.e-8
    lpb = gfn(mol, 2, solvent='water', model='moist-lpb', moist_options={'kappa': 0.}).run()
    salt = gfn(mol, 2, solvent='water', model='moist-lpb',
               moist_options={'ionic_strength': 0.}).run()
    assert abs(lpb.e_tot-salt.e_tot) < 1.e-12
    np.testing.assert_allclose(lpb.gradient(), salt.gradient(), atol=1.e-11, rtol=0.)
    # At finite angular resolution the zero-salt operator still differs
    # from the discretized IEF-PCM operator.
    ief = gfn(mol, 2, solvent='water', model='moist-iefpcm').run()
    assert abs(lpb.e_tot-ief.e_tot) > 1.e-12


@pytest.mark.parametrize('kw', [
    dict(solvent=True), dict(solvent='unknown'), dict(solvent=.9), dict(solvent=np.nan),
    dict(state='bar1mol'), dict(model='moist-unknown'), dict(model='moist-lpb'),
    dict(model='moist-nle'), dict(moist_options=['DROP']), dict(moist_options=dict(esp='ri')),
    dict(moist_options=dict(point_potential='yes')), dict(moist_options=dict(kappa=0.)),
    dict(moist_options=dict(cavity='ISODENSITY')), dict(moist_options=dict(cavity='SWIG')),
    dict(pv=2., pressure_options={'cavity': 'DROP'}, moist_options={'cavity': 'CFC-DROP'}),
])
def test_invalid_moist_settings(gfn, kw):
    args = dict(model='moist-cpcm', solvent='water')
    args.update(kw)
    with pytest.raises(ValueError):
        gfn(molecule(), **args)


@pytest.mark.parametrize('level,backend', [(0, 'native'), (2, 'tblite'), (1, 'xtb')])
def test_invalid_backends(level, backend):
    with pytest.raises(ValueError, match='MOIST'):
        xtb.run(molecule(), level, backend=backend, model='moist-cpcm', solvent='water')
    with pytest.raises(ValueError, match='moist_options'):
        xtb.run(molecule(), level, backend=backend, moist_options={})


@pytest.mark.parametrize('pressure', [False, True])
def test_solvation_uses_consistent_reference(gfn, pressure):
    mol = molecule()
    options = dict(point_potential=False, cavity='CFC-DROP', kappa=.12)
    kw = dict(backend='native', grad=True)
    if pressure:
        kw.update(pv=1.3, gostshyp=3., pressure_options=dict(lebedev_order=17))
    result = xtb.solvation(mol, 1, model='moist-lpb', solvent='water', moist_options=options, **kw)
    if pressure:
        assert result.gas.volume == result.solution.volume
        assert result.gas.pv_energy == result.solution.pv_energy
        assert result.gas.gostshyp_energy != result.solution.gostshyp_energy
        kw['pressure_options']['cavity'] = 'CFC-DROP'
    direct = xtb.run(mol, 1, **kw)
    assert direct.energy == result.gas.energy
    np.testing.assert_allclose(result.gradient, result.solution.gradient-direct.gradient,
                               atol=1.e-12, rtol=0.)
