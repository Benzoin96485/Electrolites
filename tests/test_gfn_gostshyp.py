"""Density, pressure, nuclear and occupation derivatives with GOSTSHYP."""
import numpy as np
import pytest

from benchmarks import gfn_pv_orca as pv
from electrolites import pressure, xtb
from electrolites.moist_radii import RadiiSet
from test_gfn import gfn, require_data


def water():
    return pv.molecule(pv.SYSTEMS['water'])


@pytest.mark.parametrize('suppress', (False, True))
def test_trace_regularization(gfn, suppress):
    import torch
    from electrolites._gfn_gostshyp import _trace_inverse
    lo, hi = pressure.TRACE_WINDOW
    traces = np.array([0., lo*.99, lo, 1.6e-11, 3.e-11, 5.3e-11, 7.e-11, hi, hi*1.001, 1.])
    values = np.r_[-traces[::-1], traces]
    t = torch.tensor(values, requires_grad=True)
    r = _trace_inverse(t, suppress)
    dr, = torch.autograd.grad(r.sum(), t, create_graph=True)
    ddr, = torch.autograd.grad(dr.sum(), t)
    reference = pressure._reciprocal(values, suppress)
    for a, b in zip((r, dr, ddr), reference):
        np.testing.assert_allclose(a.detach().numpy(), b, atol=1.e-15, rtol=5.e-12)


@pytest.mark.parametrize('level,spin', [(1, False), (2, False), (1, True), (2, True)])
def test_packed_energy_operator_and_response(gfn, level, spin):
    import torch
    if spin:
        require_data()
    mol = pv.molecule(pv.SYSTEMS['oh']) if spin else water()
    kw = dict(spin_polarized=spin, temperature=600.)
    a = gfn(mol, level, **kw).run()
    b = gfn(mol, level, gostshyp=3., pv=4., **kw).run()
    assert b.with_pressure.mol.nao == b.basis.nao != mol.nao
    np.testing.assert_allclose(b.with_pressure.mol.atom_coords(), b.xyz, rtol=0., atol=1.e-14)
    dm = b.make_rdm1()
    load, model = b.with_pressure, b._model
    e, v = load.kernel(dm)
    assert abs(e-b.components['pv']-b.components['gostshyp']) < 1.e-14
    assert abs(e-(b.e_tot-a.e_tot)) > 1.e-10  # electronic relaxation
    base = a._model.fock(a._model.populations(b._dm))
    wet = model.fock(model.populations(b._dm))
    delta = b._numpy(wet-base)
    np.testing.assert_allclose(delta, np.broadcast_to(v, delta.shape), rtol=0., atol=1.e-13)
    total = b.make_rdm1(spin_resolved=False)
    x = model.value(total).requires_grad_()
    direction = np.random.default_rng(114).normal(size=total.shape)
    direction = .5*(direction+direction.T)
    op, = torch.autograd.grad(model.gost.energy(x), x, create_graph=True)
    response, = torch.autograd.grad(op, x, grad_outputs=model.value(direction))
    np.testing.assert_allclose(b._numpy(op), v, rtol=0., atol=1.e-13)
    np.testing.assert_allclose(b._numpy(response), load.response(dm, direction),
                               rtol=1.e-11, atol=1.e-12)
    assert np.linalg.norm(v) > 1.e-6
    np.testing.assert_allclose(b.gradient().sum(0), 0., rtol=0., atol=3.e-11)


@pytest.mark.parametrize('suppress', (False, True))
def test_signed_amplitudes_and_streaming(gfn, suppress):
    import torch
    mol = water()
    mol.max_memory = 1
    options = dict(cavity='ISWIG', suppress_negative=suppress,
                   radii_table=RadiiSet(elements={1: .495, 8: .684}))
    mf = gfn(mol, 2, gostshyp=2., pressure_options=options)
    dm = gfn(mol, 2).run().make_rdm1()
    model = mf._model
    load = mf.with_pressure
    expected, v = load.kernel(dm)
    assert load.info['negative'] > 0
    assert load.info['suppressed'] == (load.info['negative'] if suppress else 0)
    x = model.value(dm).requires_grad_()
    energy = model.gost.energy(x)
    op, = torch.autograd.grad(energy, x)
    assert load._stored is None
    assert abs(float(energy.detach())-expected) < 1.e-12
    np.testing.assert_allclose(mf._numpy(op), v, atol=2.e-12, rtol=2.e-11)


@pytest.mark.parametrize('level,options', [
    (1, dict(cavity='ISWIG', cut_a=1.e-8, lebedev_order=17)),
    (2, dict(cavity='CFC-DROP', cfc={'c': 6.}, lebedev_order=17)),
    (2, dict(cavity='DROP', wleb_prune=0, drop_tolerance=1.e-13)),
])
def test_combined_gradient(gfn, level, options):
    kw = dict(backend='native', pv=2., gostshyp=4., pressure_options=options)
    a = xtb.run(water(), level, grad=True, **kw)
    b = xtb.run(water(), level, grad='central', step=1.e-4, **kw)
    assert a.gostshyp == 4. and a.pv == 2. and a.gradient_method == 'analytic'
    assert b.gradient_method == 'central' and b.gostshyp_energy == a.gostshyp_energy
    assert a.gostshyp_energy > 0. and abs(a.pv_energy-2.*pressure.GPA*a.volume) < 1.e-14
    np.testing.assert_allclose(a.gradient, b.gradient, rtol=0., atol=3.e-8)


def verify_oh(gfn, cavity, device):
    require_data()
    mol = pv.molecule(pv.SYSTEMS['oh'])
    kw = dict(gostshyp=2., pressure_options=dict(cavity=cavity),
              spin_polarized=True, device=device)
    stationary = gfn(mol, 2, resolve_degeneracy=False, **kw).run()
    modes = stationary.stability(3)
    assert modes.eigenvalues[0] < -.58 and not modes.stable
    assert abs(stationary.mo_occ[1, 2]-.5) < 2.e-5
    relaxed = gfn(mol, 2, **kw).run()
    assert relaxed.stability().eigenvalues[0] > 3.e-5
    assert abs(relaxed.initial_energy-stationary.e_tot) < 1.e-12
    assert 2.82e-4 < stationary.e_tot-relaxed.e_tot < 2.84e-4
    assert .943 < relaxed.mo_occ[1, 2] < .945
    heated = gfn(mol, 2, temperature=600., **kw).run()
    assert heated.initial_energy is None and heated.stability().eigenvalues[0] > .20


@pytest.mark.parametrize('cavity', pv.CAVITIES.values())
def test_unstable_oh(gfn, cavity):
    verify_oh(gfn, cavity, 'cpu')


def test_restart_and_static_limit(gfn):
    mol = water()
    mf = gfn(mol, 2, gostshyp=0.).run()
    gas = gfn(mol, 2).run()
    assert mf.e_tot == gas.e_tot and mf.components['gostshyp'] == 0.
    np.testing.assert_array_equal(mf.make_rdm1(), gas.make_rdm1())
    mf.gostshyp = 3.
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
    mf.run(gas.make_rdm1())
    x = xtb.run(mol, 2, gostshyp=3., backend='native', grad=True)
    assert x.pv is None and x.pv_energy is None and x.volume > 0.
    assert abs(x.gostshyp_energy-mf.with_pressure.e_gostshyp) < 1.e-12
    np.testing.assert_allclose(mf.gradient(), x.gradient, rtol=0., atol=2.e-10)
    mf.with_pressure.suppress_negative = True
    with pytest.raises(RuntimeError, match='model changed'):
        mf.get_fock()


@pytest.mark.parametrize('kw', [
    dict(gostshyp=-1.), dict(gostshyp='1GPa'), dict(gostshyp=True),
    dict(gostshyp=np.inf), dict(gostshyp=np.nan),
    dict(gostshyp=2., pressure_options=dict(cavity='ISODENSITY')),
    dict(gostshyp=2., pressure_options=dict(suppress_negative=1)),
    dict(gostshyp=2., solvent='water'),
    dict(gostshyp=2., model='xtb-cosmo', solvent='water'),
])
def test_rejected_inputs(gfn, kw):
    with pytest.raises(ValueError):
        gfn(water(), **kw)


@pytest.mark.parametrize('level,backend', [(0, 'native'), (2, 'tblite'), (1, 'xtb')])
def test_rejected_backends(level, backend):
    with pytest.raises(ValueError, match='GOSTSHYP'):
        xtb.run(water(), level, backend=backend, gostshyp=1.)


@pytest.mark.parametrize('cavity', pv.CAVITIES.values())
def test_relaxed_oh_gradient(gfn, cavity):
    require_data()
    mol = pv.molecule(pv.SYSTEMS['oh'])
    kw = dict(gostshyp=2., pressure_options=dict(cavity=cavity), spin_polarized=True)
    mf = gfn(mol, 2, **kw).run()
    h = .0001
    energies = []
    for k in (-2, -1, 1, 2):
        xyz = mol.atom_coords()
        xyz[1, 2] += k*h
        shifted = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        sd = gfn(shifted, 2, **kw).run()
        assert sd.stability().stable and .943 < sd.mo_occ[1, 2] < .945
        energies.append(sd.e_tot)
    fd = np.dot([1., -8., 8., -1.], energies)/(12*h)
    assert abs(fd-mf.gradient()[1, 2]) < 1.e-8
