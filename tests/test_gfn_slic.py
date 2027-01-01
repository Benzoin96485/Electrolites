"""First and second derivatives of the nonlinear GFN surface reaction field."""
import numpy as np
import pytest

from benchmarks import gfn_slic_orca as ref
from electrolites import moist, xtb
from test_gfn import gfn, require_data


def verify_response(gfn, key, device):
    import torch
    c = ref.CASES[key]
    mol = ref.ref.pv.molecule(c.base.geometry())
    kw = ref.settings(c)
    kw['moist_options']['newton_tol'] = 1.e-13
    mf = gfn(mol, c.gfn, device=device, **kw).run()
    state = mf.with_solvent.solver_info['gfn_newton']
    assert state['converged'] and state['relative_residual'] <= 1.e-13
    assert state['solves'] >= mf.cycles and state['iterations'] > 0
    m, sol = mf._model, mf.with_solvent
    dm = mf.make_rdm1()
    d = m.value(dm).requires_grad_()
    energy = m.moist.energy(d)
    field, = torch.autograd.grad(energy, d, create_graph=True)
    assert abs(float(energy.detach())-sol.e) < 1.e-13
    np.testing.assert_allclose(mf._numpy(field), sol.v, rtol=0., atol=3.e-13)
    dirs = np.random.default_rng(731).normal(size=(2, *dm.shape))
    dirs = .5*(dirs+dirs.swapaxes(-2, -1))
    expected = sol._B_dot_x(dirs)
    for vector, exact in zip(dirs, expected):
        # Advance the warm start in a different direction. The old tape
        # must still differentiate the charge at the original density.
        m.moist.energy(m.value(dm+.003*vector))
        hv, = torch.autograd.grad(field, d, grad_outputs=m.value(vector), retain_graph=True)
        np.testing.assert_allclose(mf._numpy(hv), exact, rtol=1.e-10, atol=1.e-12)

        def potential(h):
            x = m.value(dm+h*vector).requires_grad_()
            return mf._numpy(torch.autograd.grad(m.moist.energy(x), x)[0])

        h = 1.e-4
        a, b, f, g = [potential(i*h) for i in (-2, -1, 1, 2)]
        np.testing.assert_allclose((a-8*b+8*f-g)/(12*h), exact, atol=1.e-8, rtol=1.e-8)
    assert not m.moist.interface.q.requires_grad


@pytest.mark.parametrize('key', ['1/water', '2/custom', '2/mix', '1/iswig', '2/gaussian'])
def test_slic_response(gfn, key):
    verify_response(gfn, key, 'cpu')


def verify_spin(gfn, temp, device):
    require_data()
    mol = ref.ref.pv.molecule(ref.ref.pv.SYSTEMS['oh'])
    options = dict(slic=moist.SLIC_WATER)
    kw = dict(model='moist-slic', solvent='water', spin_polarized=True, device=device,
              temperature=temp, moist_options=options)
    a = gfn(mol, 2, resolve_degeneracy=False, **kw).run()
    b = gfn(mol, 2, **kw).run()
    assert b.stability().stable
    if temp == 1500:
        assert a.stability().stable and b.initial_energy is None
        assert abs(a.e_tot-b.e_tot) < 1.e-12
        return
    assert a.stability().eigenvalues[0] < -.01
    assert abs(b.initial_energy-a.e_tot) < 1.e-11
    assert a.e_tot-b.e_tot > 1.e-6
    if temp == 300:
        assert .979 < b.mo_occ[1, 2] < .981
    else:
        assert .61 < b.mo_occ[1, 2] < .62


@pytest.mark.parametrize('temp', [300, 600, 1500])
def test_slic_spin(gfn, temp):
    verify_spin(gfn, temp, 'cpu')


def test_charged_static_derivative(gfn):
    mol = ref.ref.pv.molecule(ref.ref.pv.SYSTEMS['formate'])
    kw = dict(slic=moist.SLIC_WATER, point_potential=False, cavity='CFC-DROP')
    opts = dict(backend='native', model='moist-slic', solvent=78.355, grad=True)
    sol = xtb.solvation(mol, 1, moist_options=kw, **opts)
    shift = xtb.solvation(mol, 1, moist_options=dict(kw, phi_static=.01), **opts)
    assert abs(shift.energy-sol.energy+.01) < 1.e-11
    np.testing.assert_allclose(sol.gradient, shift.gradient, rtol=0., atol=1.e-11)
    np.testing.assert_allclose(sol.solution.charges, shift.solution.charges, rtol=0., atol=1.e-11)


def test_failure_and_restart(gfn):
    mol = ref.ref.pv.molecule(ref.ref.pv.SYSTEMS['formate'])
    kw = dict(model='moist-slic', solvent='water')
    for options in ({}, {'slic': {'alpha': .5, 'beta': -17.1}},
                    {'slic': dict(alpha=.6, beta=-17.1, gamma=0.)},
                    {'slic': moist.SLIC_WATER, 'newton_tol': 1.}):
        with pytest.raises(ValueError):
            gfn(mol, 2, moist_options=options, **kw)
    settings = dict(slic=moist.SLIC_WATER, newton_maxiter=1, newton_tol=1.e-13)
    mf = gfn(mol, 2, moist_options=settings, **kw)
    with pytest.raises(RuntimeError, match='SLIC Newton did not converge'):
        mf.run()
    assert not mf.converged
    mf.moist_options['newton_maxiter'] = 50
    mf.run()
    assert mf.converged
    mu = mf.with_solvent.slic['mu']
    mf.with_solvent.slic['mu'] += .01
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
    mf.with_solvent.slic['mu'] = mu
    mf.moist_options['slic']['gamma'] = -.55
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
