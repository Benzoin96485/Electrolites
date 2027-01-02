"""Canonical GFN beta from density, dipole and alpha derivatives."""
from itertools import permutations

import numpy as np
from pyscf import gto
import pytest

from benchmarks import gfn_qfield_orca as ref
from test_gfn import gfn, require_data, system
from test_gfn_qfield import make


@pytest.mark.parametrize('spectrum', [
    [-.27, -.15, -.15, -.15, .31, .78],
    [-.27, -.15, -.15+1.e-9, -.15+2.e-9, .31, .78],
    [-1., -.95, .45, .48, .49, .82],
])
def test_free_fermions(gfn, spectrum):
    """Directly rediagonalize a noninteracting system at fixed N=2."""
    import torch
    from electrolites.gfn import _fermi
    from electrolites.gfn_stability import _susceptibility
    from electrolites.gfn_hyper import _band
    e = np.array(spectrum)
    kt = .07
    f = _fermi(e, 2, kt)
    w = _susceptibility(e, f, kt)
    rng = np.random.default_rng(7088)
    a = rng.normal(size=(3, len(e), len(e)))
    v = .5*(a+a.transpose(0, 2, 1))

    def band(ops):
        return _band(torch.as_tensor(e), torch.as_tensor(f), torch.as_tensor(w), kt,
                     torch.as_tensor(ops), 2).numpy()

    beta = band(v)
    for p in permutations(range(3)):
        np.testing.assert_allclose(beta.transpose(p), beta, rtol=1.e-12, atol=1.e-12)
    shifts = np.array([.3, -2.1, .2])[:, None, None]*np.eye(len(e))
    np.testing.assert_allclose(band(v+shifts), beta, rtol=1.e-12, atol=1.e-12)

    def moment(direction):
        eps, c = np.linalg.eigh(np.diag(e)+np.einsum('x,xij->ij', direction, v))
        d = (c*_fermi(eps, 2, kt))@c.T
        return -np.einsum('xij,ij->x', v, d)

    base = moment(np.zeros(3))
    h = .0001
    for direction in [*np.eye(3), rng.normal(size=3)]:
        a, b, c, d = [moment(i*h*direction)-base for i in ref.OFFSETS]
        actual = (-a+16*b+16*c-d)/(12*h*h)
        expected = np.einsum('ijk,j,k->i', beta, direction, direction)
        np.testing.assert_allclose(actual, expected, rtol=1.e-7, atol=2.e-6)


def check_response(gfn, key, device):
    from electrolites.gfn_hyper import analyze
    run = make(gfn, key, device)
    field = ref.MIXED
    mf = run(field)
    interface = getattr(mf._model.moist, 'interface', None)
    if interface is not None:
        q, state = interface.q, interface.newton_info.copy()
    r = analyze(mf, block_size=2, tol=1.e-11)
    if interface is not None:
        assert q is interface.q and interface.newton_info == state
        assert interface.newton_info is mf.with_solvent.solver_info['gfn_newton']
    assert r.beta.shape == (3, 3, 3) and not r.freeze_solvent
    assert r.residuals.max() < 2.e-11 and r.lowest_curvature > 0.
    assert r.permutation_error < 5.e-9
    np.testing.assert_allclose(r.band+r.interaction, r.beta, rtol=0., atol=2.e-13)
    a = mf.electric_response(tol=1.e-11)
    np.testing.assert_allclose(a.polarizability, r.polarizability, rtol=0., atol=1.e-10)
    # Independent first derivative of alpha and second derivative of mu.
    direction = np.array([.31, -.26, .52])
    h = .00012
    delta = np.r_[direction, np.zeros(6)]
    points = [run(field+k*h*delta, dm=mf.make_rdm1()) for k in ref.OFFSETS]
    a, b, c, d = [p.electric_response(tol=1.e-11).polarizability for p in points]
    da = (a-8*b+8*c-d)/(12*h)
    np.testing.assert_allclose(da, r.beta@direction, rtol=1.e-7, atol=3.e-6)
    a, b, c, d = [p.dipole()-mf.dipole() for p in points]
    d2mu = (-a+16*b+16*c-d)/(12*h*h)
    np.testing.assert_allclose(d2mu, r.beta@direction@direction, rtol=1.e-6, atol=2.e-5)


@pytest.mark.parametrize('key', ['gfn1', 'gfn2', 'hot', 'alpb1', 'nonlinear', 'cation',
                                 'anion', 'sp1', 'sp2', 'spin', 'cosmo'])
def test_mixed_field(gfn, key):
    check_response(gfn, key, 'cpu')


def test_frozen_slic(gfn, monkeypatch):
    """Use an explicitly fixed SLIC potential but keep GOSTSHYP active."""
    import torch
    from electrolites._gfn_moist import Polarization
    run = make(gfn, 'nonlinear', 'cpu')
    mf = run(ref.MIXED)
    beta = mf.hyperpolarizability(freeze_solvent=True)
    assert abs(beta-mf.hyperpolarizability()).max() > .01
    point = mf._dm.detach().clone().requires_grad_()
    value = mf._model.moist.energy(point)
    potential, = torch.autograd.grad(value, point)

    def linear(self, dm):
        return value.detach()+((dm-point.detach())*potential).sum()

    monkeypatch.setattr(Polarization, 'energy', linear)
    other = run(ref.MIXED)
    np.testing.assert_allclose(other.make_rdm1(), mf.make_rdm1(), rtol=0., atol=2.e-11)
    np.testing.assert_allclose(other.hyperpolarizability(), beta, rtol=0., atol=2.e-8)


def test_covariance(gfn):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([.2, -.6, .72]).as_matrix()
    v = np.array([.001, -.0004, .002])
    opts = dict(temperature=12000., conv_tol=1.e-13)
    a = gfn(system('water'), 2, field=v, **opts).run()
    b = gfn(system('water', rotation=rot, translation=[1.2, -.51, .6]), 2,
            field=v@rot, field_origin=[-.4, -.14, .72], **opts).run()
    beta = a.hyperpolarizability()
    expected = np.einsum('ijk,ip,jq,kr->pqr', beta, rot, rot, rot)
    np.testing.assert_allclose(b.hyperpolarizability(), expected, rtol=0., atol=3.e-9)
    np.testing.assert_allclose(a.hyperpolarizability(method='iterative', block_size=1),
                               beta, rtol=0., atol=3.e-9)


def test_limits(gfn):
    ion = gto.M(atom='Na 0 0 0', charge=1, verbose=0)
    mf = gfn(ion)
    with pytest.raises(RuntimeError, match='converged'):
        mf.hyperpolarizability()
    mf.run()
    assert not mf.hyperpolarizability().any()
    for bad in (dict(block_size=0), dict(block_size=True), dict(freeze_solvent=1),
                dict(method='guess'), dict(cutoff=0.), dict(threshold=-1.)):
        with pytest.raises(ValueError):
            mf.hyperpolarizability(**bad)
    require_data()
    oh = gfn(system('oh'), 2, spin_polarized=True, temperature=1500.).run()
    assert oh.electric_response().d_fod is None
    assert np.isfinite(oh.hyperpolarizability()).all()
    saddle = gfn(system('oh'), 2, spin_polarized=True, resolve_degeneracy=False).run()
    with pytest.raises(RuntimeError, match='stable regular branch'):
        saddle.hyperpolarizability()


def test_explicit_joint_cubic(gfn):
    """Check the AD third derivative via the independent AO surface adjoints."""
    from electrolites import gfn_hyper, moist_electric
    mf = make(gfn, 'nonlinear', 'cpu')(ref.MIXED)
    r = gfn_hyper.analyze(mf)
    dm = mf.make_rdm1()
    first = mf.electric_response(tol=1.e-10).d_density.sum(1)
    orbital = -np.einsum('xij,ij->xi', first, mf.get_ovlp())
    dq = np.stack([np.bincount(mf.basis.ao_atom, row) for row in orbital])
    gam3 = mf._numpy(mf._model.gam3)
    charge = 2*np.einsum('a,ia,ja,ka->ijk', gam3, dq, dq, dq)
    solvent = mf.with_solvent
    interface = moist_electric._interface(solvent)
    slic = moist_electric._slic_cubic(solvent, interface, first)
    load = moist_electric._pressure_cubic(mf.with_pressure, dm, first)
    for term in (charge, slic, load):
        assert abs(term).max() > 1.e-8
    np.testing.assert_allclose(r.interaction, -charge-slic-load, rtol=1.e-8, atol=1.e-9)


def test_thermal_metal(gfn):
    """An independent alpha derivative avoids the noise of a third energy difference."""
    from electrolites.gfn_hyper import analyze
    run = make(gfn, 'metal', 'cpu')
    mf = run(np.zeros(9))
    r = analyze(mf, tol=3.e-12)
    h = .00008
    direction = np.array([.32, -.26, .41])
    a, b, c, d = [run(k*h*np.r_[direction, np.zeros(6)], dm=mf.make_rdm1())
                  .electric_response(tol=3.e-12).polarizability for k in ref.OFFSETS]
    derivative = (a-8*b+8*c-d)/(12*h)
    np.testing.assert_allclose(derivative, r.beta@direction, atol=8.e-5, rtol=0.)
