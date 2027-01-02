"""RI-CASPT2-K physical and auxiliary integral derivatives."""
from copy import copy
from functools import partial

import numpy as np
import pytest
from pyscf import df, gto, mcscf, scf

from benchmarks.caspt2k_response import solve
from benchmarks.caspt2k_ri import CASES, Control, four_index, molecule
from benchmarks.fic_nevpt_relax import canonical


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name', list(CASES))
def test_fitted_derivatives(name):
    c = Control(molecule(name), *CASES[name])
    p, info = c.p, c.p.df_info
    assert info['auxiliary_size'] == info['auxiliary_rank'] == len(c.v)
    for key in ('df_integral_residual', 'pt_integral_residual', 'df_contraction_residual'):
        assert info[key] < 1.e-9
    db, dv = p.fitting_derivatives()
    assert db.shape == c.b.shape and dv.shape == c.v.shape
    assert np.max(abs(db-db.transpose(0, 2, 1))) < 1.e-10
    assert np.max(abs(dv-dv.T)) < 1.e-10
    # Scaling B and V separately gives twice and minus the two-body slope.
    two = p.two_body(four_index(c.b, c.v, c.rank), ao_repr=True)
    assert abs(np.sum(db*c.b)-2.*two) < 1.e-9
    assert abs(np.sum(dv*c.v)+two) < 1.e-9
    # Change auxiliary basis by an arbitrary infinitesimal congruence.
    u = np.random.default_rng(73).normal(size=c.v.shape)
    b = c.b.reshape(len(u), -1)
    assert abs(np.vdot(db, u @ b)+np.sum(dv*(u @ c.v+c.v @ u.T))) < 1.e-9
    if c.name == 'casci':
        np.testing.assert_allclose(p.make_rdm1(), c.pt.casci_properties().make_rdm1(),
                                   atol=1.e-10, rtol=0.)
        with pytest.raises(ValueError, match='orbital response'):
            p.fitting_gradient_components()
    else:
        fit = p.fitting_gradient_components()
        assert set(fit) == {'primary', 'auxiliary', 'metric'}
        p.fitting_gradient_components()['primary'].fill(0.)
        total = p.nuclear_gradient(components=True)
        np.testing.assert_allclose(total['two_body'], sum(fit.values()), atol=1.e-11, rtol=0.)
        grad = total['total']
        assert np.max(abs(grad.sum(0))) < 1.e-9
        assert np.max(abs(np.cross(c.mc.mol.atom_coords(), grad).sum(0))) < 1.e-9
    for kind, direction, step in c.directions():
        if name in ('beh2', 'ch2') or kind == 'geometry':
            _, err, overlap = c.check(kind, direction, step)
            assert abs(err[-1]) < 5.e-9 and overlap > .99


def test_truncated_coulomb_metric(monkeypatch):
    # Force a known rank cut in the *input* integrals of both energy solves.
    # The response is given only the resulting rank and the actual fit.
    monkeypatch.setattr(df.incore, 'cholesky_eri',
                        partial(df.incore.cholesky_eri, decompose_j2c='eig', lindep=.005))
    c = Control(molecule('beh2'), *CASES['beh2'])
    assert c.rank == len(c.v)-1
    _, u = np.linalg.eigh(c.v)
    # The perturbation has no retained-retained block. Its derivative
    # comes entirely from motion of the retained metric eigenspace.
    dv = np.outer(u[:, 0], u[:, 1])
    value, err, _ = c.check('metric_field', dv+dv.T, .0004)
    assert abs(err[-1]) < 5.e-9
    assert abs(value) > 1.e-4
    direction = np.random.default_rng(518).normal(size=(c.mc.mol.natm, 3))
    _, err, _ = c.check('geometry', direction/np.linalg.norm(direction), .002)
    assert abs(err[-1]) < 5.e-9


def test_full_cas():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
    mc = mcscf.CASSCF(mf, 2, 2).run()
    p = solve(mc, active_basis='natural').integral_derivatives('casscf')
    np.testing.assert_allclose(p.nuclear_gradient(), mc.nuc_grad_method().kernel(),
                               atol=1.e-9, rtol=0.)


def test_mismatched_references():
    mc = molecule('beh2')
    pt = solve(mc, **CASES['beh2'][1])
    p = pt.integral_derivatives('rhf')
    original = mc._scf.with_df
    mc._scf.with_df = copy(original)
    with pytest.raises(ValueError, match='same density fit'):
        pt.integral_derivatives('rhf')
    with pytest.raises(ValueError, match='same density fit'):
        p.nuclear_gradient()
    mc._scf.with_df = original
    mc._scf.only_dfj = True
    with pytest.raises(NotImplementedError, match='exchange'):
        pt.integral_derivatives('rhf')
    mc._scf.only_dfj = False
    mc.with_df._cderi = 1.01*original._cderi
    with pytest.raises(ValueError, match='stored DF integrals'):
        pt.integral_derivatives('rhf')
    exact = solve(canonical(), active_basis='natural').integral_derivatives('rhf')
    assert exact.df_info is None
    with pytest.raises(ValueError, match='density-fitted'):
        exact.fitting_derivatives()
    with pytest.raises(ValueError, match='density-fitted'):
        exact.fitting_gradient_components()


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name', ['ch2', 'beh2-casscf', 'water', 'nh2'])
def test_gpu(name):
    mc = molecule(name)
    ref, options = CASES[name]
    a, b = [solve(mc, backend, **options).integral_derivatives(ref)
            for backend in ('cpu', 'gpu')]
    for left, right in zip(a.fitting_derivatives(), b.fitting_derivatives()):
        np.testing.assert_allclose(left, right, atol=1.e-8, rtol=0.)
    if ref != 'casci':
        x, y = a.fitting_gradient_components(), b.fitting_gradient_components()
        for key in x:
            np.testing.assert_allclose(x[key], y[key], atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(a.nuclear_gradient(), b.nuclear_gradient(),
                                   atol=1.e-8, rtol=0.)
