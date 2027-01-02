"""Order-resolved RI-FIC-NEVPT energies, integral derivatives and gradients."""
from copy import copy
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto, mcscf, scf

from benchmarks.caspt2k_ri import four_index, molecule
from benchmarks.fic_nevpt_relax import canonical
from benchmarks.fic_nevpt_ri import CASES, Control
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_nevpt import fic_nevpt
from electrolites.fic_nevpt2_gpu import FICNEVPT2


@pytest.mark.parametrize('name', list(CASES))
def test_order_series(name):
    mc = molecule(name)
    ref, options = CASES[name]
    c = Control(mc, ref, options)
    r, p = c.result, c.p
    assert abs(c.error).max() < 1.e-10
    assert abs(r.e_ref-np.atleast_1d(mc.e_tot)[options.get('root', 0)]) < 1.e-10
    second = FICNEVPT2(mc, root=options.get('root', 0), nfrozen=r.nfrozen, backend='cpu')
    assert abs(r.energies[2]-second.kernel()) < 1.e-9
    assert p.df_info['auxiliary_size'] == p.df_info['auxiliary_rank'] == len(c.v)
    assert p.df_info['df_contraction_residual'] < 1.e-10
    db, dv = p.fitting_derivatives(by_order=True)
    assert db.shape == (r.order+1,)+c.b.shape and dv.shape == (r.order+1,)+c.v.shape
    for a, t in zip((db, dv), p.fitting_derivatives()):
        assert_allclose(a[1], 0., atol=1.e-12)
        assert_allclose(a.sum(0), t, atol=1.e-11, rtol=0.)
    # Scaling h and the effective g must reproduce every electronic term.
    h = p.one_body(mc.get_hcore(), ao_repr=True, by_order=True)
    g = p.two_body(four_index(c.b, c.v, c.rank), ao_repr=True, by_order=True)
    assert_allclose(h+g, np.r_[r.e_ref-mc.energy_nuc(), r.energies[1:]], atol=1.e-9, rtol=0.)
    assert_allclose(np.einsum('kpij,pij->k', db, c.b), 2*g, atol=1.e-9, rtol=0.)
    assert_allclose(np.einsum('kpq,pq->k', dv, c.v), -g, atol=1.e-9, rtol=0.)
    if ref == 'casci':
        with pytest.raises(ValueError, match='orbital response'):
            p.fitting_gradient_components()
    else:
        full = p.nuclear_gradient(components=True, by_order=True)
        fit = p.fitting_gradient_components(by_order=True)
        assert_allclose(full['two_body'], sum(fit.values()), atol=1.e-10, rtol=0.)
        grad = full['total']
        assert_allclose(grad[1], 0., atol=1.e-12)
        assert_allclose(grad.sum(0), p.nuclear_gradient(), atol=1.e-10, rtol=0.)
        assert_allclose(grad.sum(1), 0., atol=1.e-9)
        assert_allclose(np.cross(mc.mol.atom_coords(), grad).sum(1), 0., atol=1.e-9)
        for key, value in p.fitting_gradient_components().items():
            assert_allclose(fit[key].sum(0), value, atol=1.e-11, rtol=0.)
    for kind, direction, step in c.directions():
        if name in ('ch2', 'beh2') or kind == 'geometry':
            _, err, overlap = c.check(kind, direction, step)
            assert abs(err[-1]).max() < 5.e-9 and overlap > .99


def test_truncated_metric(monkeypatch):
    monkeypatch.setattr(df.incore, 'cholesky_eri',
                        partial(df.incore.cholesky_eri, decompose_j2c='eig', lindep=.005))
    c = Control(molecule('beh2'), *CASES['beh2'])
    assert c.rank == len(c.v)-1
    _, u = np.linalg.eigh(c.v)
    dv = np.outer(u[:, 0], u[:, 1])
    value, err, _ = c.check('metric_field', dv+dv.T, .0004)
    assert abs(value[2:]).max() > 1.e-7
    assert abs(err[-1]).max() < 5.e-9
    grad = np.random.default_rng(518).normal(size=(3, 3))
    _, err, _ = c.check('geometry', grad/np.linalg.norm(grad), .002)
    assert abs(err[-1]).max() < 5.e-9


def test_full_cas_fitted_limit():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASSCF(scf.RHF(mol).density_fit(auxbasis='weigend').run(), 2, 2).run()
    r = fic_nevpt(mc, 7, density_fit=mc.with_df)
    p = r.properties().relaxed('casscf', mc=mc)
    g = p.nuclear_gradient(by_order=True)
    assert_allclose(g[0], mc.nuc_grad_method().kernel(), atol=1.e-9, rtol=0.)
    assert_allclose(g[1:], 0., atol=1.e-12)


def test_fit_guards():
    mc = molecule('beh2')
    for fn in (fic_mrci, fic_nevpt):
        with pytest.raises(ValueError, match='density-fitted'):
            fn(mc)
    with pytest.raises(ValueError, match='density_fit=mc.with_df'):
        fic_nevpt(mc, density_fit=copy(mc.with_df))
    r = fic_nevpt(mc, 4, density_fit=mc.with_df)
    with pytest.raises(MemoryError, match='max_memory'):
        r.properties().relaxed(max_memory=.1).fitting_derivatives()
    p = r.properties().relaxed('rhf', mc=mc)
    p.nuclear_gradient()
    mc._scf.with_df = copy(mc.with_df)
    with pytest.raises(ValueError, match='same density fit'):
        p.nuclear_gradient()
    mc.with_df.auxmol = None
    with pytest.raises(ValueError, match='auxiliary basis changed'):
        r.properties().relaxed().fitting_derivatives()
    exact = fic_nevpt(canonical(), 3).properties().relaxed()
    assert exact.df_info is None
    with pytest.raises(ValueError, match='density-fitted'):
        exact.fitting_derivatives()


@pytest.mark.parametrize('name', ['ch2', 'beh2', 'beh2-casscf', 'nh2'])
def test_gpu(name):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    ref, options = CASES[name]
    mc = molecule(name)
    results = [fic_nevpt(mc, backend=backend, density_fit=mc.with_df, **options)
               for backend in ('cpu', 'gpu')]
    assert_allclose(results[0].energies, results[1].energies, atol=1.e-10, rtol=0.)
    a, b = [r.properties().relaxed(ref, mc=None if ref == 'casci' else mc) for r in results]
    for x, y in zip(a.fitting_derivatives(by_order=True), b.fitting_derivatives(by_order=True)):
        assert_allclose(x, y, atol=1.e-8, rtol=0.)
    if ref != 'casci':
        assert_allclose(a.nuclear_gradient(by_order=True), b.nuclear_gradient(by_order=True),
                        atol=1.e-8, rtol=0.)
