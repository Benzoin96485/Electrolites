"""Stationary integral derivatives with fixed or relaxed CAS vectors."""
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, fci

from benchmarks.fic_mrci_response import Comparison
from benchmarks.fic_nevpt_eri import operator
from benchmarks.fic_nevpt_field import H2O, reference
from electrolites import fic_nevpt_relax as det
from electrolites.fic_mrci import fic_mrci


def _check(c, method, backend='cpu'):
    r = c.solve(method, backend)
    mc = c.mc
    n = mc.mol.nelectron
    for source in ('fixed', 'casci'):
        p = r.properties(source)
        d = p.make_rdm1()
        g = p.eri_density()
        assert_allclose(g, g.swapaxes(0, 1), atol=1.e-13, rtol=0.)
        assert_allclose(g, g.transpose(2, 3, 0, 1), atol=1.e-13, rtol=0.)
        assert_allclose(np.einsum('pqrr->pq', g), (n-1)*d, atol=1.e-10, rtol=0.)
        assert abs(d.trace()-n) < 1.e-9
        if source == 'fixed':
            assert p.casci_gap is p.ci_multiplier is None
            assert_allclose(d, r.make_rdm1(), atol=1.e-10, rtol=0.)
        else:
            assert p.casci_gap > 1.e-7 and p.metric_margin > 1.e-10
            assert np.linalg.norm(p.ci_multiplier) > 1.e-5
        h = p.one_body(c.h, ao_repr=True)
        v = p.two_body(c.g, ao_repr=True)
        assert abs(h+v-r.e_tot+mc.energy_nuc()) < 1.e-9
        if c.fit is not None:
            db, dv = p.fitting_derivatives()
            assert db.shape == c.b.shape and dv.shape == c.v.shape
            assert abs(np.sum(db*c.b)-2*v) < 1.e-9
            assert abs(np.sum(dv*c.v)+v) < 1.e-9
            assert p.df_info['auxiliary_rank'] == c.rank
        else:
            assert p.df_info is None
        for kind, op, step in c.directions():
            _, err = c.check(source, {method: p}, kind, op, step)
            assert abs(err[-1, 0]) < 1.e-8, (source, kind, err)
    return p


@pytest.mark.parametrize('case, fitted, method', [
    ('beh2', False, 'mrci'),
    ('beh2-casscf', False, 'ddci3'),
    ('ch2', True, 'cepa0'),
    ('nh2', False, 'acpf'),
    ('water', True, 'aqcc'),
])
def test_fields(case, fitted, method):
    _check(Comparison.example(case, fitted), method)


def test_truncated_metric(monkeypatch):
    monkeypatch.setattr(df.incore, 'cholesky_eri',
                        partial(df.incore.cholesky_eri, decompose_j2c='eig', lindep=.005))
    c = Comparison.example('beh2', True)
    assert c.rank == len(c.v)-1
    _check(c, 'ddci3')


def test_discarded_metric_direction(monkeypatch):
    c = Comparison(reference(H2O, 4, 4), nfrozen=2, thresh=1.e-4)
    r = c.solve('mrci')
    assert r.dimension == 25
    p = r.properties('casci')
    kind, op, step = next(c.directions())
    _, err = c.check('casci', {'mrci': p}, kind, op, step/2.)
    assert abs(err[-1, 0]) < 1.e-8
    original = det._Metric.stationary_gradient

    def omit_projector(self, residual):
        self.removed = self.removed[:, :0]
        return original(self, residual)

    monkeypatch.setattr(det._Metric, 'stationary_gradient', omit_projector)
    incomplete = r.properties('casci')
    correction = p.one_body(op, ao_repr=True)-incomplete.one_body(op, ao_repr=True)
    print('water metric correction', correction, 'slope error', err[-1, 0])
    assert abs(correction) > 1.e-7


def test_full_cas_and_guards():
    mc = reference('H 0 0 0; H 0 0 .74')
    r = fic_mrci(mc)
    p = r.properties('casci')
    assert r.dimension == 0 and np.isinf(p.metric_margin)
    direct = fci.direct_spin1.make_rdm12(mc.ci, 2, mc.nelecas)[1]
    op = operator(mc)
    mo = np.einsum('ip,jq,kr,ls,ijkl->pqrs', *(r.mo_coeff,)*4, op)
    assert_allclose(p.two_body(mo), .5*np.sum(direct*mo), atol=1.e-12)
    assert_allclose(p.two_body(np.stack((op, 2*op)), ao_repr=True),
                    np.array([1., 2.])*p.two_body(mo), atol=1.e-12)
    assert_allclose(p.dipole(), 0., atol=1.e-10)
    for k in ('gap_tol', 'metric_tol', 'max_memory'):
        with pytest.raises(ValueError, match=k):
            r.properties(**{k: np.nan})
    with pytest.raises(ValueError, match='reference'):
        r.properties('unknown')
    with pytest.raises(ValueError, match='converge'):
        replace(r, converged=False).properties()
    with pytest.raises(MemoryError, match='correlated determinants'):
        r.properties(max_memory=1.e-6)
    with pytest.raises(ValueError, match='symmetric'):
        p.one_body(np.triu(np.ones((2, 2))))
    with pytest.raises(ValueError, match='eightfold'):
        p.two_body(np.arange(16).reshape((2,)*4))
    with pytest.raises(ValueError, match='density-fitted'):
        p.fitting_derivatives()
    with pytest.raises(ValueError, match='origin'):
        p.dipole((1., 2.))


def test_no_cas_complement_and_charge():
    mc = reference('He 0 0 0; H 0 0 .78', ncas=1, charge=1)
    p = fic_mrci(mc, conv_tol=1.e-9).properties('casci')
    assert np.isinf(p.casci_gap)
    shift = np.array([.3, -.7, 1.2])
    assert_allclose(p.dipole(shift)-p.dipole(), -shift, atol=1.e-11)


def test_gap_and_rank_guards():
    r = fic_mrci(reference(), conv_tol=1.e-9)
    with pytest.raises(ValueError, match='metric near rank cutoff'):
        r.properties('casci', metric_tol=2.e-6)
    with pytest.raises(ValueError, match='near-degenerate same-spin'):
        r.properties('casci', gap_tol=2.)
    fixed = r.properties(gap_tol=2., metric_tol=2.e-6)
    assert_allclose(r.make_rdm1(), fixed.make_rdm1(), atol=1.e-10)


@pytest.mark.parametrize('name, fit, method', [
    ('beh2', False, 'cepa0'),
    ('nh2', True, 'ddci3'),
    ('water', True, 'mrci'),
])
def test_gpu(name, fit, method):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    p = _check(Comparison.example(name, fit), method, backend='gpu')
    if fit:
        assert isinstance(p._ri.gamma, cp.ndarray)
