"""Spin-adapted multistate field operators in two and three shells."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import ailft_multishell as bench
from electrolites import ailft, ailft_multistate as am, ailft_three as three

SP, SD, SPD = ('1s', '2p'), ('1s', '3d'), ('1s', '2p', '3d')


@pytest.mark.parametrize('labels', [SP, SD, SPD])
def test_no_external(labels):
    mf, r = bench.system(labels, ext=False)
    q = am.multistate(mf, r, model='dcd-cas2', fixed=r.casci.fixed)
    assert q.diagonal is None
    assert q.fit.fixed == r.casci.fixed
    for s, e in r.casci.energies.items():
        assert_allclose(e, q.fit.energies[s], atol=3.e-12, rtol=0.)
        assert_allclose(q.heff[s], np.diag(q.e_cas[s]), atol=3.e-12, rtol=0.)
    assert_allclose(q.fit.v, r.casci.v, atol=1.e-11, rtol=0.)
    for k in q.fit.slater:
        assert_allclose(q.fit.slater[k], r.casci.slater[k], atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('labels,model,fit', [
    (SP, 'qd-nevpt2', False), (SP, 'qd-nevpt2', True),
    (SD, 'dcd-cas2', False), (SPD, 'dcd-cas2', True)])
def test_direct_fit(labels, model, fit):
    q, de, off, errors = bench.check_shells(labels, model, fitted=fit)
    assert q.fit.rank == q.fit.nparameter
    assert de < 1.e-10 and max(errors) < 1.e-10 and off > 1.e-5
    assert set(q.fit.fixed) == {'F0'+label[-1]*2 for label in labels}
    if q.diagonal:
        for spin, h in q.heff.items():
            assert_allclose(q.diagonal.energies[spin], np.sort(np.diag(h))-(
                q.energies[spin][0]-q.fit.energies[spin][0]), rtol=0., atol=1.e-11)
        assert abs(q.fit.v-q.diagonal.v).max() > 1.e-6


@pytest.mark.parametrize('model', am.MODELS)
def test_permutations_and_signs(model):
    mf, r = bench.system(fitted=True, x2c=True)
    q = am.multistate(mf, r, model=model)
    n = len(r.h1)
    roots = {}
    for spin, c in q.vectors.items():
        u = ailft._spin_basis(n, ailft._strings(n, 2, spin))
        roots[spin] = u @ c[:, ::-1] * (-1.)**np.arange(len(c))
    p = am.multistate(mf, r, roots=roots, model=model)
    for spin, h in q.hamiltonian.items():
        assert_allclose(p.hamiltonian[spin], h, atol=2.e-10, rtol=0.)
    assert_allclose(p.fit.v, q.fit.v, atol=2.e-10, rtol=0.)


def test_rank_deficiency():
    mf, r = bench.system(SPD, spins=(1.,), energies=False)
    q = am.multistate(mf, r, model='dcd-cas2', fixed=())
    assert q.fit.undetermined and q.fit.rank < q.fit.nparameter
    assert q.fit.nullspace.shape[0] == q.fit.nparameter-q.fit.rank
    assert np.isfinite(q.fit.matrix_rms)
    assert_allclose(q.fit.energies[1.]+r.ecore, q.energies[1.], rtol=0., atol=1.e-11)


def test_guards():
    mf, r = bench.system()
    with pytest.raises(ValueError, match='determinants'):
        am.multistate(mf, r, dense_limit=15)
    with pytest.raises(ValueError, match='positive'):
        am.multistate(mf, r, dense_limit=True)
    with pytest.raises(ValueError, match='electron count'):
        am.multistate(mf, replace(r, casci=replace(r.casci, nelec=4)))
    for limits in ({'1s': (0, 1)}, [{'1s': (0, 0)}, {'1s': (1, 2)}]):
        mf, r = bench.system(limits=limits)
        with pytest.raises(ValueError, match='complete CAS'):
            am.multistate(mf, r)
    mf, r = bench.system(SPD, limits={'2p': (0, 1)})
    with pytest.raises(ValueError, match='complete CAS'):
        am.multistate(mf, r)
    for z in ({0.: []}, {2.: [np.eye(1)]}, {0.: [np.eye(2)]}, {0.: [np.triu(np.ones((81, 81)))]}):
        with pytest.raises(ValueError, match='correction'):
            three.fit(r.h1, r.h2, 2, corrections=z)


def test_gpu():
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    q, de, off, errors = bench.check_shells(SP, 'qd-nevpt2', backend='gpu', fitted=True, contraction='fic')
    assert de < 1.e-10 and max(errors) < 1.e-10 and off > 1.e-5
    mf, r = bench.system(SP, fitted=True)
    p = am.multistate(mf, r, contraction='fic')
    assert_allclose(p.fit.v, q.fit.v, atol=1.e-8, rtol=0.)
