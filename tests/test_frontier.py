"""Native frontier labels, invariant subspaces and independent AO traces."""
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from scipy.linalg import sqrtm

from benchmarks import frontier_orca as bench
from electrolites import frontier


@pytest.fixture(scope='module')
def data():
    d = json.loads(bench.DATA.read_text())
    assert set(d) == {t for t, *_ in bench.cases()}
    return d


@pytest.mark.parametrize('tag,name,method,basis', [x[:4] for x in bench.cases()])
def test_reference(data, tag, name, method, basis):
    r = bench.run(name, method, basis, data[tag])
    assert abs(r['energy']) < 4.e-9
    if 'groups' in r:
        assert r['groups'] < 2.1e-6
    else:
        assert r['scf'] < 5.1e-7
    if name == 'no' and method == 'ROHF':
        assert r['integer_error'] > .05
        assert_allclose(r['integer_energy'], -.00183037872, atol=1.e-9)


def _system(cart=False, spin=1):
    return gto.M(atom='N 0 0 0; H .81 0 .59; H -.81 0 .59',
                 basis='def2-tzvp', spin=spin, cart=cart, verbose=0)


def _coeff(m, n):
    rng = np.random.default_rng(414)
    x = rng.normal(size=(m.nao, n))+1j*rng.normal(size=(m.nao, n))
    return np.linalg.solve(np.linalg.cholesky(m.intor('int1e_ovlp')).T, np.linalg.qr(x)[0])


@pytest.mark.parametrize('cart', [True, False])
def test_independent_ao_and_shell_traces(cart):
    m = _system(cart)
    c = _coeff(m, 6)
    r = frontier.project(m, c)
    s = m.intor('int1e_ovlp')
    root = sqrtm(s)
    loc = m.ao_loc_nr()
    out = np.zeros((2, 6, 3, 4))
    for k, v in enumerate(c.T):
        d = np.outer(v, v.conj())
        pop = np.stack((np.diag((d @ s+s @ d)*.5), np.diag(root @ d @ root)))
        for j, (a, b) in enumerate(zip(loc[:-1], loc[1:])):
            out[:, k, m.bas_atom(j), m.bas_angular(j)] += pop[:, a:b].real.sum(axis=1)
    assert_allclose(r.mulliken_l, out[0], atol=2.e-13, rtol=0)
    # The Cartesian overlap has condition number 3.31e4. The two matrix
    # square roots differ by 1.5e-14 before applying the MO coefficients.
    lowdin_atol = 1.e-12 if cart else 2.e-13
    assert_allclose(r.lowdin_l, out[1], atol=lowdin_atol, rtol=0)
    assert_allclose(r.mulliken.sum(axis=1), 1., atol=1.e-13, rtol=0)
    assert_allclose(r.lowdin.sum(axis=1), 1., atol=lowdin_atol, rtol=0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_rohf_frontier(sign):
    m = _system(spin=sign)
    c = _coeff(m, 8)
    eps = [-15, -1, -.65, -.46, -.50, .2, .3, .4]
    occ = [2, 2, 2, 2, 1, 0, 0, 0]
    state = SimpleNamespace(mol=m, converged=True, mo_coeff=c, mo_occ=occ, mo_energy=eps)
    a = frontier.kernel(state)
    r = a.channels['restricted']
    assert r.homo.indices.tolist() == [3] and r.lumo.indices.tolist() == [4]
    assert a.somo.indices.tolist() == [4] and a.fractional is None
    b = frontier.kernel(state, convention='spin')
    for spin in ('alpha', 'beta'):
        pair = b.channels[spin]
        assert pair.homo.indices.tolist() == [3]
        assert pair.lumo.indices.tolist() == [5 if (spin == 'alpha') == (sign == 1) else 4]
    perm = np.array([2, 6, 4, 0, 7, 1, 3, 5])
    cc = c[:, perm]
    f = np.array(occ)[perm]
    with pytest.raises(ValueError, match='occupied columns first'):
        frontier.analyze(m, cc, f)
    p = frontier.analyze(m, cc, f, np.array(eps)[perm], convention='spin')
    for spin in p.channels:
        assert_allclose(p.channels[spin].homo.mulliken_l, b.channels[spin].homo.mulliken_l)
        assert_allclose(p.channels[spin].lumo.lowdin_l, b.channels[spin].lumo.lowdin_l)


def test_no_spurious_index_and_fractional_configuration():
    m = gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)
    r = frontier.analyze(m, (np.eye(1), np.eye(1)), ([1], [0]))
    assert r.channels['alpha'].lumo is r.channels['beta'].homo is None
    assert r.channels['alpha'].homo.indices.tolist() == [0]
    assert r.channels['beta'].lumo.indices.tolist() == [0]
    assert frontier.analyze(m, np.eye(1), [1]).channels['restricted'].homo is None
    m = _system()
    c = _coeff(m, 7)
    f = [2, 2, 2, 2, .5, .5, 0]
    e = [-5., -2., -.8, -.8, -.5, -.50000001, .13]
    r = frontier.analyze(m, c, f, e, degeneracy=1.e-6)
    assert r.somo is None and r.fractional.indices.tolist() == [4, 5]
    assert r.channels['restricted'].lumo.indices.tolist() == [4, 5]
    with pytest.raises(ValueError, match='integer'):
        frontier.analyze(m, c, f, e, convention='spin')


def test_subspace_invariance_and_distinct_occupations():
    m = _system()
    c = _coeff(m, 8)
    occ = ([1]*5+[0]*3, [1]*4+[0]*4)
    e = ([-6, -2, 0, 0, 0, 0, 0, 2], [-5, -2, 0, 0, 0, 0, 0, 0])
    ca, cb = c.copy(), c.copy()
    rng = np.random.default_rng(29)
    for a, x in ((ca, slice(2, 5)), (ca, slice(5, 7)), (cb, slice(2, 4)), (cb, slice(4, 8))):
        k = x.stop-x.start
        a[:, x] = a[:, x] @ np.linalg.qr(rng.normal(size=(k, k))+1j*rng.normal(size=(k, k)))[0]
    before = frontier.analyze(m, (c, c), occ, e, degeneracy=0.)
    after = frontier.analyze(m, (ca, cb), occ, e, degeneracy=0.)
    for key, count in (('alpha', (3, 2)), ('beta', (2, 4))):
        for side, n in zip(('homo', 'lumo'), count):
            a, b = (getattr(obj.channels[key], side) for obj in (before, after))
            assert len(a.indices) == n and abs(a.lowdin-b.lowdin).max() > 1.e-3
            assert_allclose(a.summed(), b.summed(), atol=1.e-13, rtol=0)
            assert_allclose(np.sum(b.summed(), axis=1), float(n), atol=2.e-13, rtol=0)


@pytest.mark.parametrize('options', [dict(convention='unknown'), dict(convention='spin'),
                                     dict(degeneracy=.1), dict(degeneracy=-1., energy=[0.]*6),
                                     dict(degeneracy=np.inf), dict(energy=[np.nan]*6)])
def test_validation(options):
    m = _system()
    with pytest.raises(ValueError):
        frontier.analyze(m, _coeff(m, 6), [2]*4+[1, 0], **options)


def test_reject_bad_inputs():
    m = _system()
    c = _coeff(m, 6)
    with pytest.raises(ValueError, match='converge'):
        frontier.kernel(SimpleNamespace(converged=False))
    for bad in ([2]*3+[1]*3, [2]*4+[1.1, -.1], [2]*4+[np.nan, 0], [2]*5):
        with pytest.raises(ValueError):
            frontier.analyze(m, c, bad)
    for a in (c*2, c*np.nan, c[:-1], c[:, :0], np.repeat(c[:, :1], 2, axis=1)):
        with pytest.raises(ValueError):
            frontier.project(m, a)
    for s in (-np.eye(m.nao), np.ones((m.nao, 3)), np.tril(m.intor('int1e_ovlp'))):
        with pytest.raises(ValueError):
            frontier.project(m, c, overlap=s)


def test_inverted_spin_gap():
    m = _system()
    c = _coeff(m, 6)
    occ = [[1]*5+[0], [1]*4+[0, 0]]
    e = [[-8., -5., -4., -3., -2., 2.], [-8., -5., -4., -.248229, -.249358, .2]]
    for mode in ('orca', 'spin'):
        beta = frontier.analyze(m, (c, c), occ, e, convention=mode).channels['beta']
        assert beta.homo.indices.tolist() == [3]
        assert beta.lumo.indices.tolist() == [4]
