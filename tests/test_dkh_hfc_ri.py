"""RI-J and RI-JK DKH spin, explicit mixed and orbital hyperfine terms."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import dkh_hfc_grad as demo, dkh_hfc_ri as bench
from electrolites import dkh_hfc
from electrolites._dkh_hfc_ri import _factors


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('label', bench.CASES)
def test_reoptimize(only, label):
    r = bench.displacements(label, only)
    assert r['spin_crosscheck'] < 2.e-6 and r['residual'] < 1.e-8
    assert max(r['1'].values()) < 2.e-6


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc', ['hf', 'pbe0', 'camb3lyp'])
def test_complex_field(only, xc):
    row = bench.fields(xc, only)
    assert row['reciprocity'] < 1.e-7
    assert max(row['soc'][-1], row['nucorb'][-1]) < 1.e-6


@pytest.mark.parametrize('only', [False, True])
def test_cartesian(only):
    mf = demo.solve(fit=True, only_dfj=only, single=only)
    fit, cderi = mf.with_df, mf.with_df._cderi
    params = dict(atoms=[2, 0], conv_tol=1.e-11)
    value = dkh_hfc.analyze(mf, **params)
    rev = dkh_hfc.analyze(mf, response='nucorb', **params)
    assert_allclose(value['A_orb'], rev['A_orb'], atol=1.e-8, rtol=0.)
    modes = np.stack([demo.sc.ref.DIRECTION, -2.*demo.sc.ref.DIRECTION])
    g = dkh_hfc.gradients(mf, **params)
    v = dkh_hfc.gradients(mf, directions=modes, **params)
    for key in demo.KEYS:
        a = g['d'+key]
        assert_allclose(a.sum(axis=1), 0., atol=5.e-8, rtol=0.)
        assert_allclose(np.einsum('dax,saxij->sdij', modes, a),
                        v['d'+key], atol=1.e-7, rtol=0.)
    assert mf.with_df is fit and fit._cderi is cderi


@pytest.mark.parametrize('truncate', [True, False])
def test_inverse_variation(truncate):
    rng = np.random.default_rng(17)
    u = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    val = np.array([1.e-8, 2.e-8, .7, 1., 1.]) if truncate else np.array([.3, .5, .7, 1., 1.])
    rank = 3 if truncate else 5
    metric = (u*val) @ u.T
    b, db = rng.normal(size=(2, 5, 7))
    left = rng.normal(size=(5, 5))
    x, tangent = _factors(metric, b, rank, np)
    half = x.T @ tangent(db, left)

    def energy(t):
        w, c = np.linalg.eigh(metric+t*(left+left.T))
        pairs = c[:, -rank:].T @ (b+t*db)
        return pairs.T @ (pairs/w[-rank:, None])

    h = 1.e-5
    numeric = (8.*(energy(h)-energy(-h)) - energy(2*h)+energy(-2*h))/(12*h)
    assert_allclose(half+half.T, numeric, atol=2.e-8, rtol=0.)


def test_ambiguous_rank():
    m = np.diag([1.e-15, 2., 4.])
    with pytest.raises(ValueError, match='ill-conditioned'):
        _factors(m, m, 3, np)
    with pytest.raises(ValueError, match='cutoff'):
        _factors(m, m, 1, np)
