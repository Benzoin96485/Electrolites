"""The joint MS-MR metric includes every source and target pair."""

from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci

from benchmarks import qd_nevpt_bloch as native
from benchmarks.msmr_caspt2_transitions import check
from electrolites import caspt2_gpu as C
from electrolites import mrpt2_ref as det
from electrolites import nevpt2_density as N
from electrolites._msmr_density import _contract, _fourth
from electrolites.mrpt2_multistate import MSCASPT2


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _pairs(cis, ne, dims):
    m, n = len(cis), dims['a']
    off = dict(c=0, a=dims['c'], v=dims['c']+n)
    rows = [[C.host_transition_strings(x, y, n, ne) for y in cis] for x in cis]
    st = {k: np.array([[x[k] for x in row] for row in rows]) for k in rows[0][0]}
    st[('E',)*4] = _fourth(cis, n, ne, np)
    return C._Data(dict(dims, s=m), off, {}, st, xp=np)


def _direct(cis, ne, dims, raw):
    m, nc, a = len(cis), dims['c'], dims['a']
    n = sum(dims.values())
    numbers = tuple(k+nc for k in ne)
    sp = det.FullSpace(n, numbers)
    z = np.array([det.embed_ci(c, nc, a, ne, n)[0] for c in cis])
    y = np.zeros_like(z)
    off = dict(zip('ijtuvab', [0, 0, nc, nc, nc, nc+a, nc+a]))
    for name, v in raw.items():
        pq, rs, axes = N.CLASSES[name]
        for ix in np.ndindex(v.shape[2:]):
            idx = {name: value+off[name] for name, value in zip(axes, ix)}
            p, q, r, s = [idx[k] for k in pq+rs]
            images = sp.apply(p, q, sp.apply(r, s, z))
            y += np.einsum('ij,jpq->ipq', v[(slice(None), slice(None))+ix], images)

    def rdm(cols):
        return np.array([[fci.direct_spin1.trans_rdm1(bra, ket, n, numbers).T
                          for ket in cols] for bra in cols])

    num = rdm(z+y)
    return y.reshape(m, -1) @ y.reshape(m, -1).T, num-rdm(y), num


@pytest.mark.parametrize('nc, a, nv, ne, m', [
    (1, 2, 1, (1, 1), 2), (1, 3, 2, (2, 1), 3), (2, 3, 1, (1, 2), 3),
])
def test_crossed_sources_on_host(nc, a, nv, ne, m):
    rng = np.random.default_rng(70)
    dims = dict(c=nc, a=a, v=nv)
    shape = tuple(comb(a, k) for k in ne)
    u, _ = np.linalg.qr(rng.normal(size=(np.prod(shape), m)))
    cis = np.ascontiguousarray(u.T.reshape(m, *shape))
    data = _pairs(cis, ne, dims)
    raw = {k: rng.normal(scale=.01, size=(m, m)+C._shape(k, dims)) for k in N.CLASSES}
    if m == 3:
        for x in raw.values():
            x[np.diag_indices(m)] = 0.  # each source is a different reference
    gram, linear, full = _direct(cis, ne, dims, raw)
    assert abs(gram[0, 1]) > 1.e-6
    for first, expected in [(True, linear), (False, full)]:
        num, g = _contract(data, raw, linear=first)
        assert_allclose(g, gram, atol=1.e-12, rtol=0.)
        assert_allclose(num, expected, atol=1.e-12, rtol=0.)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, mode, fit', [
    ('h4', 'bare', False), ('beh2', 'imag', True),
    ('ch2-small-fc', 'diagonal', True), ('water-fc', 'real', False),
])
def test_gpu_union(name, mode, fit):
    ms, rank, out, errors = check(name, mode, fitted=fit)
    assert rank > 0 and errors.max() < 1.e-9, errors
    assert out['reference'].gram is None
    assert ('E',)*4 not in ms.pts[0]._pairs.strings
    for order, d in out.items():
        assert_allclose(d.dm1.trace(axis1=2, axis2=3), ms.mol.nelectron*np.eye(len(ms.e_tot)),
                        atol=1.e-10, rtol=0.)
        assert_allclose(d.dipole([.23, 5., -.4]), d.dipole(), atol=1.e-10, rtol=0.)
        if order != 'reference':
            assert_allclose(np.diag(d.gram), ms.pts[0].norm_ms, atol=1.e-10, rtol=0.)
    if name == 'water-fc':
        assert abs(out['full'].gram[0, 2]) > .001
        # Using only the corresponding source for each column changes
        # the contracted space and generally changes the properties.
        ss = MSCASPT2(ms.mc, nfrozen=1, xms=True, shift=.2, h_class='store')
        ss.kernel()
        diff = abs(out['full'].dm1_ao)-abs(ss.state_densities('full').dm1_ao)
        assert np.max(abs(diff)) > 1.e-5


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
def test_gpu_single_root_and_bookkeeping():
    mc = native.reference('h4', native.archived('h4'))
    options = dict(xms=True, shift=.2, states=[1], conv_tol=1.e-11, h_class='store')
    ss, mr = [MSCASPT2(mc, msmr=common, **options) for common in (False, True)]
    for p in (ss, mr):
        p.kernel()
    a, b = ss.state_densities('full'), mr.state_densities('full')
    assert_allclose(a.dm1_ao, b.dm1_ao, atol=1.e-10, rtol=0.)
    assert_allclose(a.gram, b.gram, atol=1.e-10, rtol=0.)
    mr.pts[0].norm_ms[0] += .01
    with pytest.raises(ArithmeticError, match='metric'):
        mr.state_densities('first')


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
def test_gpu_limits():
    mc = native.reference('h4', native.archived('h4'))
    mr = MSCASPT2(mc, xms=True, msmr=True, h_class='blocks', h_block_size=1)
    mr.kernel()
    assert np.isfinite(mr.state_densities().dm1_ao).all()
    for order in ('full', 'expanded', 'first'):
        with pytest.raises(ValueError, match='store'):
            mr.state_densities(order)
    with pytest.raises(ValueError, match='order'):
        mr.state_densities('invalid')
    with pytest.raises(ValueError, match='max_memory'):
        mr.state_densities(max_memory=np.inf)
    with pytest.raises(MemoryError, match='max_memory'):
        mr.state_densities(max_memory=1.e-9)
    mr.pts[0].shift = .1
    with pytest.raises(ValueError, match='settings'):
        mr.state_densities()
    mr.options['ipea'] = .25
    mr.kernel()
    with pytest.raises(NotImplementedError, match='IPEA'):
        mr.state_densities()
