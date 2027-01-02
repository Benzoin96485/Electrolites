"""Joint spin contractions including off-target sources and unequal sectors."""

from copy import copy
from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.msmr_caspt2_transitions import _direct_columns
from benchmarks.msmr_pt2_spin import check, solve
from benchmarks.multistate_pt2_spin import references
from electrolites import caspt2_gpu as C
from electrolites import mrpt2_spin as single
from electrolites import multistate_pt2_spin as spin
from electrolites import nevpt2_density as N
from electrolites._msmr_spin import _tensor
from electrolites.isc.soc import _tdm_blocks
from electrolites.mrpt2_multistate import MSCASPT2


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _columns(rng, dims, m, ne):
    shape = tuple(comb(dims['a'], k) for k in ne)
    u, _ = np.linalg.qr(rng.normal(size=(np.prod(shape), m)))
    cis = np.ascontiguousarray(u.T.reshape(m, *shape))
    cols = [single._Column(ci, ne, {}, 0.) for ci in cis]
    raw = {k: rng.normal(scale=.02, size=(m, m)+C._shape(k, dims)) for k in N.CLASSES}
    for v in raw.values():
        # None of the excitations come from the target reference.
        v[np.diag_indices(m)] = 0.
    return cols, raw, _direct_columns(cis, ne, dims, raw)


@pytest.mark.parametrize('nc, nv, left, right', [
    (1, 1, (1, 1), (2, 0)), (2, 1, (3, 1), (2, 2)), (1, 2, (2, 1), (2, 1)),
])
def test_unequal_sources(nc, nv, left, right):
    dims = dict(c=nc, a=3, v=nv)
    n = sum(dims.values())
    rng = np.random.default_rng(94)
    bra, a, (za, ya, na) = _columns(rng, dims, 2, left)
    ket, b, (zb, yb, nb) = _columns(rng, dims, 3, right)

    def direct(x, y):
        z = _tdm_blocks(x, na, y, nb, n)
        if left == right:
            return z[0, 0]-z[1, 1]
        return z[0, 1] if left[0] > right[0] else z[1, 0]

    full = np.array([[direct(x, y) for y in zb+yb] for x in za+ya])
    correction = np.array([[direct(x, y) for y in yb] for x in ya])
    assert np.max(abs(correction)) > 1.e-5
    for linear, expected in [(True, full-correction), (False, full)]:
        t = _tensor(dims, np, bra, ket, a, b, linear)
        assert_allclose(t, expected, atol=1.e-12, rtol=0.)


def test_unsolved():
    refs, nf = references('lih', False)
    solver = MSCASPT2(refs[0], xms=True, nfrozen=nf, msmr=True)
    with pytest.raises(ValueError, match='converge'):
        spin.spin_tensors(solver)
    with pytest.raises(ValueError, match='MS-MR'):
        spin.spin_tensors([solver, MSCASPT2(refs[1], xms=True)])


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, mode', [
    ('lih', False, 'real'), ('beh2', True, 'imag'), ('water', False, 'diagonal'),
])
def test_gpu_joint(name, fit, mode):
    solvers, out, so, z, errors = check(name, fit, mode, probe=True)
    assert np.max(errors) < 1.e-9, errors
    assert np.max(abs(so.soc[:2, 2:])) > 1.e-6
    assert np.max(abs(so.soc[2:5, 5:])) > 1.e-6
    t = out['full']
    assert t.model == 'xms-caspt2-msmr'
    assert so.metadata['contracted_spin_tensors']
    assert_allclose(t.gram, out['expanded'].gram, atol=1.e-12, rtol=0.)
    assert out['first'].gram is out['reference'].gram is None
    assert_allclose(t.transition(0, 2).one_body(1j*z, ao_repr=True, spin=True),
                    so.soc[0, 2], atol=1.e-12, rtol=0.)
    for i, p in enumerate(solvers):
        assert ('E',)*4 not in p.pts[0]._pairs.strings
        sl = slice(2*i, 2*i+2)
        scalar = p.state_densities('full')
        assert_allclose(t.gram[sl, sl], scalar.gram, atol=1.e-10, rtol=0.)
        for j, k in np.ndindex(2, 2):
            g = t.transition(2*i+j, 2*i+k).make_rdm1(True)
            assert_allclose(g, scalar.dm1_ao[j, k].T, atol=1.e-10, rtol=0.)
    if name == 'lih':
        # Reverse the sectors and change the sign of one mixed eigenvector.
        p = copy(solvers[0])
        p.si = p.si.copy()
        p.si[:, 0] *= -1
        rev = spin.spin_tensors([solvers[1], p])
        assert_allclose(rev.transition(2, 0).spin_blocks(True),
                        -t.transition(0, 2).spin_blocks(True), atol=1.e-10, rtol=0.)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
def test_gpu_rectangular():
    refs, nf = references('lih', False)
    a, b = [solve(mc, nf, dict(shift=.2), h_class='store', states=states)
            for mc, states in zip(refs, ([1], [0, 1]))]
    t = spin.spin_tensors([a, b])
    assert t.labels == ((0., 0), (1., 0), (1., 1))
    assert np.max(abs(t.transition(0, 1).spin_blocks(True))) > 1.e-3
    assert_allclose(t.transition(0, 0).make_rdm1(True),
                    a.state_densities('full').dm1_ao[0, 0], atol=1.e-10, rtol=0.)
    blocked = solve(refs[0], nf, dict(shift=.2), h_class='blocks', h_block_size=1)
    assert spin.spin_tensors([blocked, b], order='reference').gram is None
    with pytest.raises(ValueError, match='store'):
        spin.spin_tensors(blocked)
    with pytest.raises(ValueError, match='per spin'):
        spin.spin_tensors([a, a])
    with pytest.raises(MemoryError, match='max_memory'):
        spin.spin_tensors([a, b], max_memory=1.e-8)
    shifted = solve(refs[0], nf, dict(shift=.1), h_class='store')
    with pytest.raises(ValueError, match='model'):
        spin.spin_tensors([shifted, b])
    b.pts[0].norm_ms[0] += .01
    with pytest.raises(ArithmeticError, match='metric'):
        spin.spin_tensors([a, b], order='first')
