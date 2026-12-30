"""Independent PySCF spin-flip matrices vs device actions, pairs and projectors."""
import os
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto, scf
from pyscf.cc import dfuccsd, eom_uccsd
from scipy.linalg import eig

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from electrolites import _ueom_sf_left as sf, dfueom  # noqa: E402
from electrolites.dfuccsd import DFUCCSD  # noqa: E402


NH2 = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'
CH2 = 'C 0 0 0; H .05 .95 .52; H 0 -.96 .50'


@pytest.mark.filterwarnings('error:.*scatter_add.*:DeprecationWarning')
@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('rows,cols', [
    ([2, 0, 2, 1], [0, 3, 3, 2, 0]),
    ([], [2, 1]),
    ([1, 0], []),
])
def test_packed_scatter_adjoint(rows, cols, strided):
    i = np.asarray(rows, dtype=np.int32)
    j = np.asarray(cols, dtype=np.int64)
    values = np.arange(len(i)*len(j), dtype=np.float64).reshape(len(i), len(j)) + 1.
    expected = np.arange(12., dtype=np.float64).reshape(3, 4)
    seed = cp.asarray(expected.T.copy()).T
    if strided:
        buffer = cp.full((6, 8), -1.)
        out = buffer[::2, ::2]
        out[...] = seed
    else:
        out = seed.copy(order='F')
    np.add.at(expected, (i[:, None], j), values)
    result = dfueom._takebak_2d(out, cp.asarray(values), i, cp.asarray(j))
    assert result is out
    np.testing.assert_array_equal(out.get(), expected)
    if strided:
        guard = np.full((6, 8), -1.)
        guard[::2, ::2] = expected
        np.testing.assert_array_equal(buffer.get(), guard)
    sample = dfueom._take_2d(seed, i, j)
    assert_allclose(float((sample*cp.asarray(values)).sum()),
                    float((seed*(out-seed)).sum()), atol=1.e-13, rtol=0)


def build(method, atom, spin, frozen):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mf = getattr(scf, method)(mol).run(conv_tol=1e-13)
    if method == 'RHF':
        mf = mf.to_uhf()
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    with pytest.raises(RuntimeError, match='converge'):
        mc.eomsf_pairs()
    mc.kernel()
    assert mf.converged and mc.converged
    ref = dfuccsd.UCCSD(mf.to_uhf(), frozen=frozen, mo_coeff=mc.mo_coeff, mo_occ=mc.mo_occ)
    ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    ref.t1, ref.t2, ref.e_corr = mc.t1, mc.t2, mc.e_corr
    obj = eom_uccsd.EOMEESpinFlip(ref)
    h = obj.make_imds(ref.ao2mo())
    eye = np.eye(obj.vector_size())
    j = np.column_stack([obj.matvec(x, h) for x in eye])
    # Label the packed coordinates by independently unpacking an index ramp.
    (ab, _), (_, aaba, abbb, _) = obj.vector_to_amplitudes(np.arange(1, len(j)+1))
    direction = np.ones(len(j), dtype=int)
    for x in (ab, aaba, abbb):
        direction[x[x > 0]-1] = -1
    assert_allclose(j[direction[:, None] != direction], 0., rtol=0, atol=1e-12)
    return mc, j, direction


def check(j, direction, result, sector=None, tol=1e-7):
    ii = np.arange(len(j)) if sector is None else np.flatnonzero(direction == sector)
    w, bras, r = eig(j[np.ix_(ii, ii)], left=True)
    order = np.argsort(w.real)
    stop = np.count_nonzero(w.real <= w[order[result.nrequested-1]].real+tol)
    sel = order[:stop]
    assert np.max(abs(w[sel].imag)) < 1e-9
    assert_allclose(result.energies, w[sel].real, rtol=0, atol=1e-8)
    assert_allclose(result.left_energies, w[sel].real, rtol=0, atol=1e-8)
    assert_allclose(result.overlap, np.eye(stop), rtol=0, atol=1e-9)
    assert_allclose(np.linalg.norm(result.right, axis=1), 1., atol=1e-10)
    for op, rows, errors in ((j.T, result.right, result.right_residual),
                             (j, result.left, result.left_residual)):
        assert rows.shape == (stop, len(j))
        assert_allclose(rows[result.delta_ms[:, None] != direction], 0., atol=0)
        res = np.linalg.norm(rows @ op-result.energies[:, None]*rows, axis=1)
        rel = res / np.linalg.norm(rows, axis=1)
        assert_allclose(rel, errors, rtol=0, atol=1e-9)
        assert rel.max() < 1e-8

    # Compare the invariant projector, including possible rotations in a tie.
    u, v = r[:, sel], bras[:, sel].T.conj()
    projector = u @ np.linalg.solve(v @ u, v)
    got = result.right[:, ii].T @ result.left[:, ii]
    assert_allclose(got, projector, rtol=0, atol=1e-7)
    print('spin', sector, 'size', len(ii), 'energies', result.energies,
          'residuals', max(result.right_residual), max(result.left_residual),
          'projector', np.max(abs(got-projector)), flush=True)


@pytest.mark.parametrize('method,atom,spin,frozen', [
    ('UHF', NH2, 1, None), ('ROHF', NH2, 1, 1), ('UHF', CH2, 2, 1),
    ('UHF', NH2, 1, ([1, 6], [1, 5])),
])
def test_spin_flip(method, atom, spin, frozen):
    mc, j, direction = build(method, atom, spin, frozen)
    obj = mc.EOMEESpinFlip()
    h = obj.make_imds()
    rng = np.random.default_rng(405)
    v = rng.normal(size=(4, len(j)))
    # Test two spin-pure and two mixed rows, then the zero vector.
    v[0, direction == 1] = v[1, direction == -1] = 0
    mv, diag = obj.gen_matvec(h, left=True)
    assert_allclose(mv(v), v @ j, rtol=0, atol=1e-9)
    assert_allclose(mv([np.zeros(len(j))]), 0., atol=0)
    assert_allclose(obj.l_matvec(v[2], h), v[2] @ j, rtol=0, atol=1e-9)
    assert_allclose(diag, cp.asnumpy(obj.get_diag(h)))
    with patch('electrolites.dfuccsd._oblk', return_value=1):
        _, out = dfueom._sigma_batch(obj, h, cp.asarray(v), left=True)
    assert_allclose(cp.asnumpy(out), v @ j, rtol=0, atol=1e-9)
    assert obj._cc.pending is None
    check(j, direction, mc.eomsf_pairs(3))
    for sector in (-1, 1):
        with patch.dict(os.environ, {'EOM_DAVIDSON_HOST': '1' if sector == 1 else ''}):
            result = mc.eomsf_pairs(2, delta_ms=sector)
        assert np.all(result.delta_ms == sector)
        check(j, direction, result, sector)


@pytest.mark.parametrize('shift', [0., 2e-5])
def test_degeneracy(shift):
    # Closed shell. A pair of M_s projections followed by three spatial components
    # with two spin projections each. Cut after the first of those six.
    atom = f'C 0 0 0; H {.63+shift} .63 .63; H .63 -.63 -.63; H -.63 .63 -.63; H -.63 -.63 .63'
    mc, j, direction = build('RHF', atom, 0, 1)
    tol = 1e-4 if shift else 1e-7
    p = mc.eomsf_pairs(3, degeneracy_tol=tol)
    check(j, direction, p, tol=tol)
    assert p.groups == ((0, 1), tuple(range(2, 8)))
    assert sorted(p.delta_ms[2:]) == [-1]*3 + [1]*3
    if shift:
        assert 1e-7 < np.ptp(p.energies[2:]) < tol
        narrow = mc.eomsf_pairs(3)
        check(j, direction, narrow)
        assert narrow.groups == ((0, 1), (2, 3))
    else:
        assert np.ptp(p.energies[2:]) < 1e-8
        # The tie reaches the edge of the initial four-root search window.
        p = mc.eomsf_pairs(2, delta_ms=-1)
        check(j, direction, p, sector=-1)
        assert p.groups == ((0,), (1, 2, 3))


def test_boundaries():
    mc, j, direction = build('RHF', 'H 0 0 0; H 0 0 .74', 0, None)
    r = mc.eomsf_pairs(1)
    assert r.nrequested == 1 and r.groups == ((0, 1),)
    check(j, direction, r)
    for args in (dict(nroots=False), dict(nroots=0), dict(nroots=3),
                 dict(nroots=2, delta_ms=1), dict(delta_ms=True), dict(delta_ms=0),
                 dict(degeneracy_tol=0.), dict(conv_tol=np.nan)):
        with pytest.raises(ValueError):
            mc.eomsf_pairs(**args)
    # Recheck eigenvalues after the final dual transformation. An
    # orthogonal component from a different state can evade overlap tests.
    obj = mc.EOMEESpinFlip()
    h = obj.make_imds()
    for left in (False, True):
        with pytest.raises(RuntimeError, match='residuals'):
            sf._residuals(obj, h, r.energies + .01, r.left, left, 1e-8)
    with patch.object(mc, 't1', (mc.t1[0][:0], mc.t1[1])):
        with pytest.raises(ValueError, match='each spin'):
            mc.eomsf_pairs()
    mc.max_cycle = 0
    with pytest.raises(ValueError, match='max_cycle'):
        mc.eomsf_pairs()
    mc.max_cycle = 1
    with pytest.raises(RuntimeError, match='did not converge'):
        mc.eomsf_pairs()
