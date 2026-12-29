"""Slurm GPU checks against independent determinants and spin identities."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from electrolites import ueom_sf_density as sf
from test_ueom_sf_density import analyze, compare_direct
from test_ueom_sf_interstate import compare_interstate

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from electrolites.dfuccsd import DFUCCSD  # noqa: E402


def prepare(atom, spin, method, frozen):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mf = getattr(scf, method)(mol).run(conv_tol=1e-13)
    if method == 'RHF':
        mf = mf.to_uhf()
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    assert mf.converged and mc.converged
    return mc


@pytest.mark.parametrize('method,atom,spin,frozen,delta', [
    ('UHF', 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59', 1, ([1, 6], [1]), -1),
    ('ROHF', 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59', 1, 1, 1),
    ('UHF', 'C 0 0 0; H .05 .95 .52; H 0 -.96 .50', 2, 1, -1),
])
def test_device(method, atom, spin, frozen, delta):
    mc = prepare(atom, spin, method, frozen)
    d = sf.kernel(mc, 2, delta_ms=delta)
    assert mc.converged_lambda and mc._lambda_kind == 'ccsd'
    compare_direct(mc, d)
    analyze(mc, d)
    with patch.object(mc, 'converged_lambda', False), patch.object(mc, 'solve_lambda',
            side_effect=AssertionError('interstate does not use CCSD Lambda')):
        t = sf.interstate(mc, d.pairs, 0, 1, origin=[.25, 0., -.07])
    compare_interstate(mc, d.pairs, t)
    # A cached triples multiplier must be replaced.
    mc._lambda_kind = 'ccsd(t)'
    q = sf.from_pairs(mc, d.pairs)
    assert mc._lambda_kind == 'ccsd'
    assert_allclose(q.dm_0k, d.dm_0k, rtol=0, atol=1e-9)
    assert_allclose(q.dm_k0, d.dm_k0, rtol=0, atol=1e-12)
    print(method, spin, delta, 'spin ladder', d.spin_ladder(0),
          'NTO weights', d.nto(0).weights[:2], 'spin populations',
          d.populations(0).sum(axis=1), flush=True)


def test_closed_shell_and_refusals():
    mc = prepare('H 0 0 0; H 0 0 .74', 0, 'RHF', None)
    d = sf.kernel(mc)
    assert d.pairs.groups == ((0, 1),)
    compare_direct(mc, d)
    analyze(mc, d)
    assert_allclose(d.state((0, 1)), (np.eye(2)*.5,)*2, atol=1e-12)
    for k, delta in enumerate(d.pairs.delta_ms):
        # Only one determinant for each polarized two-electron state.
        assert_allclose(d.state(k)[int(delta == -1)], np.eye(2), atol=1e-12)
        assert_allclose(d.state(k)[int(delta == 1)], 0., atol=1e-12)
        assert_allclose(d.spin_ladder(k), 0., atol=1e-12)
        assert_allclose(d.transition_product(k), 1., atol=1e-8)
        assert_allclose(d.nto(k).weights, d.nto(k, 'k0').weights, atol=1e-8)
    p = d.pairs
    with pytest.raises(RuntimeError, match='residuals'):
        sf.from_pairs(mc, replace(p, energies=p.energies+.1,
                                  left_energies=p.left_energies+.1))
    with patch.object(mc, 'converged_lambda', False), patch.object(mc, 'solve_lambda'):
        with pytest.raises(RuntimeError, match='Lambda'):
            sf.from_pairs(mc, p)
    with patch.object(mc, 'converged', False):
        with pytest.raises(RuntimeError, match='converge'):
            sf.from_pairs(mc, p)
