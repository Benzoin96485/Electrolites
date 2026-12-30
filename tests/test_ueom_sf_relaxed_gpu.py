"""A100 checks of relaxed DF-EOM-SF populations and paired root reuse."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ueom_sf_relaxed as bench
from electrolites import ueom_sf_density, ueom_sf_grad
from electrolites import ueom_sf_relaxed as sf


cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', bench.ATOMS)
def test_atom_fields(case):
    path = Path(bench.__file__).parent / 'data' / 'ueom_sf_relaxed_pyscf.json'
    bench.gpu(json.loads(path.read_text())[case])


def test_reuse_and_scale():
    mc = bench.grad.build_cc('frozen')
    p = mc.eomsf_pairs(2, delta_ms=-1)
    fixed = ueom_sf_density.from_pairs(mc, p)
    nto = fixed.nto(0).singular_values.copy()
    eris, l1, l2 = mc._eris, mc.l1, mc.l2
    cached = eris.ovov
    with patch.object(sf, '_ground', wraps=sf._ground) as ground:
        second, first = sf.from_pairs(mc, p, indices=(1, 0))
        assert ground.call_count == 1
    assert second.index == 1 and first.index == 0
    assert first.ground is second.ground and first.ground_mo is second.ground_mo
    assert first.delta_ms == second.delta_ms == -1
    assert_allclose(first.gap, p.energies[1]-p.energies[0])
    assert_allclose(first.gap, second.gap)
    assert not hasattr(first, 'nto')
    assert_allclose(fixed.nto(0).singular_values, nto)
    ref = ueom_sf_grad.from_pairs(mc, p, index=0, density_only=True)
    assert_allclose(first.excited_mo, ref.dm1, atol=2e-9, rtol=0)
    assert np.linalg.norm(first.difference-fixed.difference(0, ao=True)) > 1e-5
    # The frozen occupation cancels but its active-space response need not.
    for spin, orbital in enumerate((1, 0)):
        assert_allclose(first.ground_mo[spin, orbital, orbital], 1., atol=1e-12)
        assert_allclose(first.excited_mo[spin, orbital, orbital], 1., atol=1e-12)
        assert np.linalg.norm(first.difference_mo[spin, orbital]) > 1e-8
    scale = np.array([-2., .3])[:, None]
    rescaled = replace(p, right=p.right*scale, left=p.left/scale,
                       right_residual=np.ones(2), left_residual=np.ones(2))
    with patch.multiple(mc, l1=mc.t1, l2=mc.t2):
        scaled, = sf.from_pairs(mc, rescaled, 0)
        assert scaled.right_residual < 2e-9 and scaled.left_residual < 1e-8
        assert_allclose(scaled.difference, first.difference, atol=2e-9, rtol=0)
        assert_allclose(scaled.ground, first.ground, atol=2e-9, rtol=0)
        assert mc.l1 is mc.t1 and mc.l2 is mc.t2
    assert mc.l1 is l1 and mc.l2 is l2
    assert mc._eris is eris and mc._eris.ovov is cached and not hasattr(mc, '_grad_ecorr')


def test_mixed_sectors():
    mc = bench.grad.build_cc('h2')
    p = mc.eomsf_pairs(1)
    first, second = sf.from_pairs(mc, p)
    assert first.ground is second.ground
    assert first.delta_ms == -second.delta_ms
    assert np.isinf(first.gap) and np.isinf(second.gap)
    assert_allclose(first.energy, second.energy, atol=1e-10, rtol=0)
    assert_allclose(first.difference, second.difference[::-1], atol=1e-9, rtol=0)
    for state in (first, second):
        assert_allclose(state.excited_mo[int(state.delta_ms == -1)], np.eye(2), atol=1e-9)
        assert_allclose(state.excited_mo[int(state.delta_ms == 1)], 0., atol=1e-9)
        tab = state.analyze(spin_resolved=True)
        assert_allclose(tab['weight'], 1., atol=1e-9, rtol=0)
        for method in ('mulliken', 'lowdin'):
            assert_allclose(tab[method]['charges'], 0., atol=1e-9)
            assert_allclose(tab[method]['spin'], state.delta_ms, atol=1e-9)


def test_refusals():
    mc = bench.grad.build_cc('rohf')
    p = mc.eomsf_pairs(2, delta_ms=-1)
    with pytest.raises(ValueError, match='isolated'):
        sf.from_pairs(mc, p, 0, gap_tol=1.)
    with pytest.raises(ValueError, match='outside'):
        sf.from_pairs(mc, p, (0, 2))
    with pytest.raises(ValueError, match='biorthogonal'):
        sf.from_pairs(mc, replace(p, left=2*p.left))
    with pytest.raises(ValueError, match='delta_ms'):
        sf.from_pairs(mc, replace(p, delta_ms=-p.delta_ms))
    # Revalidate even the unselected supplied rows against today's Jacobian.
    shift = np.array([0., .01])
    with pytest.raises(RuntimeError, match='right spin-flip residuals'):
        sf.from_pairs(mc, replace(p, energies=p.energies+shift,
                                  left_energies=p.left_energies+shift), 0)
    with patch.object(mc, 'max_cycle', 1), pytest.raises(RuntimeError, match='Lambda'):
        sf.from_pairs(mc, p, 0)
    with patch.object(mc, 'converged', False), pytest.raises(RuntimeError, match='converge'):
        sf.from_pairs(mc, p)
    with patch.object(mc, 'frozen', ([6], [0])), pytest.raises(NotImplementedError, match='virtual'):
        sf.from_pairs(mc, p)
    with pytest.raises(ValueError, match='cover'):
        sf.solve(mc, (0, 1), nroots=1)
