"""Compare analytic SF response with archived independent PySCF stencils."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ueom_sf_grad as benchmark
from electrolites import ueom_sf_grad as sf

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', benchmark.CASES)
def test_gradient(case):
    file = Path(benchmark.__file__).parent / 'data' / 'ueom_sf_grad_pyscf.json'
    benchmark.gpu(json.loads(file.read_text())[case])


def test_ch2():
    from benchmarks import ueom_sf_grad_molecules

    file = Path(benchmark.__file__).parent / 'data' / 'ueom_sf_grad_ch2_pyscf.json'
    ueom_sf_grad_molecules.methylene_gpu(json.loads(file.read_text()))


def test_from_pairs():
    mc = benchmark.build_cc('frozen')
    p = mc.eomsf_pairs(2, delta_ms=-1)
    eris = mc.ao2mo()
    cached = eris.ovov
    # Existing Lambda vectors must not enter the state response or change.
    with patch.multiple(mc, l1=mc.t1, l2=mc.t2):
        result = sf.from_pairs(mc, p, 1)
        assert result.delta_ms == -1 and result.index == 1
        assert_allclose(result.excitation, p.energies[1])
        assert_allclose(result.gap, p.energies[1]-p.energies[0])
        scale = np.array([2., -.3])[:, None]
        rescaled = replace(p, right=p.right*scale, left=p.left/scale)
        density = sf.from_pairs(mc, rescaled, 1, density_only=True)
        assert density.gradient is None
        assert_allclose(density.dm1, result.dm1, atol=2e-9, rtol=0)
        assert mc.l1 is mc.t1 and mc.l2 is mc.t2 and not hasattr(mc, '_grad_ecorr')
        assert mc._eris is eris and eris.ovov is cached
    with pytest.raises(ValueError, match='isolated'):
        sf.from_pairs(mc, p, 1, gap_tol=1.)
    with pytest.raises(ValueError, match='outside'):
        sf.from_pairs(mc, p, 2)
    with pytest.raises(ValueError, match='delta_ms'):
        sf.from_pairs(mc, replace(p, delta_ms=-p.delta_ms))
    with pytest.raises(ValueError, match='biorthogonal'):
        sf.from_pairs(mc, replace(p, left=2*p.left))
    with pytest.raises(RuntimeError, match='right spin-flip residuals'):
        delta = np.array([0., .01])
        sf.from_pairs(mc, replace(p, energies=p.energies+delta,
                                  left_energies=p.left_energies+delta))
    with patch.object(mc, 'max_cycle', 1), pytest.raises(RuntimeError, match='amplitude'):
        sf.from_pairs(mc, p)
    with patch.object(mc, 'converged', False), pytest.raises(RuntimeError, match='converge'):
        sf.kernel(mc)
    with patch.object(mc, 'frozen', ([6], [0])), pytest.raises(NotImplementedError, match='virtual'):
        sf.kernel(mc)
    with patch.object(mc, 'frozen', ([0], [0])), pytest.raises(ValueError, match='active space'):
        sf.kernel(mc)
    with pytest.raises(ValueError, match='cover'):
        sf.kernel(mc, 1, nroots=1)
    with patch.object(mc._gscf, 'disp', 'd3bj'), pytest.raises(NotImplementedError):
        sf.kernel(mc)


def test_opposite_degeneracy():
    mc = benchmark.build_cc('h2')
    p = mc.eomsf_pairs(1)
    assert len(p.energies) == 2
    assert sorted(p.delta_ms) == [-1, 1]
    results = [sf.from_pairs(mc, p, i, density_only=True) for i in (0, 1)]
    assert_allclose(results[0].energy, results[1].energy, atol=1e-10, rtol=0)
    assert_allclose(results[0].dm1, results[1].dm1[::-1], atol=1e-9, rtol=0)
    assert all(np.isinf(x.gap) for x in results)
