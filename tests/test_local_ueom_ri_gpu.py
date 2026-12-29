"""CPU and A100 controls for spin-resolved RI PNO actions."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc.dfuccsd import DFUCCSD as Host

from electrolites import local_ueom as le, local_ueom_ri as ri
import test_local_eom_gpu
from test_local_ueom import AUX, NH2, _mf

# Reuse the module-scoped pytest fixtures.
mf = test_local_eom_gpu.mf


@pytest.fixture(scope='module')
def refs(mf):
    from electrolites.dfuccsd import DFUCCSD
    from electrolites.dlpno.uhf import UDLPNO

    source = _mf(NH2, '6-31g')
    cpu = Host(source, frozen=1)
    cpu.with_df.auxbasis = AUX
    gpu = DFUCCSD(source.to_gpu(), frozen=1, auxbasis=AUX)
    for cc in (cpu, gpu):
        cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 120
        cc.kernel()
        assert cc.converged
    d = UDLPNO(source.to_gpu(), reference='qro', auxbasis=AUX, triples=None,
               E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, T_CUT_PAIRS=.01, T_CUT_PNO=1e-4)
    d.kernel()
    return (cpu, gpu), (le.back_transform(d), le.back_transform(d, backend='gpu'))


@pytest.mark.parametrize('sector', ['IP', 'EA'])
@pytest.mark.parametrize('spin', ['alpha', 'beta'])
def test_native_spin(refs, sector, spin):
    rng = np.random.default_rng(3901)
    for k, (cpu, gpu) in enumerate(refs):
        space = (cpu.local_space(spin, sector=sector) if k
                 else le.pno_space(cpu, spin, sector=sector, cutoff=1e-4))
        a, b = ri.Problem(cpu, sector), ri.Problem(gpu, sector, tile=13)
        assert a.backend == 'cpu' and b.backend == 'gpu'
        assert space.size < space.sector_size
        x = rng.normal(size=(3, space.size))
        for left in (True, False):
            error = abs(a.action(space, x, left=left) - b.action(space, x, left=left)).max()
            print(sector, spin, k, 'left', left, 'sigma error', error)
            assert error < 2e-7
        assert_allclose(a.diagonal(space), b.diagonal(space), atol=1e-8, rtol=0)
        b.release_intermediates()
        options = dict(nroots=2, method='davidson', max_space=55, max_cycle=160)
        target = a.solve(space, dyson='fixed_t' if k else True, **options)
        got = b.solve_local(space, check_full=True, **options)
        print(sector, spin, k, 'energy error', abs(target.energies-got.energies).max())
        assert_allclose(got.energies, target.energies, atol=2e-8, rtol=0)
        assert_allclose(got.full_residual, target.full_residual, atol=2e-8, rtol=0)
        full = b.solve(space, dyson='fixed_t' if k else True, **options)
        assert_allclose(full.dyson.spin_residue, target.dyson.spin_residue, atol=2e-8, rtol=0)
        if sector == 'EA' and not k:
            f = le.pno_space(cpu, spin, sector=sector, cutoff=0.)
            x = rng.normal(size=(3, f.size))
            for left in (True, False):
                assert_allclose(a.action(f, x, left=left), b.action(f, x, left=left),
                                atol=2e-7, rtol=0)
            assert a.action_bytes == b.action_bytes
