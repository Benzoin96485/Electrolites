"""A100 checks for local IP/EA Jacobians, Dyson and DLPNO back-transformation."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom as le
from test_local_eom import WATER, _mf


@pytest.fixture(scope='module')
def mf():
    cp = pytest.importorskip('cupy')
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        count = 0
    if count == 0:
        pytest.skip('a CUDA device is required')
    # Frozen-core conventional CCSD needs the Electrolites ground-state driver.
    import electrolites
    electrolites.patch('fastccsd')
    return _mf(WATER, 'def2-svp')


def _compare(cpu, gpu, space, *, dyson):
    a = le.Problem(cpu, space.sector)
    b = le.Problem(gpu, space.sector)
    assert not a.gpu and b.gpu
    x = np.random.default_rng(345).normal(size=(2, space.size))
    for left in (True, False):
        diff = abs(a.action(space, x, left=left) - b.action(space, x, left=left)).max()
        print(space.sector, 'left', left, 'size', space.size, 'sigma error', diff)
        assert diff < 2e-7
    roots, device = [p.solve(space, nroots=2, method='davidson', dyson=dyson) for p in (a, b)]
    err = np.max(abs(roots.energies - device.energies))
    print(space.sector, 'energy error', err)
    assert err < 2e-8
    assert_allclose(roots.full_residual, device.full_residual, atol=2e-8, rtol=0)
    if dyson:
        print(space.sector, 'residue error', abs(roots.dyson.residue-device.dyson.residue).max())
        assert_allclose(roots.dyson.residue, device.dyson.residue, atol=2e-8, rtol=0)
        assert_allclose(roots.dyson.pole_strength, device.dyson.pole_strength, atol=2e-8, rtol=0)


@pytest.mark.parametrize('fitted', [False, True])
def test_gpu_jacobians(mf, fitted):
    from pyscf import cc
    from pyscf.cc.dfccsd import DFCCSD as HostDF
    from gpu4pyscf.cc.ccsd_incore import CCSD as DeviceCC
    from electrolites.dfccsd import DFCCSD as DeviceDF

    if fitted:
        host = HostDF(mf, frozen=1)
        host.with_df.auxbasis = 'def2-svp-ri'
        gpu = DeviceDF(mf.to_gpu(), frozen=1, auxbasis='def2-svp-ri')
    else:
        host = cc.CCSD(mf, frozen=1)
        gpu = DeviceCC(mf.to_gpu(), frozen=1)
    for c in (host, gpu):
        c.conv_tol, c.conv_tol_normt = 1e-12, 1e-10
        c.kernel()
        assert c.converged
    for sector in ('IP', 'EA'):
        space = le.pno_space(gpu, sector, cutoff=1e-4)
        assert space.size < space.full_size
        _compare(host, gpu, space, dyson=True)


def test_gpu_dlpno_reference(mf):
    from electrolites.dlpno.rhf import DLPNO

    c = mf.mo_coeff[:, 1:5]
    s = DLPNO(mf.to_gpu(), c_lmo=c @ le.boys(mf.mol, c), triples=None,
              auxbasis='def2-svp-ri', ORCA_COMPAT=True, T_CUT_PNO=1e-5,
              T_CUT_PAIRS=.01, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9)
    s.kernel()
    cpu, gpu = [le.back_transform(s, backend=b) for b in ('cpu', 'gpu')]
    assert not cpu.strong.all()
    assert_allclose(cpu.e_reference, gpu.e_reference, atol=1e-10, rtol=0)
    for sector in ('IP', 'EA'):
        space = gpu.local_space(sector)
        assert space.size < space.full_size
        _compare(cpu, gpu, space, dyson='fixed_t')
        _compare(cpu, gpu, gpu.full_space(sector), dyson=False)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_open_shell(mf, sector):
    from pyscf.cc.dfuccsd import DFUCCSD as CPU
    from electrolites import local_ueom as ue
    from electrolites.dfuccsd import DFUCCSD
    from electrolites.dlpno.uhf import UDLPNO
    from test_local_ueom import NH2, AUX, _mf as uhf

    source = uhf(NH2, '6-31g')
    cpu = CPU(source, frozen=1)
    cpu.with_df.auxbasis = AUX
    gpu = DFUCCSD(source.to_gpu(), frozen=1, auxbasis=AUX)
    for c in cpu, gpu:
        c.conv_tol, c.conv_tol_normt, c.max_cycle = 1e-12, 1e-10, 120
        c.kernel()
        assert c.converged
    kw = {'T_CUT_PNO': 1e-4} if sector == 'EA' else {}
    d = UDLPNO(source.to_gpu(), reference='qro', auxbasis=AUX, triples=None, **kw,
               E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, T_CUT_PAIRS=.01)
    d.kernel()
    a, b = ue.back_transform(d), ue.back_transform(d, backend='gpu')
    for host, device, dyson in ((cpu, gpu, True), (a, b, 'fixed_t')):
        p, q = ue.Problem(host, sector), ue.Problem(device, sector)
        assert not p.gpu and q.gpu
        for spin in ('alpha', 'beta'):
            space = (ue.pno_space(cpu, spin, sector=sector, cutoff=1e-4) if dyson is True
                     else a.local_space(spin, sector=sector))
            assert space.size < space.sector_size
            x = np.random.default_rng(741).normal(size=(2, space.size))
            for left in (False, True):
                sigma = [obj.action(space, x, left=left) for obj in (p, q)]
                print(spin, dyson, left, 'sigma error', abs(sigma[0]-sigma[1]).max())
                assert_allclose(*sigma, atol=2e-7, rtol=0)
            r, t = [obj.solve(space, 2, method='davidson', dyson=dyson) for obj in (p, q)]
            print(spin, dyson, 'energy error', abs(r.energies-t.energies).max(),
                  'residue error', abs(r.dyson.residue-t.dyson.residue).max())
            assert_allclose(r.energies, t.energies, atol=2e-8, rtol=0)
            assert_allclose(r.dyson.spin_residue, t.dyson.spin_residue, atol=2e-8, rtol=0)
