"""Only the discontinuous paired meta-GGA virtual potential blocks response."""
import pytest
from pyscf import dft, gto

from benchmarks import dlpno_ump2_second as f
from electrolites import mp2_polar
from electrolites._paired_tau import virtual_jump

H2 = 'H .1 0 -.1; H .03 .02 .68'


def reference(xc, unrestricted, gpu=False):
    mol = gto.M(atom=H2, basis='6-31g', verbose=0)
    mf = (dft.UKS if unrestricted else dft.RKS)(mol, xc=xc)
    if gpu:
        mf = mf.to_gpu()
    mf.grids.level = 0
    mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-12)
    assert mf.converged
    return mf


@pytest.mark.parametrize('xc', ['tpssh', 'tpss', 'revtpss', 'pbe,tpss'])
@pytest.mark.parametrize('spin', [False, True])
def test_jump(xc, spin):
    mf = reference(xc, spin)
    assert virtual_jump(mf) > 1.e-4
    with pytest.raises(NotImplementedError, match='tau_W'):
        mp2_polar.polarizability(mf, auxbasis=f.AUX)


@pytest.mark.parametrize('xc', ['pbe0', 'm06-2x', 'r2scan', 'tpss,'])
def test_smooth(xc):
    mp = f.solve(atom=H2, spin=0, xc=xc, grid=0, frozen=False, full=True)
    assert virtual_jump(mp.mf) < 1.e-8
    _, err, dipole = f.check(mp, step=.0003)
    assert err.max() < 1.e-5
    assert dipole < 1.e-6


def test_stationary():
    mp = f.solve(atom=H2, spin=0, xc='tpssh', grid=0, frozen=False, full=True)
    for call in (mp.field_hessian, mp.dipole, mp.nuc_grad_method().kernel):
        with pytest.raises(NotImplementedError, match='tau_W'):
            call()


@pytest.mark.parametrize('spin', [False, True])
def test_gpu(spin):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires CUDA')
    mf = reference('tpssh', spin, gpu=True)
    assert virtual_jump(mf) > 1.e-4
    with pytest.raises(NotImplementedError, match='tau_W'):
        mp2_polar.polarizability(mf, auxbasis=f.AUX)
    assert virtual_jump(reference('r2scan', spin, gpu=True)) < 1.e-8
