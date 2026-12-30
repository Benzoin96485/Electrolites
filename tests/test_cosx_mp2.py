"""All-electron and frozen-core response with separate J and MP2 fits."""
import numpy as np
import pytest
from pyscf import df, gto
from pyscf.mp import dfmp2, dfump2

from electrolites.cosx import cosx
from electrolites.cosx_mp2 import cosx_mp2

WATER = 'O .01 .02 .03; H .8 0 .6; H -.7 .01 .6'
NH2 = 'N 0 0 .14; H 0 .80 -.49; H .05 -.80 -.50'
AUX = 'def2-svp-ri'


def _mol(spin):
    return gto.M(atom=NH2 if spin else WATER, basis='6-31g', spin=spin, verbose=0)


def _reference(mol, mode='variational', gpu=False, field=None, uhf=False):
    mf = mol.UHF() if mol.spin or uhf else mol.RHF()
    if gpu:
        mf = mf.to_gpu()
    if mode == 'exact':
        mf = mf.density_fit('def2-universal-jfit', only_dfj=True)
    else:
        mf = cosx(mf, level=0, final_level=1, fit_ovlp=mode,
                  tol=1e-13, relative_tol=True)
    if field is not None:
        h = mf.get_hcore() + field
        mf.get_hcore = lambda *args: h
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('spin,mode,frozen', [(0, 'variational', 1),
                                              (1, 'variational', 1),
                                              (0, 'symmetric', 0),
                                              (1, 'none', 0),
                                              (0, 'exact', 0),
                                              (1, 'exact', 1)])
def test_cpu_total_gradient_and_density(spin, mode, frozen):
    mol = _mol(spin)
    mf = _reference(mol, mode)
    pt = cosx_mp2(mf, AUX, frozen=frozen, blocksize=17)
    assert pt.residual < 1e-10
    assert np.max(abs(pt.gradient.sum(axis=0))) < 1e-10
    assert abs(pt.e_corr - pt.e_os - pt.e_ss) < 1e-14
    assert abs(pt.e_tot - mf.e_tot - pt.e_corr) < 2e-14
    assert np.max(abs(np.einsum('sij,ji->s', pt.dm1, mf.get_ovlp())
                      - mol.nelec)) < 1e-10
    assert np.max(abs(pt.dm1 - pt.dm1.transpose(0, 2, 1))) < 1e-12
    # Same canonical orbitals, independent PySCF RI-MP2 implementation.
    bare = mf.undo_df() if mode == 'exact' else mf.undo_cosx()
    pyscf_mp = (dfump2.DFUMP2 if spin else dfmp2.DFMP2)(bare, frozen=frozen)
    pyscf_mp.with_df = df.DF(mol, AUX)
    pyscf_mp.kernel()
    assert abs(pyscf_mp.e_corr_ss - pt.e_ss) < 1e-10
    assert abs(pyscf_mp.e_corr_os - pt.e_os) < 1e-10

    def value(m, field=None):
        ref = _reference(m, mode, field=field)
        return cosx_mp2(ref, AUX, frozen=frozen, with_grad=False).e_tot

    x = mol.atom_coords()
    t = np.zeros_like(x)
    t[0, 2] = 1.
    for h in (1e-3, 5e-4):
        fd = (value(mol.set_geom_(x + h * t, 'Bohr', inplace=False))
              - value(mol.set_geom_(x - h * t, 'Bohr', inplace=False))) / (2 * h)
        assert abs(fd - pt.gradient[0, 2]) < 3e-7
    # A separate check of the relaxed density, without changing any grid.
    w = mol.intor('int1e_r')[2]
    h = 2e-5
    fd = (value(mol, h * w) - value(mol, -h * w)) / (2 * h)
    assert abs(fd - np.sum(pt.dm1 * w)) < 3e-6


def test_cpu_independent_order_and_spin_limit():
    mol = _mol(0)
    mf = _reference(mol)
    r = cosx_mp2(mf, AUX, frozen=1)
    u = cosx_mp2(_reference(mol, uhf=True), AUX, frozen=1)
    assert np.max(abs(r.gradient - u.gradient)) < 1e-7
    assert np.max(abs(r.dm1 - u.dm1)) < 1e-7
    i = np.random.default_rng(88).permutation(mol.nao)
    mf.mo_coeff = mf.mo_coeff[:, i]
    mf.mo_energy, mf.mo_occ = mf.mo_energy[i], mf.mo_occ[i]
    q = cosx_mp2(mf, AUX, frozen=1)
    assert abs(q.e_corr - r.e_corr) < 1e-13
    assert np.max(abs(q.gradient - r.gradient)) < 1e-11
    assert np.max(abs(q.dm1 - r.dm1)) < 1e-11


def test_cpu_input_guards():
    mol = _mol(0)
    for mf in (mol.RHF(), cosx(mol.RKS(xc='pbe0')), mol.RHF().density_fit()):
        with pytest.raises(TypeError):
            cosx_mp2(mf, AUX)
    with pytest.raises(ValueError):
        cosx_mp2(cosx(mol.RHF()), AUX)
    mf = _reference(mol)
    for kw in (dict(frozen=5), dict(frozen=-1), dict(frozen=True),
               dict(frozen=[0, 1]), dict(blocksize=0)):
        with pytest.raises(ValueError):
            cosx_mp2(mf, AUX, **kw)
    mf.max_memory = .01
    with pytest.raises(MemoryError):
        cosx_mp2(mf, AUX)
    mf.max_memory = 4000
    mf.mo_energy[1] = mf.mo_energy[0]
    with pytest.raises(ValueError, match='frozen-core'):
        cosx_mp2(mf, AUX, frozen=1)
    with pytest.raises(ValueError, match='canonical'):
        cosx_mp2(mf, AUX)


def _gpu():
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason='needs CUDA')
@pytest.mark.parametrize('spin,frozen', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_gpu_canonical_ri_mp2(spin, frozen):
    import electrolites
    from gpu4pyscf.mp.dfmp2 import DFMP2
    from gpu4pyscf.mp.dfump2 import DFUMP2
    electrolites.enable('dfmp2_grad')
    mol = _mol(spin)
    ref = cosx_mp2(_reference(mol), AUX, frozen=frozen)
    mf = _reference(mol, gpu=True)
    pt = (DFUMP2 if spin else DFMP2)(mf, auxbasis=AUX, frozen=frozen)
    pt.kernel()
    assert abs(pt.e_corr - ref.e_corr) < 1e-8
    assert abs(pt.e_corr_os - ref.e_os) < 1e-8
    assert abs(pt.e_corr_ss - ref.e_ss) < 1e-8
    assert np.max(abs(pt.Gradients().kernel() - ref.gradient)) < 2e-7
