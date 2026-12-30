"""Four-centre CIM controls, including ordinary PySCF CCSD(T) and ORCA."""
import json

import numpy as np
import pytest
from pyscf import cc, gto, mp, scf

from benchmarks.cim import ice, reference
from benchmarks.cim_orca import DATA
from electrolites.cim import CIM


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _exact(mf, method='ccsd(t)', **opts):
    x = CIM(mf, method, integrals='exact', **opts)
    x.conv_tol, x.conv_tol_normt = 1e-10, 1e-8
    return x


@pytest.mark.parametrize('frozen', [0, 1, 2])
def test_exact_frozen(frozen):
    mf = scf.RHF(gto.M(atom=ice(2), basis='6-31g', verbose=0)).run(conv_tol=1e-13)
    ref = cc.CCSD(mf, frozen=frozen)
    ref.conv_tol, ref.conv_tol_normt = 1e-10, 1e-8
    ref.kernel()
    assert ref.converged
    r = _exact(mf, doi_threshold=0., frozen=frozen).kernel()
    assert len(r.clusters) == len(r.eri_ranks) == 1 and r.eri_ranks[0] > 0
    assert abs(r.parts['t']-ref.ccsd_t()) < 1e-8
    assert abs(r.parts['ccsd']-ref.e_corr) < 1e-8
    assert abs(r.parts['mp2']-mp.MP2(mf, frozen=frozen).kernel()[0]) < 1e-8


def test_exact_zero_distance():
    mf = scf.RHF(gto.M(atom=ice(1), basis='6-31g', verbose=0)).run(conv_tol=1e-12)
    x = _exact(mf, 'mp2', distance=0., frozen=0)
    r = x.kernel()
    assert len(r.clusters) == len(r.eri_ranks) == mf.mol.nelectron//2
    assert not r.outside_pairs and r.parts['dipole'] == 0.
    assert all(len(c.orbitals) == 1 for c in r.clusters)
    full = _exact(mf, 'mp2', doi_threshold=0., frozen=0).kernel()
    assert abs(r.e_corr-full.e_corr) > 1.e-5
    assert len(set(r.eri_ranks+full.eri_ranks)) == 1
    for kw in (dict(integrals='approx'), dict(integrals='exact', auxbasis='cc-pvdz-ri'),
               dict(integrals='exact', ao_cut=.001), dict(integrals='exact', method='dlpno-mp2')):
        with pytest.raises(ValueError):
            CIM(mf, **kw)


@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not _gpu(), reason='needs a GPU'))])
def test_exact_water_dimer(gpu):
    # Fix the reference orbitals when isolating the correlation backend.
    host = reference('ice2', False, conv_tol=1e-11, fitted=False)
    mf = host.to_gpu() if gpu else host
    r = _exact(mf).kernel()
    print('Dimer, retained rank, CCSD(T), terms', r.eri_ranks, r.e_corr, r.parts)
    data = json.loads(DATA.with_name('cim_cc_orca7.json').read_text())
    refs = [a for a in data if a['method'] == 'CCSD(T)' and a['cimthresh'] in ('off', 'default')]
    assert len(refs) == 2 and all(a['normal'] and not a['returncode'] for a in refs)
    assert max(abs(r.e_corr-a['corr']) for a in refs) < 1e-7
    conventional = cc.CCSD(host, frozen=2)
    conventional.conv_tol, conventional.conv_tol_normt = 1.e-10, 1.e-8
    conventional.kernel()
    assert conventional.converged
    assert abs(r.e_corr-conventional.e_corr-conventional.ccsd_t()) < 1e-8
    assert len(r.eri_ranks) == 1 and 0 < r.eri_ranks[0] <= mf.mol.nao*(mf.mol.nao+1)//2


@pytest.mark.skipif(not _gpu(), reason='needs a GPU')
def test_exact_water_dimer_tight_gpu_scf():
    # Repeat the whole calculation on a separately converged determinant.
    mf = reference('ice2', True, conv_tol=1e-13, fitted=False)
    r = _exact(mf).kernel()
    print('Independent GPU SCF, retained rank, CCSD(T), terms', r.eri_ranks, r.e_corr, r.parts)
    assert abs(r.e_corr-(-.43100205629291)) < 1e-8


@pytest.mark.skipif(not _gpu(), reason='needs two GPUs')
def test_two_gpus():
    import cupy
    if cupy.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('needs two GPUs')
    mf = reference('ice3', True, '6-31g', conv_tol=1e-12)
    x = CIM(mf, distance=3.5, auxbasis='cc-pvdz-ri')
    single = x.kernel()
    multi = x.kernel(workers=[0, 1])
    print('GPU devices', cupy.cuda.runtime.getDeviceCount(), 'counts', len(single.clusters),
          'single, dual', single.e_corr, multi.e_corr)
    assert len(single.clusters) == len(multi.clusters) > 1
    assert single.outside_pairs.keys() == multi.outside_pairs.keys()
    assert single.parts['average'] < -1.e-6
    assert abs(single.e_corr-multi.e_corr) < 1e-11
    assert abs(single.parts['average']-multi.parts['average']) < 1e-12


@pytest.mark.skipif(not _gpu(), reason='needs a GPU')
def test_exact_gpu_domains():
    mf = reference('ice3', False, '6-31g', conv_tol=1e-12, fitted=False)
    x = _exact(mf, 'mp2', distance=3.5)
    a = x.kernel()
    b = _exact(mf.to_gpu(), 'mp2', distance=3.5, c_lmo=x.orb.C_lmo).kernel()
    assert len(a.clusters) == len(b.clusters) > 1
    assert a.eri_ranks == b.eri_ranks
    assert a.parts['average'] < -1e-6
    np.testing.assert_allclose([a.e_corr, a.parts['average']], [b.e_corr, b.parts['average']],
                               rtol=0., atol=1e-8)
