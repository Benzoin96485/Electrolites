"""Separate-spin DLPNO-UMP2 clusters, including omitted occupied orbitals."""
import json
import pickle

import numpy as np
import pytest
from pyscf import df, gto, scf
from pyscf.mp.dfump2 import DFUMP2

from benchmarks.ucim_dlpno_orca import DATA
from benchmarks.ucim_orca import SYSTEMS
from electrolites.cim import CIM
from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options
from electrolites.ucim import UCIM
from electrolites._ucim_dlpno import _mp2

AUX = 'cc-pvdz-ri'
TIGHT = dict(E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-10, MAXITER=150)
FULL = dict(exact_options(), **TIGHT)
TRUNC = dict(T_CUT_PNO=1e-5, **TIGHT)
CHAIN = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
NH2 = 'N 0 0 0; H .03 .81 .63; H 0 -.79 .65'


def _gpus():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount()
    except Exception:
        return 0


def _mf(atom=CHAIN, spin=1, basis='6-31g', gpu=False):
    engine = scf
    if gpu:
        from gpu4pyscf import scf as engine
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    mf = engine.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def chain():
    return _mf()


@pytest.fixture(scope='module')
def radical():
    return _mf(NH2, basis='cc-pvdz')


def _model(mf, opts=FULL, **kw):
    return UCIM(mf, 'dlpno-ump2', dlpno_options=opts, auxbasis=AUX, **kw)


def _closure(r):
    np.testing.assert_allclose(sum(r.pair_components.values()), r.pairs, rtol=0., atol=1e-13)
    np.testing.assert_array_equal(r.pairs.diagonal(), 0.)
    assert abs(r.e_occ.sum()-r.e_corr) < 1e-12
    assert abs(r.e_os+r.e_ss-r.e_corr) < 1e-12
    assert abs(r.pair_components['outer_dipole'].sum()-r.parts['dipole']) < 1e-12
    assert len(r.local_clusters) == len(r.clusters)


@pytest.mark.parametrize('core', [1, (2, 1), (0, 2)])
def test_single_cluster_full_ri(radical, core):
    frozen = core if isinstance(core, int) else [list(range(n)) for n in core]
    ref = DFUMP2(radical, frozen=frozen)
    ref.with_df = df.DF(radical.mol, AUX)
    ref.kernel()
    r = _model(radical, frozen=core, threshold=0.).kernel()
    _closure(r)
    assert len(r.clusters) == 1
    assert abs(r.e_os-ref.e_corr_os) < 1e-8
    assert abs(r.e_ss-ref.e_corr_ss) < 1e-8
    assert abs(r.pair_components['pno_trunc']).max() < 1e-13
    assert not r.local_clusters[0].distant


def test_single_cluster_truncated_d05(radical):
    x = _model(radical, TRUNC, threshold=0.)
    r = x.kernel()
    _closure(r)
    ref = DLPNO_UMP2(radical, auxbasis=AUX, frozen_core=1,
                     c_lmo=[v.lmo for v in x.orb], **TRUNC)
    ref.kernel()
    ledger = r.local_clusters[0]
    assert ledger.ranks == {key: d.t.shape for key, d in zip(ref.selection.pairs, ref.pair)}
    assert any(a < ledger.sizes[key][0] for key, (a, b) in ledger.ranks.items())
    assert r.pair_components['pno_trunc'].sum() < -1e-6
    for label, e in r.by_spin.items():
        assert abs(e-ref.spin_components[label]['corr']) < 1e-11
    for key, label in zip(('iterated', 'pno_trunc', 'inner_dipole'), ('pairs', 'pno_trunc', 'dipole')):
        assert abs(r.pair_components[key].sum()-ref.e[label]) < 1e-11


@pytest.mark.parametrize('domain', [dict(distance=1.95), dict(doi_threshold=.005)])
def test_full_pnos_recover_every_cluster(chain, domain):
    x = _model(chain, **domain)
    r = x.kernel()
    _closure(r)
    ref = UCIM(chain, auxbasis=AUX, c_lmo=[v.lmo for v in x.orb], **domain).kernel()
    assert len(x.clusters) > 1
    np.testing.assert_allclose(r.pairs, ref.pairs, rtol=0., atol=3e-11)
    assert ref.outside_pairs.keys() == r.outside_pairs.keys()
    # Freeze the cluster, serialize and examine both *parent* projectors.
    job = pickle.loads(pickle.dumps(x.jobs()[0]))
    mp = _mp2(job)
    assert sum(job.nocc) < sum(mp.nocc) == chain.mol.nelectron
    for s, o in enumerate(mp.orb):
        assert o.n == job.nocc[s]
        occ = chain.mo_coeff[s][:, chain.mo_occ[s] > 0]
        np.testing.assert_allclose(occ.T @ mp.s @ o.p, 0., atol=1e-10)
    if x.distance:
        assert r.parts['average'] < 0. and r.parts['dipole'] == 0.
    else:
        assert r.parts['average'] == 0. and r.parts['dipole'] < 0.


def test_inside_and_outside_dipoles_are_disjoint(chain):
    opts = dict(TRUNC, T_CUT_DO_IJ=.1, T_CUT_PRE=.01)
    x = _model(chain, opts, distance=1.95, distant='dipole')
    r = x.kernel()
    _closure(r)
    inner, outer = (r.pair_components[k] for k in ('inner_dipole', 'outer_dipole'))
    assert inner.sum() < 0. and outer.sum() < 0.
    np.testing.assert_array_equal(inner[~x.near], 0.)
    np.testing.assert_array_equal(outer[x.near], 0.)
    drop = _model(chain, opts, domains=x.near, c_lmo=[o.lmo for o in x.orb]).kernel()
    np.testing.assert_allclose(drop.pairs, r.pairs-outer, atol=1e-13, rtol=0.)
    assert not drop.outside_pairs and drop.parts['dipole'] == 0.


def test_signed_permutation_and_explicit_clusters(chain):
    x = _model(chain, TRUNC, distance=1.95)
    r = x.kernel()
    rng = np.random.default_rng(285)
    perm = [rng.permutation(n) for n in x.nactive]
    idx = np.r_[perm[0], x.nactive[0]+perm[1]]
    localized = [a.lmo[:, p]*rng.choice([-1., 1.], size=len(p)) for a, p in zip(x.orb, perm)]
    y = _model(chain, TRUNC, c_lmo=localized, domains=x.near[np.ix_(idx, idx)],
               merge=False, distant='average')
    s = y.kernel(workers=2)
    _closure(s)
    assert len(r.clusters) < len(s.clusters)
    for k, block in r.pair_components.items():
        np.testing.assert_allclose(s.pair_components[k], block[np.ix_(idx, idx)], rtol=0., atol=2e-11)


@pytest.mark.parametrize('grid', [(25, 50), (20, 38)])
def test_outer_and_inner_overlap_tables(chain, monkeypatch, grid):
    from electrolites.dlpno import reference_cpu
    original, calls = reference_cpu.compute_doi, []

    def record(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(reference_cpu, 'compute_doi', record)
    x = _model(chain, dict(TRUNC, DOI_GRID=grid), threshold=.005)
    r = x.kernel()
    assert len(r.clusters) > 1 and calls == ([grid] if grid == x.doi_grid else [grid, x.doi_grid])
    for job in x.jobs():
        mp = _mp2(job)
        fresh = DLPNO_UMP2._domain_overlaps(mp)
        for a, b in zip(mp.cluster_overlaps, fresh):
            np.testing.assert_allclose(a, b, rtol=0., atol=2e-12)


def test_broken_symmetry():
    mol = gto.M(atom='H 0 0 0; H 0 .1 2.3', basis='cc-pvdz', verbose=0)
    dm = np.zeros((2, mol.nao, mol.nao))
    dm[0, 0, 0] = dm[1, mol.nao//2, mol.nao//2] = 1.
    mf = scf.UHF(mol).run(dm, conv_tol=1e-13)
    assert mf.converged and mf.spin_square()[0] > .8
    x = _model(mf, threshold=0.)
    r = x.kernel()
    assert abs(r.e_corr-UCIM(mf, threshold=0., auxbasis=AUX).kernel().e_corr) < 1e-10
    assert r.e_ss == 0. and r.e_os < -1e-8
    assert np.linalg.norm(x.centroids[1]-x.centroids[0]) > 2.


def test_closed_shell_limit():
    atom = [('He', (0., 0., z)) for z in (0., 1.85, 3.8, 5.7)]
    mf = scf.RHF(gto.M(atom=atom, basis='cc-pvdz', verbose=0)).run(conv_tol=1e-13)
    rhf = CIM(mf, distance=2.2, auxbasis=AUX)
    ref = rhf.kernel()
    r = _model(mf.to_uhf(), distance=2.2, c_lmo=(rhf.orb.C_lmo,)*2).kernel()
    assert abs(r.by_spin['aa']-r.by_spin['bb']) < 1e-12
    assert abs(r.e_corr-ref.e_corr) < 1e-10


@pytest.mark.parametrize('atom,spin,basis', [('H 0 0 0', 1, 'sto-3g'), ('He 0 0 0', 0, 'sto-3g'),
                                             ('H 0 0 0;H 0 0 1.3;H .5 0 2.3', 3, '6-31g')])
def test_small_spin_spaces(atom, spin, basis):
    mf = _mf(atom, spin, basis)
    r = _model(mf, threshold=0.).kernel()
    _closure(r)
    if spin == 3:
        ref = UCIM(mf, threshold=0., auxbasis=AUX).kernel()
        assert abs(r.e_corr-r.by_spin['aa']) < 1e-14 and r.e_corr < -1e-6
        assert abs(r.e_corr-ref.e_corr) < 1e-10
    else:
        assert r.e_corr == 0. and r.e_tot == mf.e_tot


@pytest.mark.parametrize('name', ['nh2', 'ch2', 'h2o'])
def test_one_cluster_native_uhf_controls(name):
    # A failed CIM driver is not an energy oracle, even with return code zero.
    data = [row for row in json.loads(DATA.read_text()) if row['method'] == 'DLPNO-MP2'
            and row['name'] == name and row['reference'] == 'UHF' and not row['cim']]
    ref, = [row for row in data if row.get('control', 'normal') == 'normal']
    assert ref['normal'] and ref['returncode'] == 0
    spin, atom = SYSTEMS[name]
    mf = _mf(atom, spin, 'cc-pvdz')
    r = _model(mf, TIGHT, threshold=0.).kernel()
    assert abs(r.e_hf-ref['scf']) < 1.e-8
    assert abs(r.e_corr-ref['corr']) < 8.e-8
    for key, e in r.by_spin.items():
        assert abs(e-ref['iterated'][key]-ref['trunc'][key]) < 8.e-8
    if name == 'h2o':
        no, = [row for row in data if row['control'] == 'nopno']
        other = _model(mf, dict(TIGHT, T_CUT_PNO=0.), threshold=0.).kernel()
        assert r.e_corr-other.e_corr > 2.e-4
        assert abs((r.e_corr-other.e_corr)-(ref['corr']-no['corr'])) < 1.e-8
        # An odd-dimensional antisymmetric semicanonical amplitude has a
        # null direction. Coupling to other pairs can still populate it.
        low = _model(mf, dict(TIGHT, T_CUT_PNO=1e-12), threshold=0.).kernel()
        assert abs(low.pair_components['pno_trunc'].sum()) < 1e-11
        assert max(n for (s, t, i, j), (n, m) in low.local_clusters[0].ranks.items() if s == t) < 19
        assert low.e_ss-other.e_ss > 8e-5
        assert abs(low.e_os-other.e_os) < 1e-10
        isolated = [_model(mf, dict(TIGHT, T_CUT_PNO=cut, F_CUT=1e4), threshold=0.).kernel()
                    for cut in (0., 1e-12)]
        assert abs(isolated[0].e_corr-isolated[1].e_corr) < 1e-11


def test_validation(chain):
    for kw in (dict(ao_cut=1e-6), dict(virtual_threshold=.001), dict(integrals='exact'),
               dict(pno='bad'), dict(dlpno_options=[]), dict(gpu_memory=0.),
               dict(gpu_memory=256.), dict(dlpno_options=dict(T_CUT_PNO_CORE_SCALE=.01))):
        with pytest.raises(ValueError):
            UCIM(chain, 'dlpno-ump2', **kw).build()
    with pytest.raises(KeyError, match='c_ss'):
        _model(chain, dict(c_ss=.5))
    with pytest.raises(ValueError, match='PNO options'):
        UCIM(chain, 'ump2', pno='normal')
    with pytest.raises(RuntimeError, match='did not converge'):
        _model(chain, dict(TRUNC, MAXITER=1)).kernel()
    job = _model(chain).jobs()[0]
    job.local = None
    with pytest.raises(ValueError, match='local reference'):
        job.solve()
    with pytest.raises(NotImplementedError, match='canonical MP2'):
        _model(chain).response()


@pytest.mark.skipif(not _gpus(), reason='needs a GPU')
def test_native_gpu_and_worker(chain):
    gpu = _mf(gpu=True)
    x = _model(gpu, TRUNC, distance=1.95, gpu_memory=256)
    r = x.kernel()
    _closure(r)
    assert len(x.clusters) > 1 and x.gpu
    assert sum(cluster.gpu_stats['pairs'] for cluster in r.local_clusters) > 0
    assert sum(cluster.gpu_stats['integral_blocks'] for cluster in r.local_clusters) > 0
    y = _model(chain, TRUNC, distance=1.95).kernel()
    assert abs(r.e_corr-y.e_corr) < 1e-8
    s = x.kernel(workers=[0, 1] if _gpus() >= 2 else [0])
    np.testing.assert_allclose(s.pairs, r.pairs, rtol=0., atol=1e-12)


@pytest.mark.skipif(not _gpus(), reason='needs a GPU')
def test_single_electron_native_gpu():
    # Direct GPU4PySCF avoids conversion of PySCF's CPU-only UHF.HF1e.
    mf = _mf('H 0 0 0', gpu=True)
    r = _model(mf, threshold=0.).kernel()
    _closure(r)
    assert r.e_corr == 0. and not r.local_clusters[0].ranks
