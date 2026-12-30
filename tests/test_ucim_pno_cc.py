"""UHF Galerkin CC with independent PySCF and explicit projection controls."""
import numpy as np
import pytest
from pyscf import df, gto, lib, scf
from pyscf.cc.dfuccsd import UCCSD

from electrolites import _ucim_pno_cc as pcc
from electrolites._ucim_dlpno import _mp2
from electrolites.cim import CIM
from electrolites.dlpno_ump2 import exact_options
from electrolites.ucim import UCIM, _integrals

AUX = 'cc-pvdz-ri'
FULL = dict(exact_options(), E_CONVERGENCE=1.e-12, R_CONVERGENCE=1.e-10, MAXITER=130)
CUT = dict(FULL, T_CUT_PNO=1.e-5)
RADICAL = 'N 0 0 0; H .03 .81 .63; H 0 -.79 .65'
CHAIN = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
QUARTET = 'H 0 0 0; H 0 0 1.3; H .5 0 2.3'
PAIRS = (0, 0), (0, 1), (1, 1)


def _gpus():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount()
    except Exception:
        return 0


def _mf(atom=RADICAL, spin=1, gpu=False):
    engine = scf
    if gpu:
        from gpu4pyscf import scf as engine
    mol = gto.M(atom=atom, basis='6-31g', spin=spin, verbose=0)
    mf = engine.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return mf


def _tight(model):
    model.conv_tol, model.conv_tol_normt, model.max_cycle = 1.e-12, 1.e-10, 100
    return model


def _model(mf, method='pno-uccsd', opts=CUT, **kw):
    return _tight(UCIM(mf, method, auxbasis=AUX, dlpno_options=opts, **kw))


def _reference(mf, frozen):
    solver = _tight(UCCSD(mf, frozen=frozen))
    solver.with_df = df.DF(mf.mol, AUX)
    return solver


def _orthogonal_checks(job, eris, t2, new2, cut):
    """Construct each full-domain PNO pair independently by SVD. Compare the
    projected residual with the projection of an already divided update."""
    checks = []
    for (s, t), old, new, buf in zip(PAIRS, t2, new2, (eris.ovov, eris.ovOV, eris.OVOV)):
        u, v = job.rotation[s], job.rotation[t]
        ns, nt = job.nocc[s], job.nocc[t]
        eo, ev = job.eps[s][:ns], job.eps[s][ns:]
        ep, ew = job.eps[t][:nt], job.eps[t][nt:]
        fi, fj = (u**2) @ eo, (v**2) @ ep
        den = eo[:, None, None, None]+ep[:, None, None]-ev[:, None]-ew
        coulomb = np.asarray(buf).reshape(ns, len(ev), nt, len(ew)).transpose(0, 2, 1, 3)
        if s == t:
            coulomb = coulomb-coulomb.swapaxes(2, 3)
        tensor = np.stack([coulomb, old, new-old, (new-old)*den])
        local = np.einsum('ip,jq,wpqab->wijab', u, v, tensor)
        for i in range(ns):
            for j in range(i+1 if s == t else 0, nt):
                k, amp, wrong, raw = local[:, i, j]
                semi = k/(fi[i]+fj[j]-ev[:, None]-ew)
                left, singular, right = np.linalg.svd(semi, full_matrices=False)
                rank = max(2 if s == t else 1, np.count_nonzero(singular**2 >= cut))
                x, y = left[:, :rank], right[:rank].T
                projected = x.T @ raw @ y
                outside = amp-x @ (x.T @ amp @ y) @ y.T
                checks.append([np.linalg.norm(a) for a in (outside, projected, raw, x.T @ wrong @ y)])
    return np.max(checks, axis=0)


def _independent(mf):
    """Use an ordinary molecular DF-UCCSD Jacobi step at the projected solution."""
    x = _model(mf, threshold=0.)
    job, = x.jobs()
    mp = _mp2(job)
    _, b = _integrals(job, np)
    e, t1, doubles, it, res = pcc.amplitudes(job, np, b, mp)
    t2 = tuple(doubles[p] for p in PAIRS)
    rotated = mf.copy()
    rotated.mo_coeff = np.stack([np.column_stack([c[:, :1], act])
                                 for c, act in zip(x.mo_coeff, job.c)])
    cc = _reference(rotated, 1)
    eris = cc.ao2mo()
    for f, eps in zip(eris.fock, job.eps):
        np.testing.assert_allclose(f, np.diag(eps), atol=1.e-7, rtol=0.)
    # Put the independently transformed RI matrix elements on the same
    # stationary reference. Remove only the finite SCF residual.
    eris.focka, eris.fockb = map(np.diag, job.eps)
    eris.fock, eris.mo_energy = (eris.focka, eris.fockb), job.eps
    return x, job, mp, e, tuple(t1), t2, it, res, cc, eris


def test_project_unpreconditioned_residual():
    x, job, mp, e, t1, t2, it, res, cc, eris = _independent(_mf())
    new1, new2 = cc.update_amps(t1, t2, eris)
    assert max(np.linalg.norm(a-b) for a, b in zip(new1, t1)) < 1.e-9
    assert abs(e-cc.energy(t1, t2, eris)) < 1.e-10
    leak, projected, raw, wrong = _orthogonal_checks(job, eris, t2, new2, CUT['T_CUT_PNO'])
    assert leak < 1.e-10 and projected < 1.e-9
    assert raw > 1.e-4 and wrong > 1.e-6
    assert res < 1.e-9 and it > 1
    r = x.kernel()
    assert abs(e+mp.e['pno_trunc']-r.e_corr) < 1.e-11
    assert r.local_clusters[0].cc_iterations == it
    assert r.local_clusters[0].cc_residual < 1.e-9

@pytest.mark.parametrize('atom,spin,core', [(RADICAL, 1, 1), (RADICAL, 1, (2, 1)),
                                            (QUARTET, 3, 0)])
def test_complete_pnos_match_canonical(atom, spin, core):
    mf = _mf(atom, spin)
    x = _model(mf, opts=FULL, frozen=core, threshold=0.)
    r = x.kernel()
    ref = _tight(UCIM(mf, 'uccsd', frozen=core, threshold=0., c_lmo=[o.lmo for o in x.orb],
                      auxbasis=AUX)).kernel()
    assert abs(r.parts['mp2']-ref.parts['mp2']) < 1.e-10
    np.testing.assert_allclose(r.pairs, ref.pairs, rtol=0., atol=5.e-10)
    if spin == 1:
        frozen = core if isinstance(core, int) else [list(range(n)) for n in core]
        solver = _reference(mf, frozen)
        solver.kernel()
        assert solver.converged and abs(r.e_corr-solver.e_corr) < 1.e-8
    else:
        assert r.by_spin['aa'] < -1.e-6 and r.e_os == 0.


def test_restricted_limit():
    mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    restricted = _tight(CIM(mf, 'ccsd', threshold=0., auxbasis=AUX)).kernel()
    u = _model(mf.to_uhf(), opts=FULL, threshold=0.).kernel()
    assert abs(restricted.e_corr-u.e_corr) < 1.e-9
    assert abs(u.by_spin['aa']-u.by_spin['bb']) < 1.e-10


@pytest.mark.parametrize('z', [2.30, 1.95, 1.80, 1.65, 1.55])
def test_broken_symmetry_complete_determinant_space(z):
    mol = gto.M(atom=f'H 0 0 0; H 0 .1 {z}', basis='cc-pvdz', verbose=0)
    dm = np.zeros((2, mol.nao, mol.nao))
    dm[0, 0, 0] = dm[1, mol.nao//2, mol.nao//2] = 1.
    mf = scf.UHF(mol).run(dm, conv_tol=1.e-13)
    assert mf.converged and mf.spin_square()[0] > .6
    x = _model(mf, opts=FULL, threshold=0.)
    r = x.kernel()
    # The reference Fock matrix is from HF, the fluctuation potential is
    # fitted. Restore the one-body Hamiltonian using that *fitted* J and K
    # and diagonalize in every alpha/beta product determinant directly.
    job, = x.jobs()
    factors = np.concatenate([lib.unpack_tril(a) for a in df.DF(mol, AUX).loop()])
    b = [c.T @ factors @ c for c in job.c]
    charge = b[0][:, 0, 0]+b[1][:, 0, 0]
    h = [np.diag(e)-np.einsum('X,Xpq->pq', charge, a)+a[:, :, 0].T @ a[:, :, 0]
         for e, a in zip(job.eps, b)]
    eye = np.eye(mol.nao)
    ham = np.kron(h[0], eye)+np.kron(eye, h[1])
    ham += np.einsum('Xpq,Xrs->prqs', *b).reshape(ham.shape)
    assert abs(r.e_corr-(np.linalg.eigvalsh(ham)[0]-ham[0, 0])) < 1.e-10
    assert r.e_ss == 0. and r.e_os < 0.
    assert np.linalg.norm(x.centroids[0]-x.centroids[1]) > 1.


def _closure(r):
    assert r.pair_components.keys() == {'projected_ccsd', 'pno_trunc', 'inner_dipole', 'outer_dipole'}
    np.testing.assert_allclose(sum(r.pair_components.values()), r.pairs, atol=1.e-13, rtol=0.)
    assert abs(r.e_occ.sum()-r.e_corr) < 1.e-12
    assert abs(sum(r.by_spin.values())+r.triples.sum()-r.e_corr) < 1.e-12
    assert abs(r.parts['ccsd']+r.parts['average']+r.parts['dipole']-r.pairs.sum()) < 1.e-12


def test_truncated_multicluster_and_disjoint_corrections():
    mf = _mf(CHAIN)
    x = _model(mf, distance=1.95)
    r = x.kernel()
    _closure(r)
    assert len(r.clusters) > 1 and r.outside_pairs
    assert r.pair_components['pno_trunc'].sum() < -1.e-8
    assert abs(r.parts['ccsd']-r.parts['mp2']) > .001
    assert all(c.cc_iterations > 1 for c in r.local_clusters)
    opts = dict(CUT, T_CUT_DO_IJ=.1, T_CUT_PRE=.01, T_CUT_DO=.01)
    z = _model(mf, opts=opts, distance=1.95, distant='dipole')
    rr = z.kernel()
    _closure(rr)
    assert len(rr.clusters) > 1 and not rr.outside_pairs
    inner, outer = (rr.pair_components[k] for k in ('inner_dipole', 'outer_dipole'))
    assert inner.sum() < 0. and outer.sum() < 0.
    np.testing.assert_array_equal(inner[~z.near], 0.)
    np.testing.assert_array_equal(outer[z.near], 0.)
    mp2 = _model(mf, 'dlpno-ump2', opts=opts, distance=1.95, distant='dipole',
                 c_lmo=[o.lmo for o in z.orb]).kernel()
    for key in ('pno_trunc', 'inner_dipole', 'outer_dipole'):
        np.testing.assert_allclose(rr.pair_components[key], mp2.pair_components[key], atol=1.e-13)
    assert abs(rr.parts['mp2']-mp2.parts['mp2']) < 1.e-12


def test_spin_flip_and_signed_lmos():
    mf = _mf()
    x = _model(mf, distance=.85)
    r = x.kernel()
    assert len(r.clusters) > 1
    flipped = mf.copy()
    flipped.nelec = mf.nelec[::-1]
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(flipped, key, getattr(mf, key)[::-1].copy())
    loc = [o.lmo[:, ::-1].copy() for o in x.orb[::-1]]
    loc[0][:, ::2] *= -1.
    y = _model(flipped, domains=x.near[::-1, ::-1], c_lmo=loc, distant=x.distant)
    q = y.kernel()
    np.testing.assert_allclose(q.pairs, r.pairs[::-1, ::-1], atol=1.e-10, rtol=0.)
    for k, v in q.pair_components.items():
        np.testing.assert_allclose(v, r.pair_components[k][::-1, ::-1], atol=1.e-10, rtol=0.)


def test_empty_and_all_screened_clusters():
    mf = _mf('H 0 0 0')
    r = _model(mf).kernel()
    _closure(r)
    assert r.e_corr == 0. and r.local_clusters[0].cc_iterations == 0
    mf = _mf(QUARTET, 3)
    opts = dict(CUT, T_CUT_DO_IJ=1.e3, T_CUT_PRE=1.e3)
    r = _model(mf, opts=opts, threshold=0.).kernel()
    _closure(r)
    assert not r.local_clusters[0].ranks and len(r.local_clusters[0].distant) == 3
    assert r.pair_components['projected_ccsd'].sum() == 0.
    assert abs(r.pair_components['inner_dipole'].sum()-r.e_corr) < 1.e-12 and r.e_corr < 0.


def test_reject_inconsistent_settings_and_nonconvergence():
    mf = _mf()
    for kw in (dict(T_CUT_MKN=1.e-3), dict(F_CUT=1.e-6), dict(FIT_POPULATION='mulliken')):
        with pytest.raises(ValueError, match='PNO-UCCSD'):
            _model(mf, opts=kw)
    with pytest.raises(ValueError, match='method'):
        _model(mf, method='dlpno-uccsd')
    x = _model(mf)
    x.max_cycle = 1
    with pytest.raises(RuntimeError, match='PNO-UCCSD.*did not converge'):
        x.kernel()


def test_recheck_extrapolated_vector(monkeypatch):
    def fake_diis(eng, step, energy, t1, q, *args):
        return energy(t1, q), True, 1, 0., t1, q

    monkeypatch.setattr(pcc.cf, '_solve', fake_diis)
    with pytest.raises(RuntimeError, match='final iterate did not converge'):
        _model(_mf()).kernel()


@pytest.mark.skipif(not _gpus(), reason='needs a GPU')
def test_pno_cc_gpu_and_worker():
    mf = _mf(CHAIN)
    x = _model(mf, distance=1.95)
    r = x.kernel()
    y = _model(mf.to_gpu(), distance=1.95, c_lmo=[v.lmo for v in x.orb])
    for other in (y.kernel(), y.kernel(workers=[1, 0] if _gpus() >= 2 else [0])):
        _closure(other)
        np.testing.assert_allclose(other.pairs, r.pairs, atol=1.e-10, rtol=0.)
        assert sum(c.gpu_stats['pairs'] for c in other.local_clusters) > 0
        assert all(c.cc_iterations > 1 for c in other.local_clusters)
        assert max(c.cc_residual for c in other.local_clusters) < 1.e-8
