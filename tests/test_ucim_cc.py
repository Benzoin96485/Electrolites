"""Spin-resolved UCCSD and projected triples in independent CIM domains."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import ao2mo, cc, df, gto, scf
from pyscf.cc.dfuccsd import UCCSD
from scipy.linalg import block_diag

from benchmarks.ucim_orca import DATA, SYSTEMS
from electrolites import _ucim_cc
from electrolites.cim import CIM
from electrolites.ucim import UCIM

AUX = 'cc-pvdz-ri'
TRIMER = 'He 0 0 0; H 0 0 2.3; He 0 .1 4.6'


def _gpu(n=1):
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() >= n
    except Exception:
        return False


def _tight(solver):
    solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 1e-11, 1e-9, 80
    return solver


def _mf(atom, spin=1, basis='6-31g'):
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0, max_memory=8000)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return mf


def _reference(mf, frozen, ri):
    if ri:
        solver = UCCSD(mf, frozen=frozen)
        solver.with_df = df.DF(mf.mol, AUX)
    else:
        solver = cc.UCCSD(mf, frozen=frozen)
    _tight(solver).kernel()
    assert solver.converged
    return solver


def _literal_triples(t1, t2, g, eps, spin, u):
    """All six indices at once, with both occupied and virtual cyclic sums."""
    no, nv = t1.shape
    o, v = slice(None, no), slice(no, None)
    eo, ev = eps[o], eps[v]
    w = np.einsum('jkae,iecb->ijkabc', t2, g[o, v, v, v])
    w -= np.einsum('imbc,jkma->ijkabc', t2, g[o, o, o, v])
    z = np.einsum('ia,jkbc->ijkabc', t1, g[o, o, v, v])

    def cyclic(x):
        x = x+x.transpose(1, 2, 0, 3, 4, 5)+x.transpose(2, 0, 1, 3, 4, 5)
        return x+x.transpose(0, 1, 2, 4, 5, 3)+x.transpose(0, 1, 2, 5, 3, 4)

    def totals(x):
        return x[:, None, None]+x[:, None]+x

    den = totals(eo)[:, :, :, None, None, None]-totals(ev)
    y = cyclic(w)
    assert np.max(abs(y[den == 0]), initial=0.) < 1e-15
    x = np.divide(y, den, out=np.zeros_like(y), where=den != 0.)
    left = np.einsum('ip,pjkabc->ijkabc', u, x)
    right = np.einsum('ip,pjkabc->ijkabc', u, cyclic(w+z))
    contributions = np.sum(left*right, axis=(3, 4, 5))/36
    count = totals(spin[:no])
    return np.stack([(contributions*(count == k)).sum(axis=(1, 2)) for k in range(4)], axis=1)


def _spin_random():
    rng = np.random.default_rng(57018)
    no, nv = (3, 3), (3, 4)
    o, v = sum(no), sum(nv)
    # One unit gap for each spin. A spin-forbidden virtual sector can
    # nevertheless have the same eigenvalue sum as an occupied sector.
    eps = tuple(np.repeat([-1.+3*s, 3.*s], [no[s], nv[s]]) for s in (0, 1))
    rotation = tuple(np.linalg.qr(rng.normal(size=(n, n)))[0] for n in no)
    b = [rng.normal(scale=.07, size=(n, n, 8)) for n in map(len, eps)]
    b = [x+x.swapaxes(0, 1) for x in b]
    spin = np.r_[np.repeat([0, 1], no), np.repeat([0, 1], nv)]
    order = np.argsort(spin, kind='stable').argsort()
    two = np.stack([block_diag(x, y) for x, y in zip(*(z.T for z in b))])[:, order][:, :, order]
    g = np.einsum('Xpr,Xqs->pqrs', two, two)
    g -= g.swapaxes(2, 3).copy()
    allow = spin[:o, None] == spin[o:]
    a = rng.normal(scale=.04, size=(o, v))*allow
    d = rng.normal(scale=.03, size=(o, o, v, v))*(allow[:, None, :, None] & allow[None, :, None, :])
    d -= d.swapaxes(0, 1).copy()
    d -= d.swapaxes(2, 3).copy()
    expected = _literal_triples(a, d, g, np.concatenate(eps)[order], spin, block_diag(*rotation))
    i, p = no[0], nv[0]
    t1 = a[:i, :p], a[i:, p:]
    t2 = {(0, 0): d[:i, :i, :p, :p], (0, 1): d[:i, i:, :p, p:], (1, 1): d[i:, i:, p:, p:]}
    job = SimpleNamespace(eps=eps, rotation=rotation, nocc=no, max_memory=4000)
    return job, b, t1, t2, expected


@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not _gpu(), reason='needs a GPU'))])
def test_projected_spin_triples_with_forbidden_zero_denominators(gpu):
    xp = np
    if gpu:
        import cupy as xp
    job, b, t1, t2, expected = _spin_random()
    assert min(abs(expected).sum(axis=0)) > 1e-8
    out = _ucim_cc.triples(job, xp, list(map(xp.asarray, b)), list(map(xp.asarray, t1)),
                           {k: xp.asarray(y) for k, y in t2.items()})
    np.testing.assert_allclose(out, expected, rtol=1e-11, atol=1e-17)


def _literal_cluster(x, center, radius):
    """Freeze the complements in the unmodified molecular UCCSD solver.

    Reconstruct all spin-orbital integrals directly from four-center ERIs.
    No production cluster, integral, doubles or triples kernel is used.
    """
    mf = x.mf.copy()
    nodes = np.where(np.linalg.norm(x.centroids-x.centroids[center], axis=1) <= radius)[0]
    f = mf.get_fock()
    coeff, locked, co, cv, eo, ev, rot, spin = [], [], [], [], [], [], [], []
    for z in (0, 1):
        lmo = x.orb[z].lmo
        keep = nodes[x.spin[nodes] == z]-z*x.nactive[0]
        active = lmo[:, keep]
        e, u = np.linalg.eigh(active.T @ f[z] @ active)
        v = mf.mo_coeff[z][:, mf.mo_occ[z] == 0]
        co.append(active @ u)
        cv.append(v)
        eo.extend(e)
        ev.extend(np.diag(v.T @ f[z] @ v))
        rot.append(u)
        spin.extend([z]*len(keep))
        env = np.delete(lmo, keep, axis=1)
        coeff.append(np.hstack([env, co[z], v]))
        locked.append(list(range(env.shape[1])))
    mf.mo_coeff = np.stack(coeff)
    solver = _reference(mf, locked, False)
    no, nv = len(eo), len(ev)
    spin = np.array(spin+sum(([z]*cv[z].shape[1] for z in (0, 1)), []))
    m = np.hstack(co+cv)
    k = ao2mo.kernel(mf.mol, m, compact=False).reshape((no+nv,)*4).transpose(0, 2, 1, 3)
    mask = spin[:, None] == spin
    g = k*(mask[:, None, :, None] & mask[None, :, None])
    g -= g.swapaxes(2, 3).copy()
    t1 = block_diag(*solver.t1)
    # Assemble the two unlike-spin ket orderings independently.
    aa, ab, bb = solver.t2
    t2 = np.zeros((no, no, nv, nv))
    p, q = ab.shape[0], ab.shape[2]
    t2[:p, :p, :q, :q], t2[p:, p:, q:, q:] = aa, bb
    t2[:p, p:, :q, q:] = ab
    t2[p:, :p, q:, :q] = ab.transpose(1, 0, 3, 2)
    t2[p:, :p, :q, q:] = -ab.swapaxes(0, 1)
    t2[:p, p:, q:, :q] = -ab.swapaxes(2, 3)
    u = block_diag(*rot)
    tau = t2+np.einsum('ia,jb->ijab', t1, t1)-np.einsum('ib,ja->ijab', t1, t1)
    direct = g[:no, :no, no:, no:]
    a, b = [np.einsum('ip,jq,pqab->ijab', u, u, z) for z in (tau, direct)]
    pairs = .25*np.sum(a*b, axis=(2, 3))
    triples = _literal_triples(t1, t2, g, np.array(eo+ev), spin, u)
    assert abs(pairs.sum()-solver.e_corr) < 1e-10
    assert abs(triples.sum()-solver.ccsd_t()) < 1e-10
    return nodes, pairs, triples


def test_frozen_complement_cc_and_spin_environment():
    mf = _mf(TRIMER)
    radius = 2.5
    x = _tight(UCIM(mf, 'uccsd(t)', integrals='exact', distance=radius))
    r = x.kernel()
    assert len(x.clusters) == 3 and len(r.outside_pairs) == 4
    assert np.ptp(r.e_occ) > 1e-4
    assert r.parts['average'] < -1e-10
    for i in range(len(x.spin)):
        nodes, pairs, triples = _literal_cluster(x, i, radius)
        pos = np.where(nodes == i)[0][0]
        np.testing.assert_allclose(pairs[pos], r.pairs[i, nodes], atol=1e-10)
        np.testing.assert_allclose(triples[pos], r.triples[i], atol=1e-11)
        if len(nodes) == len(x.spin):
            for (j, k), (mean, count) in r.outside_pairs.items():
                assert count == 1 and abs(mean-pairs[j, k]-pairs[k, j]) < 1e-10
    u = _tight(UCIM(mf, 'uccsd(t)', integrals='exact', distance=radius,
                    c_lmo=[b.lmo for b in x.orb], merge=False)).kernel()
    np.testing.assert_allclose(u.triples, r.triples, atol=1e-13)
    np.testing.assert_allclose(u.pairs, r.pairs, atol=1e-13)
    assert abs(r.e_occ.sum()-r.e_corr) < 1e-13

@pytest.mark.skipif(not _gpu(), reason='needs a GPU')
def test_ucim_cc_gpu_workers_and_truncation():
    mf = _mf(TRIMER)
    opts = dict(method='uccsd(t)', distance=2.5, auxbasis=AUX, virtual_threshold=.035)
    x = _tight(UCIM(mf, **opts))
    r = x.kernel()
    y = _tight(UCIM(mf.to_gpu(), **opts, c_lmo=[b.lmo for b in x.orb]))
    assert len(r.clusters) == 3
    assert any(len(c.atoms) < 3 for c in r.clusters)
    for other in (y.kernel(), y.kernel(workers=[1, 0] if _gpu(2) else [0])):
        np.testing.assert_allclose(other.pairs, r.pairs, atol=1e-10)
        np.testing.assert_allclose(other.triples, r.triples, atol=1e-11)
        assert abs(other.e_corr-r.e_corr) < 1e-10
        assert other.outside_pairs.keys() == r.outside_pairs.keys()

def _closure(r):
    assert abs(r.e_corr-r.e_occ.sum()) < 1e-12
    assert abs(r.e_corr-r.e_ss-r.e_os-sum(r.t_by_spin.values())) < 1e-12
    assert abs(r.e_corr-sum(r.by_spin.values())-r.parts.get('t', 0.)) < 1e-12
    assert abs(r.parts.get('t', 0.)-r.triples.sum()) < 1e-12
    assert np.max(abs(np.diag(r.pairs)), initial=0.) == 0.
    assert r.triples.shape == (len(r.spin), 4)


@pytest.mark.parametrize('ri', [False, True])
@pytest.mark.parametrize('frozen', [0, (1, 2)])
def test_full_cc_channels(frozen, ri):
    mf = _mf(SYSTEMS['nh2'][1])
    opts = dict(auxbasis=AUX) if ri else dict(integrals='exact')
    locked = frozen if frozen == 0 else [list(range(k)) for k in frozen]
    ref = _reference(mf, locked, ri)
    x = _tight(UCIM(mf, 'uccsd(t)', frozen=frozen, threshold=0., **opts))
    r = x.kernel()
    _closure(r)
    assert abs(r.parts['ccsd']-ref.e_corr) < 2e-9
    assert abs(r.parts['t']-ref.ccsd_t()) < 1e-9
    assert all(z < -1e-7 for z in r.by_spin.values())
    assert r.t_by_spin['aaa'] < -1.e-7
    if frozen:
        assert r.t_by_spin['bbb'] == 0.
    else:
        assert r.t_by_spin['bbb'] < -1.e-8
    sd = _tight(UCIM(mf, 'uccsd', frozen=frozen, **opts)).kernel()
    _closure(sd)
    np.testing.assert_allclose(r.pairs, sd.pairs, atol=1e-12)
    assert 't' not in sd.parts and not np.any(sd.triples)
    assert abs(sd.e_corr-r.parts['ccsd']) < 1e-12


@pytest.mark.parametrize('domain', [dict(distance=.75), dict(doi_threshold=0.)])
def test_cc_rhf_limit(domain):
    mol = gto.M(atom=SYSTEMS['h2o'][1], basis='6-31g', verbose=0, max_memory=8000)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    x = _tight(CIM(mf, 'ccsd(t)', auxbasis=AUX, **domain))
    ref = x.kernel()
    y = _tight(UCIM(mf.to_uhf(), 'uccsd(t)', auxbasis=AUX, c_lmo=(x.orb.C_lmo,)*2, **domain))
    r = y.kernel()
    _closure(r)
    for key in ref.parts:
        assert abs(r.parts[key]-ref.parts[key]) < 5e-10
    assert abs(r.t_by_spin['aaa']-r.t_by_spin['bbb']) < 1e-13
    assert abs(r.t_by_spin['abb']-r.t_by_spin['aab']) < 1e-13
    if domain.get('distance'):
        assert 1 < len(x.clusters) == len(y.clusters)
        assert r.parts['average'] < -1e-5
    else:
        assert r.parts['t'] < -1e-5


def test_signed_permutation_and_spin_flip_cc():
    mf = _mf(SYSTEMS['ch2'][1], spin=2)
    x = _tight(UCIM(mf, 'uccsd(t)', auxbasis=AUX))
    r = x.kernel()
    flipped = mf.copy()
    flipped.nelec = mf.nelec[::-1]
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(flipped, key, getattr(mf, key)[::-1].copy())
    perm = np.arange(len(x.spin))[::-1]
    lmo = [a.lmo[:, ::-1]*(-1.)**np.arange(a.lmo.shape[1]) for a in x.orb[::-1]]
    y = _tight(UCIM(flipped, 'uccsd(t)', auxbasis=AUX, c_lmo=lmo))
    result = y.kernel()
    np.testing.assert_allclose(result.pairs, r.pairs[np.ix_(perm, perm)], atol=1e-11)
    np.testing.assert_allclose(result.triples, r.triples[perm, ::-1], atol=1e-12)
    assert result.t_by_spin['bbb'] < -1e-8 and result.t_by_spin['aaa'] == 0.


@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not _gpu(), reason='needs a GPU'))])
def test_one_occupied_spin_and_spectator_cc(gpu):
    host = _mf('H 0 0 0; H 0 0 1.3; H 0 1.4 .1', spin=3)
    ref = _reference(host, 0, False)
    mf = host.to_gpu() if gpu else host
    r = _tight(UCIM(mf, 'uccsd(t)', integrals='exact')).kernel()
    _closure(r)
    assert abs(r.by_spin['aa']-ref.e_corr) < 1e-10
    assert r.by_spin['ab'] == r.by_spin['bb'] == 0.
    assert abs(r.t_by_spin['aaa']-ref.ccsd_t()) < 1e-12
    assert r.t_by_spin['aaa'] < -1.e-10
    zero = UCIM(mf, 'uccsd(t)', auxbasis=AUX, distance=0.).kernel()
    assert zero.e_corr == 0. and zero.e_tot == zero.e_hf
    assert np.all(zero.triples == 0.) and np.all(zero.pairs == 0.)


def test_no_iteration_and_tiny_memory():
    mf = _mf(SYSTEMS['nh2'][1])
    x = _tight(UCIM(mf, 'uccsd(t)', integrals='exact'))
    x.max_cycle = 1
    with pytest.raises(RuntimeError, match='did not converge'):
        x.kernel()
    x.max_cycle = 80
    assert x.kernel().e_corr < -.1
    job, b, t1, t2, _ = _spin_random()
    job.max_memory = 1.
    with pytest.raises(MemoryError, match='Projected'):
        _ucim_cc.triples(job, np, b, t1, t2)


@pytest.mark.parametrize('name', ['nh2', 'ch2'])
def test_non_cim_orca_ccsd_t(name):
    row, = [x for x in json.loads(DATA.read_text())
            if x['name'] == name and x['method'] == 'CCSD(T)' and not x['cim']]
    spin, atom = SYSTEMS[name]
    mf = _mf(atom, spin, basis='cc-pvdz')
    x = _tight(UCIM(mf, 'uccsd(t)', integrals='exact'))
    r = x.kernel()
    _closure(r)
    assert row['normal'] and abs(r.e_hf-row['scf']) < 1e-8
    assert len(x.clusters) == 1
    for k in ('mp2', 'ccsd', 't'):
        assert abs(r.parts[k]-row[k]) < 1.e-7
    assert abs(r.e_corr-row['corr']) < 1.e-7

def test_helium_fci_isolates_the_fit():
    from benchmarks.ucim_fit import helium
    small, _, large = rows = list(helium())
    for row in rows:
        assert max(abs(row['exact_error']), abs(row['fitted_error'])) < 1e-10
    assert abs(small['mp2_change']) < 1e-5
    assert small['cc_change'] < -8e-4
    assert abs(small['vvvv_restored']) < 1e-6
    assert abs(small['vvvv_only']-small['cc_change']) < 5e-6
    assert abs(large['cc_change']) < 2e-6
