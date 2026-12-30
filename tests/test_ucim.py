"""Spin-orbital CIM against explicit AO transformations and public UMP2."""
import numpy as np
import pytest
from pyscf import ao2mo, df, gto, mp, scf
from pyscf.mp.dfump2 import DFUMP2
from scipy.linalg import block_diag

from benchmarks.ucim_orca import SYSTEMS
from electrolites.cim import CIM
from electrolites.ucim import UCIM

AUX = 'cc-pvdz-ri'


def _gpu(n=1):
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() >= n
    except Exception:
        return False


def _mf(atom, spin=1, basis='6-31g', gpu=False):
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0, max_memory=8000)
    engine = scf
    if gpu:
        from gpu4pyscf import scf as engine
    mf = engine.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def radical():
    return _mf(SYSTEMS['nh2'][1], basis='cc-pvdz')


@pytest.fixture(scope='module')
def chain():
    # The pair on x is shared by identical clusters on y and by a
    # different cluster on H that additionally contains the farthest He.
    atom = [('He', (1.8, 0, 0)), ('He', (-1.8, 0, 0)), ('He', (0, 1.2, 0)),
            ('He', (0, -1.2, 0)), ('H', (0, 0, 1.3)), ('He', (0, 0, 3.))]
    return _mf(atom)


def _closure(r):
    np.testing.assert_allclose(np.diag(r.pairs), 0., atol=1e-18)
    assert abs(r.e_corr-r.e_ss-r.e_os) < 1e-12
    assert abs(r.e_corr-sum(r.by_spin.values())) < 1e-12
    assert abs(r.e_occ.sum()-r.e_corr) < 1e-12
    assert abs(r.e_tot-r.e_hf-r.e_corr) < 1e-12


@pytest.mark.parametrize('frozen', [0, 1, (2, 1)])
@pytest.mark.parametrize('exact', [False, True])
def test_ump2_complete(radical, frozen, exact):
    locked = frozen if isinstance(frozen, int) else [list(range(n)) for n in frozen]
    if exact:
        ref = mp.UMP2(radical, frozen=locked)
        opts = {'integrals': 'exact'}
    else:
        ref = DFUMP2(radical, frozen=locked)
        ref.with_df = df.DF(radical.mol, AUX)
        opts = {'auxbasis': AUX}
    ref.kernel()
    x = UCIM(radical, threshold=0., frozen=frozen, **opts)
    r = x.kernel()
    _closure(r)
    assert len(x.clusters) == 1
    assert len(r.eri_ranks) == int(exact)
    assert not r.outside_pairs and r.parts['dipole'] == 0.
    assert abs(r.e_os-ref.e_corr_os) < 1e-8
    assert abs(r.e_ss-ref.e_corr_ss) < 1e-8
    assert max(r.by_spin.values()) < -1e-5
    np.testing.assert_allclose(r.pairs, r.pairs.T, atol=1e-14)


def _literal(x, exact):
    """Full spin-orbital AO2MO for each unmerged domain. Keep forbidden
    spin combinations as explicit zeros. Do not use Job, production factors,
    near masks, pair kernels, or quasi-canonical rotations."""
    mol, f = x.mf.mol, x.mf.get_fock()
    loc = [orb.lmo for orb in x.orb]
    n = [z.shape[1] for z in loc]
    virt = [x.mf.mo_coeff[z][:, x.mf.mo_occ[z] == 0] for z in (0, 1)]
    v = np.hstack(virt)
    sv = np.repeat([0, 1], [z.shape[1] for z in virt])
    ev = np.concatenate([np.diag(z.T @ a @ z) for z, a in zip(virt, f)])
    fit = df.DF(mol, AUX)
    dist = np.linalg.norm(x.centroids[:, None]-x.centroids[None], axis=-1)
    pairs = np.zeros_like(dist)
    samples = {}
    for i in range(sum(n)):
        ix = np.flatnonzero(dist[i] <= x.distance)
        so = (ix >= n[0]).astype(int)
        cm = [loc[s][:, ix[so == s]-s*n[0]] for s in (0, 1)]
        eig = [np.linalg.eigh(z.T @ a @ z) for z, a in zip(cm, f)]
        eo, u = np.concatenate([p[0] for p in eig]), block_diag(*[p[1] for p in eig])
        o = np.hstack(cm) @ u
        mo = o, v, o, v
        eri = ao2mo.general(mol, mo, compact=False) if exact else fit.ao2mo(mo, compact=False)
        g = eri.reshape(len(ix), len(sv), len(ix), len(sv)).transpose(0, 2, 1, 3)
        same = so[:, None] == sv
        g = g*(same[:, None, :, None] & same[None, :, None, :])
        g -= g.swapaxes(2, 3).copy()
        gap = eo[:, None]-ev
        d = gap[:, None, :, None]+gap[None, :, None, :]
        g, t = (np.einsum('ip,jq,pqab->ijab', u, u, y, optimize=True) for y in (g, g/d))
        p = .25*np.sum(g*t, axis=(2, 3))
        pairs[i, ix] = p[ix == i][0]
        for a, j in enumerate(ix):
            for b, k in enumerate(ix):
                if j < k and dist[j, k] > x.distance:
                    samples.setdefault((j, k), []).append(p[a, b]+p[b, a])
    return pairs, samples


@pytest.mark.parametrize('exact', [False, True])
def test_unequal_spin_domains_and_environment(chain, exact):
    opts = {'integrals': 'exact'} if exact else {'auxbasis': AUX}
    x = UCIM(chain, distance=2.5, **opts)
    r = x.kernel()
    _closure(r)
    p, samples = _literal(x, exact)
    assert len(r.clusters) < len(x.spin)
    assert np.max(abs(p-p.T)) > 1e-12
    assert any(len(v) >= 3 and np.ptp(v) > 1e-14 for v in samples.values())
    assert samples.keys() == r.outside_pairs.keys()
    assert abs(r.parts['mp2']-p.sum()) < 1e-10
    np.testing.assert_allclose(r.pairs[x.near], p[x.near], atol=1e-10, rtol=0)
    for (j, k), values in samples.items():
        mean, count = r.outside_pairs[j, k]
        assert count == len(values) and abs(mean-np.mean(values)) < 1e-10
        assert abs(r.pairs[j, k]*2-mean) < 1e-14
        assert r.pairs[j, k] == r.pairs[k, j]
    # This compares individual orbital indices. Re-localizing the
    # symmetric He sites can permute those labels without changing E.
    loc = [o.lmo for o in x.orb]
    unmerged = UCIM(chain, distance=x.distance, merge=False, c_lmo=loc, **opts).kernel()
    assert len(unmerged.clusters) == len(x.spin)
    np.testing.assert_allclose(unmerged.pairs, r.pairs, atol=1e-13)
    omitted = UCIM(chain, domains=x.near, c_lmo=loc, **opts).kernel()
    np.testing.assert_allclose(omitted.pairs, p, atol=1e-10, rtol=0)
    assert not omitted.outside_pairs


@pytest.mark.parametrize('domain', [dict(doi_threshold=0.), dict(distance=2.2),
                                    dict(doi_threshold=.003, virtual_threshold=.01)])
def test_rhf_limit(domain):
    atom = [('He', (0., 0., z)) for z in (0., 1.85, 3.8, 5.7)]
    mf = scf.RHF(gto.M(atom=atom, basis='cc-pvdz', verbose=0)).run(conv_tol=1e-13)
    x = CIM(mf, auxbasis=AUX, **domain)
    ref = x.kernel()
    uc = UCIM(mf.to_uhf(), c_lmo=(x.orb.C_lmo,)*2, auxbasis=AUX, **domain)
    r = uc.kernel()
    assert abs(r.by_spin['aa']-r.by_spin['bb']) < 1e-13
    assert abs(r.e_corr-ref.e_corr) < 1e-10
    assert np.array_equal(uc.near, np.tile(x.near, (2, 2)))
    for key, val in ref.parts.items():
        assert abs(r.parts[key]-val) < 1e-10
    if ref.outside_pairs:
        assert len(r.outside_pairs) == 4*len(ref.outside_pairs)
    if domain.get('doi_threshold'):
        assert r.parts['dipole'] < -1e-9


def test_explicit_graph_and_signed_permutations(chain):
    x = UCIM(chain, distance=2.5, auxbasis=AUX)
    r = x.kernel()
    rng = np.random.default_rng(25)
    perm = [rng.permutation(n) for n in x.nactive]
    idx = np.r_[perm[0], x.nactive[0]+perm[1]]
    cl = [a.lmo[:, k]*rng.choice([-1., 1.], size=len(k)) for a, k in zip(x.orb, perm)]
    m = x.near[np.ix_(idx, idx)]
    b = UCIM(chain, domains=m, c_lmo=cl, auxbasis=AUX, distant='average').kernel(workers=2)
    np.testing.assert_allclose(b.pairs, r.pairs[np.ix_(idx, idx)], atol=1e-12)


def test_spin_inversion(radical):
    flipped = radical.copy()
    flipped.nelec = radical.nelec[::-1]
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(flipped, key, getattr(radical, key)[::-1].copy())
    a = UCIM(radical, distance=.8, auxbasis=AUX)
    ref = a.kernel()
    b = UCIM(flipped, distance=.8, auxbasis=AUX, c_lmo=[x.lmo for x in a.orb[::-1]])
    r = b.kernel()
    perm = np.argsort(-a.spin, kind='stable')
    np.testing.assert_allclose(r.pairs, ref.pairs[np.ix_(perm, perm)], atol=1e-12)


@pytest.mark.parametrize('exact', [False, True])
def test_absent_spin_and_one_electron(exact):
    opts = {'integrals': 'exact'} if exact else {'auxbasis': AUX}
    h = UCIM(_mf('H 0 0 0'), **opts).kernel()
    assert h.e_corr == h.e_ss == h.e_os == 0. and h.e_hf == h.e_tot
    h3 = _mf('H 0 0 0; H 0 0 1.3; H 0 1.4 .1', spin=3)
    x = UCIM(h3, distance=2., **opts)
    r = x.kernel()
    pairs, _ = _literal(x, exact)
    # e_corr sums the occupied rows first, by_spin flattens the selected
    # entries. These two reductions can differ in the final bit.
    spin = r.by_spin
    assert spin['bb'] == spin['ab'] == r.e_os == 0.
    assert spin['aa'] < -1.e-8
    np.testing.assert_array_max_ulp(r.e_corr, spin['aa'], maxulp=4)
    np.testing.assert_allclose(r.pairs, pairs, atol=1e-10)
    empty = UCIM(h3, distance=0., **opts).kernel()
    assert empty.e_corr == 0. and not empty.outside_pairs


def test_reject_ambiguous_inputs(radical):
    n = sum(radical.nelec)-2
    for kw in (dict(method='rohf'), dict(frozen=-1), dict(frozen=(1,)),
               dict(doi_threshold=0., domains=np.eye(n)), dict(frozen=(9, 0)), dict(ao_cut=99.),
               dict(domains=np.triu(np.ones((n, n), bool))), dict(domains=np.eye(n)),
               dict(domains=np.eye(n+1, dtype=bool)), dict(domains=np.zeros((n, n), bool)),
               dict(c_lmo=radical.mo_coeff), dict(virtual_threshold=100.)):
        with pytest.raises(ValueError):
            UCIM(radical, **kw).kernel()
    with pytest.raises(NotImplementedError, match='UHF'):
        UCIM(scf.ROHF(radical.mol)).kernel()
    with pytest.raises(ValueError, match='converge'):
        UCIM(scf.UHF(radical.mol)).kernel()


@pytest.mark.skipif(not _gpu(), reason='needs a GPU')
@pytest.mark.parametrize('exact', [False, True])
def test_ump2_gpu(radical, exact):
    opts = {'integrals': 'exact'} if exact else {'auxbasis': AUX}
    for dom in (dict(distance=.8), dict(doi_threshold=.15, virtual_threshold=.03)):
        x = UCIM(radical, **opts, **dom)
        ref = x.kernel()
        a = UCIM(radical.to_gpu(), c_lmo=[o.lmo for o in x.orb], **opts, **dom)
        r = a.kernel()
        assert a.gpu
        assert np.array_equal(a.near, x.near)
        np.testing.assert_allclose(r.pairs, ref.pairs, atol=1e-10)
        np.testing.assert_allclose(r.e_occ, ref.e_occ, atol=1e-10)


@pytest.mark.skipif(not _gpu(), reason='needs a GPU')
def test_native_gpu_uhf_and_workers():
    atom = 'He 0 0 0; H 0 0 2.3; He 0 .1 4.6'
    opts = dict(distance=2.5, auxbasis=AUX)
    x = UCIM(_mf(atom, basis='cc-pvdz', gpu=True), **opts)
    r = x.kernel()
    assert x.gpu and len(x.clusters) == 3
    assert r.outside_pairs and r.parts['average'] < 0.
    xx = UCIM(_mf(atom, basis='cc-pvdz'), **opts)
    ref = xx.kernel()
    assert abs(r.e_corr-ref.e_corr) < 1e-8
    b = x.kernel(workers=[0, 1] if _gpu(2) else [0])
    np.testing.assert_allclose(r.pairs, b.pairs, atol=1e-13)

def test_recanonicalization_and_stationarity(radical):
    # Rotate every occupied and virtual block, freeze after diagonalization.
    rng = np.random.default_rng(168)
    mf = radical.copy()
    mf.mo_coeff = radical.mo_coeff.copy()
    for z, n in enumerate(mf.nelec):
        for sl in (slice(None, n), slice(n, None)):
            c = mf.mo_coeff[z][:, sl]
            c[:] = c @ np.linalg.qr(rng.normal(size=(c.shape[1],)*2))[0]
    c0 = mf.mo_coeff.copy()
    ref = UCIM(radical, auxbasis=AUX, distance=.8)
    base = ref.kernel()
    r = UCIM(mf, auxbasis=AUX, distance=.8, c_lmo=[o.lmo for o in ref.orb]).kernel()
    np.testing.assert_allclose(r.pairs, base.pairs, atol=1e-10)
    np.testing.assert_array_equal(mf.mo_coeff, c0)
    mf.mo_coeff[0][:, [0, -1]] = mf.mo_coeff[0][:, [-1, 0]]
    with pytest.raises(ValueError, match='nonstationary'):
        UCIM(mf).kernel()


def test_separated_atoms_transition_dipoles():
    # Independent atomic sums with no localized domains or projector code.
    atoms = []
    for name, spin in (('He', 0), ('H', 1)):
        mf = _mf(f'{name} 0 0 0', spin=spin, basis='cc-pvdz')
        c = mf.mo_coeff[0]
        f = c.T @ mf.get_fock()[0] @ c
        ev, u = np.linalg.eigh(f[1:, 1:])
        dipole = c[:, 0] @ mf.mol.intor('int1e_r') @ c[:, 1:] @ u
        atoms.append((dipole, ev-f[0, 0]))
    (di, gi), (dj, gj) = atoms
    c6 = np.sum((di.T @ np.diag([1., 1., -2.]) @ dj)**2/(gi[:, None]+gj))
    assert c6 > .01
    for distance in (9., 13.):
        x = UCIM(_mf(f'He 0 0 0; H 0 0 {distance}', basis='cc-pvdz'),
                 distance=2., distant='dipole', auxbasis=AUX)
        r = x.kernel()
        tail = np.triu(x.dipole, 1)
        assert np.count_nonzero(tail) == 2
        expected = -c6/np.linalg.norm(np.diff(x.mf.mol.atom_coords(), axis=0))**6
        np.testing.assert_allclose(tail[tail != 0], expected, rtol=1e-6, atol=1e-17)
        assert abs(r.parts['dipole']-2*expected) < 2e-6*abs(expected)
        np.testing.assert_allclose(r.pairs[~x.near], .5*expected, rtol=1e-6, atol=1e-17)


def test_orca_cim_and_non_cim_controls(radical):
    import json
    from benchmarks.ucim_orca import DATA
    rows = json.loads(DATA.read_text())
    assert len(rows) == 12 and all(x['version'] == '7.0.0' for x in rows)
    data = {(x['name'], x['method'], x['cim']): x for x in rows}
    for method in ('RI-MP2', 'CCSD(T)'):
        nh2, ch2, water = [data[k, method, True] for k in ('nh2', 'ch2', 'h2o')]
        assert not nh2['normal'] and nh2['returncode'] == 0
        assert 'must be even' in nh2['diagnostic'][0]
        assert not ch2['normal'] and ch2['returncode'] and ch2['subsystems'] == 1
        assert 'pair energy matrix' in ch2['diagnostic'][-1]
        assert water['normal'] and abs(water['corr']-data['h2o', method, False]['corr']) < 2e-8
    assert 'UHF not yet implemented' in data['ch2', 'RI-MP2', True]['diagnostic'][0]
    for name in ('nh2', 'ch2'):
        ref = data[name, 'RI-MP2', False]
        spin, atom = SYSTEMS[name]
        mf = radical if name == 'nh2' else _mf(atom, spin, basis='cc-pvdz')
        r = UCIM(mf, auxbasis=AUX).kernel()
        assert ref['normal'] and abs(r.e_hf-ref['scf']) < 1e-8
        assert abs(r.e_corr-ref['corr']) < 1.e-7

def test_short_range_dipole_protection(radical):
    opts = dict(doi_threshold=.13, virtual_threshold=.03, auxbasis=AUX)
    stress = UCIM(radical, **opts).kernel()
    assert stress.parts['dipole'] < -.1
    x = UCIM(radical, dipole_min_distance=2., **opts)
    guarded = x.kernel()
    assert x.near.all() and guarded.parts['dipole'] == 0.
    assert abs(guarded.e_corr-UCIM(radical, auxbasis=AUX).kernel().e_corr) < 1e-11
    with pytest.raises(ValueError, match='dipole_min_distance'):
        UCIM(radical, dipole_min_distance=2., **dict(distance=1.))


@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not _gpu(), reason='needs a GPU'))])
def test_local_virtual_ao_and_auxiliary_domains(gpu):
    mf = _mf('He 0 0 0; H 0 0 9.; He 0 .1 18.', basis='cc-pvdz')
    opts = dict(distance=1., virtual_threshold=.03, ao_cut=1e-5, auxbasis=AUX)
    x = UCIM(mf.to_gpu() if gpu else mf, **opts)
    jobs = x.jobs()
    assert len(jobs) == 3 and all(len(j.ao_atoms) == len(j.aux_atoms) == 1 for j in jobs)
    assert all(max(map(len, j.eps)) < mf.mol.nao for j in jobs)
    r = x.kernel()
    # At this distance the occupied and virtual spaces are those of
    # isolated atoms. The solitary H contributes no pair.
    he = _mf('He 0 0 0', spin=0, basis='cc-pvdz')
    ref = UCIM(he, auxbasis=AUX).kernel()
    assert abs(r.e_corr-2*ref.e_corr) < 1e-9
    assert r.e_ss == 0.

@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not _gpu(), reason='needs a GPU'))])
def test_dipole_ragged_batches_and_unsafe_pairs(gpu):
    from electrolites.ucim import _dipole_pairs
    xp = np
    if gpu:
        import cupy as xp
    rng = np.random.default_rng(7754)
    n = 15
    c = 8*rng.normal(size=(n, 3))
    c[0] = c[2]
    near = np.eye(n, dtype=bool)
    near[1, 6] = near[6, 1] = True
    data = {i: (rng.normal(size=(3, m)), rng.uniform(.4, 2., m))
            for i, m in enumerate(rng.integers(1, 9, size=n))}
    data[1] = np.empty((3, 0)), np.empty(0)
    data[3][1][0] = -.65
    data[4][1][0] = np.nan
    data[5][0][0, 0] = np.inf
    expected, force = np.zeros_like(near, dtype=float), np.zeros_like(near)
    for i, j in zip(*np.where(np.triu(~near, k=1))):
        d, e = data[i]
        b, f = data[j]
        r = c[i]-c[j]
        den = e[:, None]+f
        if (not den.size or not (r @ r) or not (den > 0.).all()
                or not np.isfinite(d).all() or not np.isfinite(b).all()):
            force[i, j] = force[j, i] = True
            continue
        v = d.T @ (np.eye(3)-3*np.outer(r, r)/(r @ r)) @ b
        expected[i, j] = expected[j, i] = -np.sum(v*v/den)/(r @ r)**3
    for cap in (8, 2400, 16 << 20):
        out, unsafe = _dipole_pairs(xp, c, near, data, cap)
        np.testing.assert_array_equal(unsafe, force)
        np.testing.assert_allclose(out, expected, atol=1e-18, rtol=5e-14)
