"""UHF RI-CIS(D): determinant references, the closed-shell limit and ORCA 7 channels."""
import copy

import numpy as np
import pytest
from pyscf import df, dft, fci, gto, scf

from benchmarks.triplet_grad import solve_response
from benchmarks.ucis_d import compare, dense, reference
from electrolites import cis_d

AUX = 'def2-svp-ri'
TERMS = ('external', 'internal', 'v3', 'direct')


def _uhf(atom, spin, basis='sto-3g'):
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    return scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)


NH2 = 'N 0 0 0; H 0 .80 .62; H .05 -.79 .60'
CH2 = 'C 0 0 0; H 0 .99 .62; H 0 -.99 .62'


@pytest.mark.parametrize('name', ['oh', 'nh2', 'ch2', 'water'])
def test_orca(name):
    td = reference(name)
    a = cis_d.analyze(td, auxbasis=AUX, block_size=2)
    errors = compare(name, a)
    assert errors.pop('components') < 5.1e-6
    assert errors.pop('s2') < 1e-5
    assert errors.pop('bare_cis') < 1e-8
    assert max(errors.values()) < 5e-7
    assert a['reference'] == 'UHF' and a['singlet'] is None and a['backend'] == 'cpu'
    assert list(a['channels']) == ['CTss', 'CTos', 'CUss', 'CUos']
    np.testing.assert_array_equal(cis_d.rescale(a, [0]*4)['excitation'], td.e)


def _determinants(td, root, auxbasis, *, nonunit=False):
    """Project H|CIS> onto doubles and H|0> onto MP2 pairs in UHF determinants."""
    mf, mol = td._scf, td.mol
    (xa, xb), _ = td.xy[root]
    nc = getattr(td, 'frozen', None) or 0
    na, nb = (n-nc for n in mol.nelec)
    c = [m[:, nc:] for m in mf.mo_coeff]
    eps = [e[nc:] for e in mf.mo_energy]
    n = c[0].shape[1]
    aux = df.addons.make_auxmol(mol, auxbasis)
    raw = df.incore.aux_e2(mol, aux, aosym='s1')
    metric = aux.intor('int2c2e')
    mo = [np.einsum('pi,qj,pqP->ijP', x, x, raw, optimize=True).reshape(n*n, -1) for x in c]

    def eri(p, q):
        return (mo[p] @ np.linalg.solve(metric, mo[q].T)).reshape((n,)*4)

    aa, ab, bb = eri(0, 0), eri(0, 1), eri(1, 1)
    # Fock operators of the reference equal the diagonal orbital energies.
    ha = (np.diag(eps[0]) - np.einsum('pqii->pq', aa[:, :, :na, :na])
          + np.einsum('piiq->pq', aa[:, :na, :na]) - np.einsum('pqii->pq', ab[:, :, :nb, :nb]))
    hb = (np.diag(eps[1]) - np.einsum('pqii->pq', bb[:, :, :nb, :nb])
          + np.einsum('piiq->pq', bb[:, :nb, :nb]) - np.einsum('iipq->pq', ab[:na, :na]))
    nelec = (na, nb)
    h2 = fci.direct_uhf.absorb_h1e((ha, hb), (aa, ab, bb), n, nelec, .5)

    def action(ci):
        return fci.direct_uhf.contract_2e(h2, ci, n, nelec)

    def excite(ci):
        out = np.zeros_like(ci)
        for i in range(na):
            alpha = fci.addons.des_a(ci, n, nelec, i)
            for a in range(n-na):
                out += xa[i, a]*fci.addons.cre_a(alpha, n, (na-1, nb), a+na)
        for i in range(nb):
            beta = fci.addons.des_b(ci, n, nelec, i)
            for a in range(n-nb):
                out += xb[i, a]*fci.addons.cre_b(beta, n, (na, nb-1), a+nb)
        return out

    occ = [fci.cistring.gen_occslst(range(n), k) for k in nelec]
    holes = [(o >= k).sum(axis=1) for o, k in zip(occ, nelec)]
    energy = [e[o].sum(axis=1)-e[:k].sum() for e, o, k in zip(eps, occ, nelec)]
    den = energy[0][:, None]+energy[1][None, :]
    ground = np.zeros_like(den)
    ground[0, 0] = 1
    singles = excite(ground)
    norm2 = np.sum(singles**2)
    if not nonunit:
        np.testing.assert_allclose(norm2, 1., atol=1e-13, rtol=0)
    hg, hs = action(ground), action(singles)
    ha_, hb_ = holes[0][:, None], holes[1][None, :]
    same = ((ha_ == 2) & (hb_ == 0)) | ((ha_ == 0) & (hb_ == 2))
    opposite = (ha_ == 1) & (hb_ == 1)
    direct, indirect = [], []
    for mask in (same, opposite):
        mp2 = np.zeros_like(den)
        mp2[mask] = -hg[mask]/den[mask]
        indirect.append(np.sum(hs*excite(mp2))-norm2*np.sum(hg*mp2))
        direct.append(np.sum(hs[mask]**2/(td.e[root]-den[mask])))
    return indirect+direct


@pytest.mark.parametrize('atom, spin', [(NH2, 1), (CH2, 2)])
def test_explicit_determinants(atom, spin):
    td = dense(_uhf(atom, spin), 6)
    a = cis_d.analyze(td, auxbasis=AUX, block_size=1)
    for i in [0, 3, 5]:
        np.testing.assert_allclose(a['components'][i], _determinants(td, i, AUX), atol=1e-10, rtol=0)
    b = cis_d.analyze(td, auxbasis=AUX, block_size=100)
    for key in TERMS:
        np.testing.assert_allclose(b[key], a[key], atol=1e-13, rtol=0)
    td.xy = [((-x, -y), z) if i % 2 else ((x, y), z) for i, ((x, y), z) in enumerate(td.xy)]
    c = cis_d.analyze(td, auxbasis=AUX, block_size=2)
    np.testing.assert_allclose(c['components'], a['components'], atol=1e-13, rtol=0)


def test_frozen_determinants():
    mf = _uhf(NH2, 1)
    td = dense(mf, 4, frozen=1)
    assert td.xy[0][0][0].shape == (4, 2)
    a = cis_d.analyze(td, auxbasis=AUX)
    assert a['ncore'] == 1
    for i in range(3):
        np.testing.assert_allclose(a['components'][i], _determinants(td, i, AUX), atol=1e-10, rtol=0)
    full = cis_d.analyze(dense(mf, 4), auxbasis=AUX)
    assert abs(full['components']-a['components']).max() > 1e-5


def test_closed_shell_limit():
    """UHF singlets and M_S = 0 triplets equal the spin-adapted RHF channels."""
    mol = gto.M(atom='O 0 0 0; H .1 .77 .58; H 0 -.74 .53', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
    u = cis_d.analyze(dense(scf.addons.convert_to_uhf(mf), 20), auxbasis=AUX, block_size=3)
    for singlet in (True, False):
        td = mf.TDA().set(singlet=singlet, nstates=4)
        r = cis_d.analyze(solve_response(td, True, dense=True), auxbasis=AUX)
        for k, e in enumerate(r['cis']):
            spin = abs(u['s2']-(0 if singlet else 2)) < 1e-8
            j = np.flatnonzero(spin)[np.argmin(abs(u['cis'][spin]-e))]
            assert abs(u['cis'][j]-e) < 1e-10
            for key in TERMS:
                np.testing.assert_allclose(u[key][j], r[key][k], atol=1e-12, rtol=0)


def test_spin_mirror():
    """Exchanging the alpha and beta electrons leaves every channel unchanged."""
    mf = _uhf(CH2, 2)
    mirror = scf.UHF(gto.M(atom=CH2, spin=-2, basis='sto-3g', verbose=0))
    mirror.mo_coeff, mirror.mo_energy, mirror.mo_occ = (np.array(v[::-1]) for v in (
        mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    mirror.e_tot, mirror.converged = mf.e_tot, True
    a = cis_d.analyze(dense(mf, 8), auxbasis=AUX, block_size=2)
    b = cis_d.analyze(dense(mirror, 8), auxbasis=AUX, block_size=3)
    np.testing.assert_allclose(b['cis'], a['cis'], atol=1e-12, rtol=0)
    for key in TERMS+('s2',):
        np.testing.assert_allclose(b[key], a[key], atol=1e-12, rtol=0)


def test_size_consistency():
    """A noninteracting fragment with its own MP2 pairs changes no channel."""
    rng = np.random.default_rng(31)
    # Per spin: occupied A, occupied B, virtual A, virtual B.
    layout = [dict(oa=3, ob=2, va=3, vb=2), dict(oa=2, ob=2, va=4, vb=2)]
    factors, gaps, vectors, alone = [], [], [], []
    for s, k in enumerate(layout):
        n = sum(k.values())
        o = k['oa']+k['ob']
        a_idx = list(range(k['oa']))+list(range(o, o+k['va']))
        b_idx = list(range(k['oa'], o))+list(range(o+k['va'], n))
        f = np.zeros((9, n, n))
        for aux, idx in ((slice(0, 4), a_idx), (slice(4, 9), b_idx)):
            block = rng.normal(scale=.2, size=(len(f[aux]), len(idx), len(idx)))
            f[aux, np.array(idx)[:, None], idx] = block+block.transpose(0, 2, 1)
        eps = np.concatenate([-rng.uniform(.5, 1., o), rng.uniform(.2, .8, n-o)])
        gaps.append(eps[None, o:]-eps[:o, None])
        b = np.zeros((1, o, n-o))
        b[0, :k['oa'], :k['va']] = rng.normal(size=(k['oa'], k['va']))
        factors.append(f)
        vectors.append(b)
        alone.append((f[:4][:, a_idx][:, :, a_idx], gaps[-1][:k['oa'], :k['va']],
                      b[:, :k['oa'], :k['va']]))
    norm = np.sqrt(sum(np.sum(b**2) for b in vectors))
    vectors = [b/norm for b in vectors]
    w = np.array([.37])
    ab, _ = cis_d._spin_terms(factors, gaps, w, vectors, np, 2, 1e-8)
    a, _ = cis_d._spin_terms([x[0] for x in alone], [x[1] for x in alone], w,
                             [x[2]/norm for x in alone], np, 2, 1e-8)
    np.testing.assert_allclose(ab, a, atol=1e-13, rtol=0)


def test_restrictions():
    mf = _uhf(NH2, 1)
    td = dense(mf, 3)
    for opts in [dict(scaling=[1, 2, 3]), dict(block_size=0), dict(denom_tol=-1),
                 dict(denom_tol=100), dict(root_tol=0)]:
        with pytest.raises(ValueError):
            cis_d.analyze(td, auxbasis=AUX, **opts)
    other = copy.copy(td)
    other.e = td.e+1e-3
    with pytest.raises(ValueError, match='residual'):
        cis_d.analyze(other, auxbasis=AUX)
    other = copy.copy(td)
    other.converged = np.zeros(3, dtype=bool)
    with pytest.raises(ValueError, match='converged'):
        cis_d.analyze(other, auxbasis=AUX)
    other = copy.copy(td)
    other.frozen = [0]
    with pytest.raises(NotImplementedError, match='integer'):
        cis_d.analyze(other, auxbasis=AUX)
    with pytest.raises(NotImplementedError, match='TDA'):
        cis_d.analyze(mf.TDHF().set(nstates=2).run(), auxbasis=AUX)
    with pytest.raises(NotImplementedError, match='UHF CIS'):
        cis_d.analyze(mf.density_fit().run().TDA().set(nstates=2).run(), auxbasis=AUX)
    ks = dft.UKS(mf.mol, xc='pbe').run()
    with pytest.raises(NotImplementedError, match='UHF CIS'):
        cis_d.analyze(ks.TDA().set(nstates=2).run(), auxbasis=AUX)


def test_degenerate_rotation():
    """Channels of an exactly degenerate pair do not depend on its basis."""
    h = [(1.08*np.cos(t), 1.08*np.sin(t)) for t in np.radians([90., 210., 330.])]
    atom = 'C 0 0 0;' + ';'.join(f'H {x:.15f} {y:.15f} 0' for x, y in h)
    td = dense(_uhf(atom, 1), 12)
    pairs = [i for i in range(11) if abs(td.e[i+1]-td.e[i]) < 1e-9]
    assert pairs
    a = cis_d.analyze(td, auxbasis=AUX)
    c, s = np.cos(.7), np.sin(.7)
    for i in pairs:
        (xa, xb), _ = td.xy[i]
        (ya, yb), _ = td.xy[i+1]
        td.xy[i] = ((c*xa+s*ya, c*xb+s*yb), (0, 0))
        td.xy[i+1] = ((c*ya-s*xa, c*yb-s*xb), (0, 0))
    b = cis_d.analyze(td, auxbasis=AUX)
    for key in TERMS:
        np.testing.assert_allclose(b[key], a[key], atol=1e-10, rtol=0)
