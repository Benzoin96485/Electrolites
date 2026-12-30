"""Open-shell DLPNO-CCSD-F12, including an explicit four-index RI check."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.cc import dfuccsd
from scipy.linalg import solve_sylvester

from electrolites import _f12
from electrolites.ccsd_f12 import UCCSDF12
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO
from electrolites.dlpno_f12 import DLPNOF12
from electrolites.udlpno_f12 import UDLPNOCCSDF12

AUX, CABS = 'cc-pvdz-ri', '6-31g**'
FULL = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_PRE=0.,
            T_CUT_PAIRS_MP2=0., T_CUT_DO_UV=-1., T_CUT_PNO=0., T_CUT_PNO_MP2=0.,
            T_CUT_TRACE=0., T_CUT_ENERGY=0., T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.,
            MIN_PNOS=1, T_CUT_PNO_DIAG_SCALE=1., E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9,
            S_CUT=1e-11)
H3 = 'H 0 0 0; H .075 .103 .758; H .446 1.91 1.53'
H5 = H3 + '; H .13 .14 5.88; H -.023 .176 6.62'
CH2 = 'C 0 0 0; H .12 .055 1.08; H .84 .13 -.72'
NH2 = 'N 0 0 0; H .03 .81 .61; H .1 -.85 .52'
TERMS = ('2v', 'b', 'xf', 'singles', 'doubles', 'coupling', 'f12', 'cabs', 'tot')


def reference(atom, spin, qro=False, basis='6-31g', fitted=False, charge=0):
    mol = gto.M(atom=atom, spin=spin, basis=basis, charge=charge, verbose=0)
    mf = (scf.UHF if qro else scf.ROHF if spin else scf.RHF)(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
    assert mf.converged
    return mf


def solve(mf, cls=CPUUDLPNO, triples=None, **opts):
    qro = mf.istype('UHF') and not mf.istype('ROHF')
    s = cls(mf, pno='tight', triples=triples, auxbasis=AUX, reference='qro' if qro else 'rohf',
            **dict(FULL, **opts))
    s.kernel()
    return s


def terms(result):
    return np.array([getattr(result, 'e_' + k) for k in TERMS])


@pytest.mark.parametrize('nitrogen', [True, False])
def test_rotated_quartet_vs_canonical_df_uccsd(nitrogen):
    # One radial p shell, two s shells and an empty d shell. Spherical
    # high-spin N gives identical ROHF and UHF determinants, and nonzero
    # same-spin and opposite-spin correlation. Include both s shells.
    if nitrogen:
        basis = {'N': gto.basis.load('sto-3g', 'N') + [[2, [.8, 1.]]]}
        spec = dict(atom='N 0 0 0', spin=3, basis=basis)
    else:
        # Octahedral H6+ has filled A1g and half-filled T1u, with an
        # empty Eg shell. Here no AO is a pure occupied direction.
        atom = [('H', x) for x in .71 * np.vstack([np.eye(3), -np.eye(3)])]
        spec = dict(atom=atom, spin=3, charge=1, basis='sto-3g')
    rh = reference(**spec)
    uh = reference(qro=True, **spec)
    assert abs(rh.e_tot - uh.e_tot) < 1e-11
    rng = np.random.default_rng(220)
    na, nb = rh.mol.nelec
    c = np.hstack([rh.mo_coeff[:, u] @ np.linalg.qr(rng.normal(size=(len(u), len(u))))[0]
                   for u in (range(nb), range(nb, na))])
    local = solve(rh, frozen_core=False, c_lmo=c)
    cc = dfuccsd.UCCSD(uh)
    cc.with_df.auxbasis = AUX
    cc.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=150)
    assert cc.converged and abs(cc.e_corr - local.e['ccsd']) < 5e-9
    for kind in 'CD':
        kw = dict(cabs=CABS, gamma=.9, approximation=kind)
        x = UDLPNOCCSDF12(local, **kw).run()
        y = UCCSDF12(cc, auxbasis=AUX, ladder='df', **kw).run()
        assert len(x.pairs) == (21 if nitrogen else 10)
        assert {p['spin'] for p in x.pairs} == ({'aa', 'ab', 'bb'} if nitrogen else {'aa', 'ab'})
        np.testing.assert_allclose(terms(x), terms(y), atol=8e-9, rtol=0.)


def test_closed_shell_spin_sum():
    mf = reference('O .02 .1 0; H .1 .03 .905; H .997 .22 -.184', 0)
    c = mf.mo_coeff[:, 1:5]
    a = solve(mf, c_lmo=c)
    b = CPUDLPNO(mf, pno='tight', triples=None, auxbasis=AUX, c_lmo=c, **FULL)
    b.kernel()
    for kind in 'CD':
        kw = dict(cabs=CABS, gamma=.9, approximation=kind)
        x, y = UDLPNOCCSDF12(a, **kw).run(), DLPNOF12(b, **kw).run()
        assert len(x.pairs) == 28 and len(y.pairs) == 10
        np.testing.assert_allclose(terms(x), terms(y), atol=8e-9, rtol=0.)


def _four_index(sp):
    """Full (pq|operator|ij) arrays for all OBS products on the right."""
    c = sp.coeff[0]
    ob = c[:sp.mol.nao, :sp.nobs]
    mats = {}
    for op, metric in sp.fitting.metric.items():
        v = _f12.kernel_3c(sp.rimol, sp.mol.nbas, sp.aux, op, sp.geminal, ob)
        v = np.einsum('Xai,ap->Xpi', v, c, optimize=True)
        b = v.reshape(len(v), -1)
        # Use a direct solve in the nonsingular metrics of these small cases.
        mats[op] = (b.T @ np.linalg.solve(metric, b)).reshape(v.shape[1:] * 2).transpose(0, 2, 1, 3)
    return mats


def _direct(f, s, pair, mats):
    """Global products, explicit projection and spin-ordered amplitudes.

    For these cases only the PNOs are truncated. Work throughout in
    the full RI space and use matrices of projectors instead of rotating
    any integral or amplitude to a local pair basis.
    """
    sp = f.space
    i, j = pair['pair']
    a, b = ('ab'.index(t) for t in pair['spin'])
    left, right = s.so_index[i, a], s.so_index[j, b]
    p = s.pl.ij[i, j]
    nc, n, na = sp.ncore, sp.nobs, sp.nocc[0]
    nr = len(sp.fock[0])
    assert len(s.ribfs[p]) == sp.aux.nao
    assert len(f.domains[min(i, j), max(i, j)]['cabs_atoms']) == s.mol.natm
    eye = np.eye(nr)
    overlap = sp.coeff[0][:s.mol.nao].T @ s.orb.S
    overlap[n:] = 0.
    rank = s.nev_pairs[min(i, j), max(i, j)].rank if s.fragment_plan else s.Xpno[p].shape[1]
    pv = overlap @ s.orb.C_pao[:, s.pao[p]] @ s.Xpno[p][:, :rank]
    obs = eye[:, :na] @ eye[:na] + pv @ pv.T
    cabs = eye - obs
    occ = [eye[:, :o] @ eye[:o] for o in sp.nocc]

    def q(w):
        return w - obs @ w @ obs - occ[a] @ w @ cabs - cabs @ w @ occ[b]

    def op(name, v):
        return np.einsum('pqij,ij->pq', mats[name], v[:n, :n])

    def spin(v):
        return v if a != b else (v - v.T) / np.sqrt(2.)

    def cusp(v):
        return (3*v + v.T) / 8 if a != b else spin(v) / 4

    def virt(q, t):
        v = s.orb.C_pao[:, s.pao[q]]
        if t == 0:
            return overlap @ v @ s.Xa[q]
        return overlap @ np.hstack((v, s.orb.C_lmo[:, s.nda:])) @ s.Xb[q]

    def single(x, t, index):
        r = s.pl.ij[x, x]
        return virt(r, t) @ s.T1[index][s._vslice(r, t)]

    def dot(x, y):
        return np.sum(x * y)

    x, y = eye[nc+i], eye[nc+j]
    r = np.outer(x, y)
    amp = cusp(r)
    t1 = spin(np.outer(single(i, a, left), y) + np.outer(x, single(j, b, right)))
    raw = s.T2[left, right][s._vslice(p, a), s._vslice(p, b)]
    t2 = spin(virt(p, a) @ raw @ virt(p, b).T * (.5 if a == b else 1.))
    fa, fb = sp.fock[a], sp.fock[b]
    active = occ if f.xf_occupied == 'all' else [o - eye[:, :nc] @ eye[:nc] for o in occ]
    af = cusp(active[a] @ fa @ r + r @ fb @ active[b])
    w, wf = op('f', amp), op('f', af)
    qw = q(w)
    gf = op('gf', amp)
    v = dot(spin(r), gf) - dot(op('g', spin(r)), w - qw)
    xf = dot(af, op('f2', amp)) - dot(wf, w - qw)
    h = sp.h[0]
    be = dot(amp, op('tau', amp)) + dot(h @ amp + amp @ h, op('f2', amp))
    be += dot(qw, fa @ qw + qw @ fb) - dot(w, h @ w + w @ h)
    if f.approximation == 'D':
        # Derive D from C by removing exchange outside the OBS in
        # unoccupied columns and the occupied-unoccupied Fock cross term
        # in CABS columns. This avoids the driver's block expansion.
        for t, u, z in ((a, b, w), (b, a, w.T)):
            k, ft = sp.k[t], sp.fock[t]
            zv, zc = z @ (eye - occ[u]), z @ cabs
            be += dot(zv, (k - obs @ k @ obs) @ zv)
            be += 2 * dot(occ[t] @ zc, ft @ (eye - occ[t]) @ zc)
    vc = gf - op('g', obs @ w @ obs)
    cab = fa @ qw + qw @ fb
    return np.array([2*v, be, xf, 2*dot(t1, vc), 2*dot(t2, vc), 2*dot(t2, cab)])


def _singles(sp, approximation, model):
    total = 0.
    for o, f, k in zip(sp.nocc, sp.fock, sp.k):
        m = sp.nobs
        f = f.copy()
        if approximation == 'D':
            f[m:, m:] += k[m:, m:]
        if model == 'cabs':
            f[:o, o:m] = 0.
        if model == 'obs':
            f = f[:m, :m]
        rhs = f[:o, o:]
        t = solve_sylvester(f[:o, :o], -f[o:, o:], rhs)
        total += np.sum(t * rhs)
    return total


@pytest.mark.parametrize('nev,kind', [(False, 'C'), (False, 'D'), (True, 'D')])
def test_explicit_products(nev, kind):
    mf = reference(NH2, 1, qro=True) if nev else reference(CH2, 2)
    extra = dict(cc_convention='nev_doublet', cc_singles_scale=1e-3, T_CUT_DO_IJ=0.,
                 qro_fock='spin_blocks') if nev else {}
    s = solve(mf, T_CUT_PNO=1e-4, T_CUT_PNO_MP2=1e-6, **extra)
    f = UDLPNOCCSDF12(s, CABS, approximation=kind, max_memory=.05).run()
    assert any(v['npno'] < mf.mol.nao - mf.mol.nelec[0] for v in f.domains.values())
    if nev:
        assert any(v['npno'] < v['singles_space'] for v in f.domains.values())
        assert abs(f.e_ref - mf.e_tot) > 1e-6
    mats = _four_index(f.space)
    keys = ('v', 'b', 'xf', 'singles', 'doubles', 'coupling')
    for pair in f.pairs:
        check = _direct(f, s, pair, mats)
        np.testing.assert_allclose([pair[k] for k in keys], check, atol=3e-9, rtol=0.)
    g = UDLPNOCCSDF12(s, CABS, approximation=kind, xf_occupied='all').run()
    assert abs(g.e_xf - f.e_xf) > 1e-10
    assert abs(g.e_f12 - f.e_f12 + g.e_xf - f.e_xf) < 2e-12
    for pair in g.pairs:
        check = _direct(g, s, pair, mats)
        np.testing.assert_allclose([pair[k] for k in keys], check, atol=3e-9, rtol=0.)
    for label, value in (('cabs', f.e_cabs), ('full', f.e_cabs_full), ('obs', f.e_obs)):
        assert value == pytest.approx(_singles(f.space, kind, label), abs=2e-12, rel=0.)
    assert abs(f.e_obs) > 1e-5 and abs(f.e_cabs - f.e_cabs_full + f.e_obs) > 1e-7


def test_all_alpha_pairs():
    # No DOMOs, hence an empty beta occupied block. Neither pair
    # enumeration nor the CABS singles may require a beta electron.
    atom = 'H 0 0 0; H 0 0 .84; H .6 .92 .24'
    s = solve(reference(atom, 3))
    f = UDLPNOCCSDF12(s, CABS).run()
    assert f.space.nocc[1] == 0
    assert {p['spin'] for p in f.pairs} == {'aa'} and len(f.pairs) == 3
    assert abs(f.e_f12) > 1e-3
    mats = _four_index(f.space)
    for pair in f.pairs:
        keys = ('v', 'b', 'xf', 'singles', 'doubles', 'coupling')
        np.testing.assert_allclose([pair[k] for k in keys], _direct(f, s, pair, mats),
                                   atol=3e-9, rtol=0.)
    qro = UDLPNOCCSDF12(solve(reference(atom, 3, qro=True)), CABS).run()
    np.testing.assert_allclose(terms(qro), terms(f), atol=3e-9, rtol=0.)


SCREENED = dict(T_CUT_DO=.01, T_CUT_MKN=.0001, T_CUT_DO_IJ=1.e-4,
                T_CUT_PAIRS=1e-5, T_CUT_PNO=1e-5, T_CUT_PNO_MP2=1e-6)


def test_screened_domains_and_pair_cut():
    s = solve(reference(H5, 1), **SCREENED)
    f = UDLPNOCCSDF12(s, 'cc-pvdz-f12-optri').run()
    expected = {(i, j) for p, (i, j) in enumerate(s.pl.pairs)
                if i <= j and s.strong[p] and p in s.sop_of and s.doi_ij[i, j] > 3e-3}
    assert set(f.domains) == expected and len(expected) == 3
    assert {len(v['cabs_atoms']) for v in f.domains.values()} == {2, 3}
    assert max(v['nfit'] for v in f.domains.values()) < s.auxmol.nao
    assert {v['nocc'] for v in f.domains.values()} == {(2, 1)}
    assert all(s.n - 1 in v['occupied'] for v in f.domains.values())
    assert len(f.pairs) == 4
    # At equality the F12 correction of a strong pair must drop out.
    i, j = next((i, j) for i, j in expected if i < j)
    s.doi_ij[i, j] = s.doi_ij[j, i] = f.pair_cut
    g = UDLPNOCCSDF12(s, 'cc-pvdz-f12-optri').run()
    assert set(g.domains) == expected - {(i, j)}
    assert g.e_dlpno == f.e_dlpno
    assert np.isclose(g.e_f12, sum(t['f12'] for t in f.pairs if t['pair'][0] == t['pair'][1]),
                      atol=1e-11, rtol=0.)


@pytest.mark.parametrize('name', ['rohf', 'qro', 'nev'])
def test_device_and_wrapper(name):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no GPU')
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    atom, spin = ((CH2, 2) if name == 'rohf' else (H5, 1) if name == 'qro' else (NH2, 1))
    mf = reference(atom, spin, qro=name != 'rohf')
    kw = dict(FULL, **SCREENED)
    if name != 'rohf':
        kw.update(qro_fock='spin_blocks')
    if name == 'nev':
        kw.update(cc_convention='nev_doublet', cc_singles_scale=1e-3)
    s = solve(mf, **kw)
    gpu = DLPNO_CCSD_T(mf.to_gpu(), pno='tight', triples=None, auxbasis=AUX,
                       uhf_stability=None, c_lmo=s.orb.C_lmo, **kw)
    gpu.kernel()
    for model in 'CD':
        kwargs = dict(cabs=CABS, approximation=model, xf_occupied='all' if model == 'D' else 'active')
        f = UDLPNOCCSDF12(s, **kwargs).run()
        g = UDLPNOCCSDF12(gpu, max_memory=.02, **kwargs).run()
        assert g.xp is cp and f.xp is np
        assert g.domains == f.domains
        np.testing.assert_allclose(terms(g), terms(f), atol=4e-8, rtol=0.)


def test_triples_and_singles_conventions():
    mf = reference(H3, 1, qro=True, fitted=True)
    s = solve(mf, triples='t0')
    original = [v.copy() for v in s.T1 + list(s.T2.values())]
    f = UDLPNOCCSDF12(s, CABS).run()
    assert f.e_t == s.e['t'] and abs(f.e_t) > 1e-10
    assert f.e_tot == pytest.approx(s.e['tot'] + f.e_f12 + f.e_cabs, abs=1e-12, rel=0.)
    assert f.e_corr == pytest.approx(s.e['corr'] + f.e_f12, abs=1e-12, rel=0.)
    assert f.e_dlpno == s.e['ccsd'] and f.e_ref == s.e_ref
    for model, target in (('full', f.e_cabs_full), ('increment', f.e_cabs_full - f.e_obs)):
        g = UDLPNOCCSDF12(s, CABS, singles=model, geminal=([1.], [0.])).run()
        assert abs(g.e_f12) < 1e-12 and abs(g.e_cabs - target) < 1e-12
    assert all(np.array_equal(a, b) for a, b in zip(original, s.T1 + list(s.T2.values())))


def test_guards_and_failed_reuse():
    mf = reference(H3, 1)
    with pytest.raises(ValueError, match='run DLPNO-CCSD'):
        UDLPNOCCSDF12(CPUUDLPNO(mf), CABS)
    s = solve(mf)
    for bad in (dict(approximation='B'), dict(singles='other'), dict(xf_occupied='none'), dict(max_memory=0),
                dict(max_memory=np.nan), dict(cabs_tol=0)):
        with pytest.raises(ValueError):
            UDLPNOCCSDF12(s, CABS, **bad)
    f = UDLPNOCCSDF12(s, CABS).run()
    assert f.e_tot < 0.
    s.sparse_pairs = True
    with pytest.raises(NotImplementedError, match='dense'):
        f.kernel()
    assert f.e_tot is None and f.e_corr is None and f.pairs is None and f.domains is None
    s.sparse_pairs = False
    s.Fa_ao[0, 0] += .01
    with pytest.raises(ValueError, match='inconsistent Fock'):
        f.kernel()
    assert f.e_tot is None and f.space is None
    s.Fa_ao[0, 0] -= .01
    s.T1[0][0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'):
        f.kernel()
    assert f.e_f12 is None and f.e_cabs is None and f._b is None


def test_orca_held_out_ch_quartet():
    import json
    from benchmarks.udlpno_f12 import DATA, calculate, parent

    case = json.loads((DATA / 'udlpno_f12_orca7.json').read_text())['ch_quartet']
    row = case['native']['D']
    solver, _ = parent(case, False, 'default')
    active, all_occ = [calculate(solver, 'D', xf, False) for xf in ('active', 'all')]
    assert abs(active['f12'] - row['f12']) > 1e-6
    assert abs(all_occ['f12'] - row['f12']) < 2e-8
    assert abs(all_occ['cabs'] - row['cabs']) < 2e-8
    assert abs(all_occ['ccsd'] - row['ccsd']) < 2e-8
    assert abs(all_occ['tot'] - row['tot']) < 4e-8


def test_zero_status_does_not_hide_native_failure():
    from benchmarks.udlpno_f12 import parse_native

    text = ('Program Version 7.0.0\nNumber of pairs in F12 (TCutDOF12 = 0.0) ... 3\n'
            'UHF DLPNO F12 CORRECTION\nCompleting Fock operators ... done\n'
            'BLAS-ERROR\nINCOMPATIBLE MATRICES OR VECTORS FOUND\n'
            'ORCA finished by error termination in MDCI\n')
    result = parse_native(text, 0)
    assert result['status'] == 'blas_error' and 'f12' not in result
    with pytest.raises(RuntimeError, match='incomplete'):
        parse_native(text.split('BLAS-ERROR')[0], 0)


def test_separated_open_and_closed_shell_fragments():
    # The distant H2 sees the beta-virtual SOMO of NH2 but its F12
    # projector must not acquire the nitrogen core or the nitrogen CABS.
    h2 = 'H 0 0 125; H .07 .1 125.735'
    out = []
    for spec, spin in ((h2, 0), (NH2, 1), (NH2 + '; ' + h2, 1)):
        s = solve(reference(spec, spin), T_CUT_DO=1e-3, T_CUT_MKN=1e-4,
                  T_CUT_DO_IJ=1e-5, T_CUT_PRE=1e-10)
        out.append(UDLPNOCCSDF12(s, CABS).run())
    h, radical, both = out
    assert len(both.pairs) == len(h.pairs) + len(radical.pairs)
    distant, = [v for v in both.domains.values() if v['cabs_atoms'] == (3, 4)]
    assert 0 not in distant['occupied'] and distant['nocc'] == (2, 1)
    for name in ('e_2v', 'e_coupling', 'e_singles', 'e_doubles', 'e_f12', 'e_cabs'):
        assert abs(getattr(both, name) - getattr(h, name) - getattr(radical, name)) < 1e-9
    assert abs(both.e_tot - h.e_tot - radical.e_tot) < 2e-9
