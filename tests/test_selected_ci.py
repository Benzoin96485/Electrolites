"""Selected CI against dense FCI, explicit determinant sums and PySCF."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, mcscf, scf
from pyscf.fci import cistring, direct_spin1

pytest.importorskip('numba')
from electrolites import selected_ci as sci                    # noqa: E402
from electrolites.selected_ci import SelectedCI                # noqa: E402

FCI = direct_spin1.FCI()


def dense(h, g, n, nelec):
    """All FCI roots from PySCF's explicit Hamiltonian."""
    nd = cistring.num_strings(n, nelec[0])*cistring.num_strings(n, nelec[1])
    addr, m = direct_spin1.pspace(h, g, n, nelec, np=nd)
    assert len(addr) == nd
    return np.linalg.eigvalsh(m)


def outside(h, g, n, nelec, c):
    """<D|H|c>, H_DD and the external mask over all determinants."""
    shape = [cistring.num_strings(n, k) for k in nelec]
    x = sci.to_fci(c, n, nelec)
    hc = FCI.contract_2e(FCI.absorb_h1e(h, g, n, nelec, .5), x, n, nelec)
    mask = np.ones(shape, bool)
    mask[cistring.strs2addr(n, nelec[0], c.dets.a), cistring.strs2addr(n, nelec[1], c.dets.b)] = 0
    return hc, FCI.make_hdiag(h, g, n, nelec).reshape(shape), mask


@pytest.fixture(scope='module')
def model():
    rng = np.random.default_rng(1)
    n = 6
    h = rng.normal(size=(n, n))
    g = .2*rng.normal(size=(n,)*4)
    g = g+g.transpose(1, 0, 2, 3)
    g = g+g.transpose(0, 1, 3, 2)
    return n, h+h.T, g+g.transpose(2, 3, 0, 1)


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 11, 8)
    h, ecore = mc.get_h1eff()
    g = ao2mo.restore(1, mc.get_h2eff(), 11)
    e = direct_spin1.FCI().kernel(h, g, 11, (4, 4), tol=1e-12)[0]
    return mf, h, g, ecore, e


@pytest.mark.parametrize('nelec', [(3, 3), (4, 2), (2, 3), (3, 0), (6, 3)])
def test_fci_limit(model, nelec):
    n, h, g = model
    s = SelectedCI(tgen=0, nroots=4)
    e, ci = s.kernel(h, g, n, nelec)
    assert s.converged
    np.testing.assert_allclose(e, dense(h, g, n, nelec)[:4], atol=1e-9, rtol=0)
    full = [sci.to_fci(c, n, nelec) for c in ci]
    for c, x in zip(ci, full):
        np.testing.assert_allclose(s.spin_square(c, n, nelec), FCI.spin_square(x, n, nelec),
                                   atol=1e-9)
    (a, b), (aa, ab, bb) = s.make_rdm12s(ci[1], n, nelec)
    ref1, ref2 = FCI.make_rdm12s(full[1], n, nelec)
    for x, y in zip((a, b, aa, ab, bb), (*ref1, *ref2)):
        np.testing.assert_allclose(x, y, atol=1e-11)
    for x, y in zip(s.trans_rdm12(ci[0], ci[2], n, nelec),
                    FCI.trans_rdm12(full[0], full[2], n, nelec)):
        np.testing.assert_allclose(x, y, atol=1e-11)
    np.testing.assert_allclose(s.make_rdm1(ci[0], n, nelec), FCI.make_rdm1(full[0], n, nelec),
                               atol=1e-11)


def test_product_space(water):
    """PySCF's selected CI diagonalizes H in a product of string lists."""
    _, h, g, _, _ = water
    rng = np.random.default_rng(0)
    strs = np.asarray(cistring.make_strings(range(11), 4))
    sa, sb = (np.sort(np.append(strs[0], rng.choice(strs[1:], 39, False))) for _ in 'ab')
    ref = fci.selected_ci.SelectedCI()
    ref.conv_tol = 1e-12
    e0, c0 = fci.selected_ci.kernel_fixed_space(ref, h, g, 11, (4, 4), (sa, sb), tol=1e-12)
    s = SelectedCI(fixed=sci.Dets(np.repeat(sa, 40), np.tile(sb, 40)), conv_tol=1e-12)
    e, c = s.kernel(h, g, 11, (4, 4))
    assert abs(e-e0) < 1e-9
    assert abs(abs(np.asarray(c) @ np.asarray(c0).ravel())-1) < 1e-8
    np.testing.assert_allclose(s.make_rdm2(c, 11, 8), ref.make_rdm2(c0, 11, (4, 4)), atol=1e-6)


@pytest.mark.parametrize('selection', ['configuration', 'determinant'])
def test_thresholds(water, selection):
    """Upper bounds that fall with the threshold; PT2 against the explicit sum."""
    _, h, g, _, exact = water
    last = np.inf
    for tgen in (1e-2, 1e-3, 1e-4, 1e-5):
        s = SelectedCI(tgen=tgen, selection=selection)
        e, c = s.kernel(h, g, 11, 8)
        assert s.converged and exact-1e-9 < e < last+1e-10
        last = e
        assert abs(s.spin_square(c, 11, 8)[0]) < 1e-9
        x = s.pt2(h, g, c, 11, 8)
        hc, hd, mask = outside(h, g, 11, (4, 4), c)
        d = e-hd[mask]
        assert abs(x['e2'][0]-(hc[mask]**2/d).sum()) < 1e-10
        assert abs(x['norm'][0]-(hc[mask]**2/d**2).sum()) < 1e-10
        assert abs(x['e_var'][0]-e) < 1e-10 and x['below'][0] == 0
        assert abs(e+x['e2'][0]-exact) < .35*(e-exact)
    assert e-exact < 2e-4


def test_selection_fixed_point(water):
    """No configuration outside the converged space reaches tvar when the
    generator part of the vector acts on it (explicit sum over spin partners)."""
    _, h, g, _, _ = water
    s = SelectedCI(tgen=1e-3, tvar=1e-6, select_tol=0)
    e, c = s.kernel(h, g, 11, 8)
    order, first, _, _ = c.dets.configurations()
    count = np.diff(np.append(first, len(order)))
    weight = np.repeat(np.add.reduceat(np.asarray(c)[order]**2, first), count)
    x = np.zeros(len(c))
    x[order] = np.where(weight >= 1e-3, np.asarray(c)[order], 0)
    assert 1 < np.count_nonzero(weight >= 1e-3) < len(c)
    hc, hd, mask = outside(h, g, 11, (4, 4), sci.SCIvector(x, c.dets))
    ia, ib = np.nonzero(mask)
    strs = np.asarray(cistring.make_strings(range(11), 4))
    a, b = strs[ia], strs[ib]
    _, cfg = np.unique((a & b) << 11 | (a ^ b), return_inverse=True)
    size = np.bincount(cfg)
    mean = np.bincount(cfg, hd[ia, ib])/size
    contribution = np.bincount(cfg, hc[ia, ib]**2)/abs(e-mean)
    assert contribution.max() < 1e-6*(1+1e-9)
    assert contribution.max() > 1e-7


def test_spin(model):
    n, h, g = model
    # Without the partners S^2 is not conserved in a truncated space.
    s = SelectedCI(tgen=3e-2, tvar=3e-3, nroots=3)
    _, ci = s.kernel(h, g, n, 6)
    ss = np.array([s.spin_square(c, n, 6)[0] for c in ci])
    assert len(ci[0]) < 400
    assert min(abs(ss[:, None]-[0, 2, 6, 12]).min(axis=1)) < 1e-9
    assert abs(ss[:, None]-[0, 2, 6, 12]).min(axis=1).max() < 1e-9
    raw = SelectedCI(tgen=3e-2, tvar=3e-3, nroots=3, selection='determinant',
                     spin_complete=False)
    _, ci = raw.kernel(h, g, n, 6)
    ss = np.array([raw.spin_square(c, n, 6)[0] for c in ci])
    assert abs(ss[:, None]-[0, 2, 6, 12]).min(axis=1).max() > 1e-6
    # Spin targets: the M_S = 1 roots appear at M_S = 0.
    e, ci = SelectedCI(tgen=0, nroots=3, ss=2, ss_shift=2.).kernel(h, g, n, 6)
    assert max(abs(s.spin_square(c, n, 6)[0]-2) for c in ci) < 1e-8
    high = dense(h, g, n, (4, 2))
    quintet = dense(h, g, n, (5, 1))
    triplet = [x for x in high if abs(quintet-x).min() > 1e-7][:3]
    np.testing.assert_allclose(e, triplet, atol=1e-9, rtol=0)
    fixed = fci.addons.fix_spin_(SelectedCI(tgen=0, nroots=3), shift=2., ss=2)
    np.testing.assert_allclose(fixed.kernel(h, g, n, 6)[0], e, atol=1e-9)


def test_density_derivatives(water):
    """dE/dx in the fixed space against the density matrices of the root."""
    _, h, g, _, _ = water
    rng = np.random.default_rng(3)
    dh = rng.normal(size=h.shape)
    dg = rng.normal(size=g.shape)
    dh = dh+dh.T
    dg = dg+dg.transpose(1, 0, 2, 3)
    dg = dg+dg.transpose(0, 1, 3, 2)
    dg = .1*(dg+dg.transpose(2, 3, 0, 1))
    s = SelectedCI(tgen=1e-3, conv_tol=1e-13)
    e, c = s.kernel(h, g, 11, 8)
    d1, d2 = s.make_rdm12(c, 11, 8)
    assert abs(np.trace(d1)-8) < 1e-10
    assert abs(np.vdot(h, d1)+.5*np.vdot(g, d2)-e) < 1e-9
    exact = np.vdot(dh, d1)+.5*np.vdot(dg, d2)
    s.freeze(c)
    for step, tol in ((2e-3, 1e-5), (5e-4, 1e-6)):
        x = [s.kernel(h+k*step*dh, g+k*step*dg, 11, 8, ci0=c)[0] for k in (-2, -1, 1, 2)]
        assert abs((x[0]-8*x[1]+8*x[2]-x[3])/(12*step)-exact) < tol


def test_options(water, model):
    _, h, g, _, _ = water
    s = SelectedCI(tgen=1e-3, conv_tol=1e-12)
    e, c = s.kernel(h, g, 11, 8)
    assert len(c) > sci.DENSE
    direct = SelectedCI(tgen=1e-3, conv_tol=1e-12)
    assert abs(direct.kernel(h, g, 11, 8, max_memory=1e-3)[0]-e) < 1e-10
    small = SelectedCI(tgen=1e-3, max_dets=800)
    e1, c1 = small.kernel(h, g, 11, 8)
    assert e1 > e and len(c1) <= 800 and not small.converged
    assert abs(small.spin_square(c1, 11, 8)[0]) < 1e-9
    ref = SelectedCI(tgen=1e-3, refs=[[2, 2, 2, 1, 1]])
    assert abs(ref.kernel(h, g, 11, 8)[0]-e) < 2e-3
    x = sci.from_fci(sci.to_fci(c, 11, 8), 11, 8)
    assert abs(np.asarray(x) @ np.asarray(x)-1) < 1e-10
    assert s.large_ci(c, 11, 8, return_strs=False)[0][1] == [0, 1, 2, 3]
    n, h, g = model
    for kw, opt in ((dict(wfnsym='A1'), {}), ({}, dict(selection='csf')), ({}, dict(tgen=-1)),
                    ({}, dict(refs=[[2, 2]])), (dict(nroots=1000), {}),
                    ({}, dict(ss=0, selection='determinant', spin_complete=False))):
        with pytest.raises(ValueError):
            SelectedCI(**opt).kernel(h, g, n, 6, **kw)
    with pytest.raises(ValueError):
        SelectedCI(None, unknown=1)
    with pytest.raises(ValueError):
        s.make_rdm1(np.ones(3), n, 6)
    with pytest.raises(ValueError):
        SelectedCI().kernel(h, g+np.arange(6)[:, None, None, None], n, 6)


def test_casci_extrapolation(water):
    mf, _, _, ecore, e = water
    mc = mcscf.CASCI(mf, 11, 8)
    mc.fcisolver = SelectedCI(mf.mol, tgen=1e-5)
    mc.kernel()
    x = sci.pt2(mc)
    assert abs(x['e_var'][0]-mc.e_tot) < 1e-9
    fit = sci.extrapolate(mc)
    error = mc.e_tot-e-ecore
    assert abs(fit['linear'][0]-e-ecore) < .2*error
    assert np.all(np.diff(fit['e_var'][:, 0]) <= 1e-10) and fit['converged'].all()
    mc, occ = sci.natural_orbitals(mc)
    dm = mc.fcisolver.make_rdm1(mc.ci, 11, 8)
    assert abs(occ.sum()-8) < 1e-8 and abs(dm-np.diag(dm.diagonal())).max() < 1e-3
    assert e+ecore-1e-9 < mc.e_tot < e+ecore+1e-3
    y = np.array([-1., -.5, -.1])
    np.testing.assert_allclose(sci.fit(-3-1.1*y, y)['linear'], -3, atol=1e-12)


def test_casscf():
    mol = gto.M(atom='N 0 0 0; N 0 0 1.4', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)

    def run(solver=None, nroots=1):
        mc = mcscf.CASSCF(mf, 6, 6)
        mc.conv_tol = 1e-10
        if solver is not None:
            mc.fcisolver = solver
        if nroots > 1:
            mc = mc.state_average_([1/nroots]*nroots)
        mc.kernel()
        assert mc.converged
        return mc
    ref = run()
    assert abs(run(SelectedCI(mol, tgen=0)).e_tot-ref.e_tot) < 1e-8
    mc = run(SelectedCI(mol, tgen=1e-3))
    assert len(mc.ci) < 400 and -1e-9 < mc.e_tot-ref.e_tot < 1e-3
    # In a frozen space the converged orbitals are a stationary point.
    mc.fcisolver.freeze(mc.ci)
    mo = mc.mo_coeff
    rng = np.random.default_rng(5)
    x = rng.normal(size=(18, 18))
    x[4:10, 4:10] = 0                              # active-active is not optimized
    ci = mcscf.CASCI(mf, 6, 6)
    ci.fcisolver = mc.fcisolver
    from scipy.linalg import expm
    e = [ci.kernel(mo @ expm(t*(x-x.T)))[0] for t in (-1e-3, 1e-3)]
    assert abs(e[1]-e[0])/2e-3 < 1e-4
    full = run(SelectedCI(mol, tgen=0, ss=0), 3)
    part = run(SelectedCI(mol, tgen=1e-3, ss=0), 3)
    assert -1e-9 < part.e_tot-full.e_tot < 3e-3
    s = part.fcisolver
    assert max(abs(sci.SelectedCI.spin_square(s, c, 6, 6)[0]) for c in part.ci) < 1e-8


def test_orca_data():
    """Tight ICE-CI equals the FCI limit; matched thresholds agree to 1e-6 Eh."""
    path = Path(__file__).parents[1]/'benchmarks'/'data'/'selected_ci_orca7.json'
    data = json.loads(path.read_text())['water']
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 12, 8)
    for tgen in ('1e-2', '1e-3', '1e-4'):
        mc.fcisolver = SelectedCI(mol, tgen=float(tgen))
        mc.kernel()
        assert abs(mc.e_tot-data['CFGs'][tgen]['energies'][0]) < 1e-6
    # Three singlets of three symmetries, not lost in the Davidson iterations.
    mc.fcisolver = SelectedCI(mol, tgen=1e-4, nroots=3, ss=0)
    mc.kernel()
    np.testing.assert_allclose(mc.e_tot, data['singlets']['1e-4']['energies'], atol=5e-5)
    mc.fcisolver = direct_spin1.FCI()
    mc.ci = None
    mc.kernel()
    assert abs(mc.e_tot-data['CFGs']['tight']['energies'][0]) < 2e-8


def test_initial_selection_against_full_matrix(model):
    """Initial Eq. 38. More than one batch and both signs of H_II-H_JJ."""
    n, h, g = model
    ne = (3, 1)
    na, nb = [cistring.num_strings(n, k) for k in ne]
    addr, H = direct_spin1.pspace(h, g, n, ne, np=na*nb)
    H = H[np.ix_(np.argsort(addr), np.argsort(addr))]
    sel = np.arange(0, na*nb, 4)
    refs = sci.Dets(cistring.addrs2str(n, ne[0], sel//nb),
                    cistring.addrs2str(n, ne[1], sel % nb))
    a, b, score = sci._uncontracted(refs, sci._Integrals(h, g, n), n, 1.e-5, False)
    idx = cistring.strs2addr(n, ne[0], a)*nb + cistring.strs2addr(n, ne[1], b)
    ext = np.setdiff1d(np.arange(na*nb), sel)
    delta = H.diagonal()[None, sel] - H.diagonal()[ext, None]
    expected = (H[np.ix_(ext, sel)]**2/delta).sum(axis=1)
    actual = np.zeros(na*nb)
    actual[idx] = score
    assert len(np.unique(idx)) == len(idx)
    assert abs(actual[ext]-expected).max() < 1.e-8


def test_contracted_root_crossing():
    """One electron gives the entire H in the input, with no CI oracle."""
    h = np.diag([0., .2, 2., .1, 5.])
    h[1, 2] = h[2, 1] = .8
    h[0, 3] = h[3, 0] = h[1, 3] = h[3, 1] = .06
    # Initial contributions to orbital 3 cancel exactly. Orbital 2 lowers
    # root 1 through root 0, but remains a spectator at TGen=0.25. The
    # contracted score for 3 is 0.0216 now (0 with equal weights).
    opts = dict(contracted=True, refs=[[1], [0, 1]], nroots=2, tvar=.015, tgen=.25)
    s = SelectedCI(**opts, weights=[1., .4])
    e, ci = s.kernel(h, np.zeros((5,)*4), 5, (1, 0))
    assert s.converged
    assert [z['ndet'] for z in s.history] == [2, 3, 4]
    z = s.history[1]
    assert z['ngen'] == 2
    np.testing.assert_array_equal(z['generator_order'], [1, 0])
    np.testing.assert_allclose(z['generator_overlap'], 1., atol=1.e-14)
    np.testing.assert_allclose(z['generator_e'], [.2, 0.], atol=1.e-14)
    np.testing.assert_allclose(e, np.linalg.eigvalsh(h)[:2], atol=1.e-14)
    for y, x in zip(e, ci):
        v = sci.to_fci(x, 5, (1, 0)).ravel()
        assert np.linalg.norm(h @ v - y*v) < 1.e-12
    equal = SelectedCI(**opts)
    e, ci = equal.kernel(h, np.zeros((5,)*4), 5, (1, 0))
    assert len(ci[0]) == 3
    np.testing.assert_allclose(e, np.linalg.eigvalsh(h[:3, :3])[:2], atol=1.e-14)
    s.tgen = .5
    with pytest.raises(ValueError, match='loses a root'):
        s.kernel(h, np.zeros((5,)*4), 5, (1, 0))


def test_contracted_singular_channel():
    h = np.diag([0., 0., 0., 1.])
    h[0, 1] = h[1, 0] = 1.e-10
    s = SelectedCI(tgen=.25, tvar=1., contracted=True, refs=[[1]])
    e, x = s.kernel(h, np.zeros((4,)*4), 4, (1, 0))
    assert len(x) == 2
    assert e == pytest.approx(-1.e-10, abs=1.e-16)
    seed = sci.SCIvector([1.], sci.Dets([1], [0]))
    with pytest.raises(ValueError, match='singular external'):
        s.pt2(h, np.zeros((4,)*4), seed, 4, (1, 0))
    h[1, 1] = -5.e-14
    # The sign and size of a small, finite denominator must survive.
    energy = s.pt2(h, np.zeros((4,)*4), seed, 4, (1, 0))['e2'][0]
    assert energy == pytest.approx(2.e-7, abs=1.e-16)


@pytest.mark.parametrize('mode', ['configuration', 'determinant'])
def test_contracted_state_average(model, mode):
    """Spin-completed generating spaces and full-CI limit from two seeds."""
    n, h, g = model
    ne = (3, 2)
    s = SelectedCI(tgen=0., tvar=0., selection=mode, contracted=True,
                   nroots=3, refs=[[2, 2, 1], [2, 1, 2]], weights=[.7, .2, .1])
    e, roots = s.kernel(h, g, n, ne)
    np.testing.assert_allclose(e, dense(h, g, n, ne)[:3], atol=1.e-10, rtol=0)
    assert s.converged and len(roots) == 3
    assert roots[0].dets == roots[0].dets.spin_complete()


def test_reject_bad_spaces(model):
    n, h, g = model
    for args in (([1, 3], [1, 1]), ([-1], [1]), ([1.5], [1])):
        with pytest.raises(ValueError):
            sci.Dets(*args)
    for options in (dict(tvar=np.nan), dict(tgen=np.inf), dict(tgen=4.), dict(refs=[]),
                    dict(weights=[np.nan]), dict(nroots=0), dict(max_dets=0),
                    dict(fixed=sci.Dets([1 << n], [1]))):
        with pytest.raises(ValueError):
            SelectedCI(**options).kernel(h, g, n, (1, 1))
    with pytest.raises(ValueError, match='real'):
        sci.SCIvector([1j], sci.Dets([1], [1]))
    with pytest.raises(ValueError, match='real'):
        sci.from_fci(np.eye(2)*1j, 2, (1, 1))


def test_contracted_davidson(water):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('need CUDA for the Davidson comparison')
    _, h, g, _, _ = water
    opts = dict(tgen=1.e-3, tvar=1.e-9, contracted=True, conv_tol=1.e-12,
                ss=0., ss_shift=.5)
    cpu, gpu = SelectedCI(**opts), SelectedCI(**opts, gpu=True)
    ex, x = cpu.kernel(h, g, 11, 8)
    ey, y = gpu.kernel(h, g, 11, 8)
    assert cpu.converged and gpu.converged and len(x) > sci.DENSE
    assert x.dets == y.dets
    assert abs(ex-ey) < 1.e-10 and abs(abs(x @ y)-1.) < 1.e-9
    gpu.fixed = x.dets
    with pytest.raises(MemoryError, match='GPU Davidson'):
        gpu.kernel(h, g, 11, 8, max_memory=1.e-3)


def test_selected_ci_with_gpu_orbitals():
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('need CUDA for the orbital step')
    pytest.importorskip('gpu4pyscf')
    from electrolites.casscf_gpu import CASSCF
    mol = gto.M(atom='N 0 0 0; N 0 0 1.2', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    device = CASSCF(mf, 6, 6, density_fit=True)
    host = mcscf.CASSCF(mf.density_fit(auxbasis=device.with_df.auxbasis), 6, 6)
    device.fcisolver = SelectedCI(mol, tgen=0., contracted=True)
    for mc in (host, device):
        mc.conv_tol = 1.e-10
        mc.kernel(mf.mo_coeff)
        assert mc.converged
    assert isinstance(device.ci, sci.SCIvector)
    assert abs(device.e_tot-host.e_tot) < 1.e-8
