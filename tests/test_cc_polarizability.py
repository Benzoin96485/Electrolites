"""CCSD polarizabilities against determinant algebra, FCI and finite fields."""
import numpy as np
import pytest
from pyscf import ao2mo, cc, dft, gto, scf
from pyscf.cc import dfccsd as pyscf_dfccsd
from pyscf.fci import cistring

from electrolites import cc_polarizability as cp

WATER = 'O .1 .05 0; H .08 .82 .55; H .13 -.76 .59'
FREQS = [0., .1, .15j]


def _cc(atom, basis='sto-3g', frozen=None, method=scf.RHF, df=False, **kw):
    mol = gto.M(atom=atom, basis=basis, verbose=0, **kw)
    mf = method(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    mc = pyscf_dfccsd.RCCSD(mf, frozen=frozen) if df else cc.CCSD(mf, frozen=frozen)
    return _solve(mc)


def _solve(mc, eris=None):
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-9, 200
    mc.kernel(eris=eris)
    assert mc.converged
    return mc


# ------------------------------------------- determinant-space reference
def _determinants(mc):
    """Active-space Hamiltonian and dipole as dense determinant matrices."""
    mf = mc._scf
    mol = mf.mol
    unrestricted = isinstance(mc.t1, tuple)
    c = mc.mo_coeff if unrestricted else (mc.mo_coeff,)*2
    mask = mc.get_frozen_mask() if unrestricted else (mc.get_frozen_mask(),)*2
    occ = mc.mo_occ if unrestricted else (mc.mo_occ/2,)*2
    act = [c[s][:, mask[s]] for s in (0, 1)]
    core = [c[s][:, ~mask[s] & (occ[s] > 0)] for s in (0, 1)]
    nocc = mc.nocc if unrestricted else (mc.nocc,)*2
    dc = np.array([x @ x.T for x in core])
    h = mf.get_hcore()+scf.uhf.get_veff(mol, dc)
    E = []
    for s in (0, 1):
        n = act[s].shape[1]
        link = cistring.gen_linkstr_index(range(n), nocc[s])
        e = np.zeros((n, n, len(link), len(link)))
        for i, table in enumerate(link):
            for p, q, j, sign in table:
                e[p, q, j, i] = sign
        E.append(e)
    na, nb = E[0].shape[-1], E[1].shape[-1]
    E = [np.einsum('pqij,kl->pqikjl', E[0], np.eye(nb)).reshape(*E[0].shape[:2], na*nb, na*nb),
         np.einsum('pqij,kl->pqkilj', E[1], np.eye(na)).reshape(*E[1].shape[:2], na*nb, na*nb)]
    H = np.zeros((na*nb,)*2)
    half = []
    for s in (0, 1):
        g = ao2mo.general(mol, (act[s],)*4, compact=False).reshape((act[s].shape[1],)*4)
        h1 = act[s].T @ h[s] @ act[s]-.5*np.einsum('prrq->pq', g)
        H += np.tensordot(h1, E[s], 2)
        half.append(np.tensordot(g, E[s], 2))
        H += .5*np.einsum('pqij,pqjk->ik', E[s], half[s], optimize=True)
    g = ao2mo.general(mol, (act[0], act[0], act[1], act[1]), compact=False)
    g = g.reshape(act[0].shape[1], act[0].shape[1], act[1].shape[1], act[1].shape[1])
    H += np.einsum('pqij,pqjk->ik', E[0], np.tensordot(g, E[1], 2), optimize=True)
    r = mol.intor('int1e_r')
    R = [sum(np.tensordot(act[s].T @ x @ act[s], E[s], 2) for s in (0, 1)) for x in r]
    return H, R, E, nocc


def _exact_cc(mc):
    """CCSD response from exponentials of operators, all by matrix products."""
    H, R, E, nocc = _determinants(mc)
    n = len(H)
    ref = np.eye(n)[0]
    tau, ops = [], [[(a, i) for a in range(nocc[s], len(E[s])) for i in range(nocc[s])]
                    for s in (0, 1)]
    single = [[E[s][a, i] for a, i in ops[s]] for s in (0, 1)]
    tau += single[0]+single[1]
    tau += [x @ y for x in single[0] for y in single[1]]
    for s in (0, 1):
        tau += [E[s][a, i] @ E[s][b, j] for a, i in ops[s] for b, j in ops[s] if a > b and i > j]
    tau = np.array(tau)
    det = tau @ ref                              # signed determinants

    def expm(t):
        out, term = np.eye(n), np.eye(n)
        for k in range(1, 2*sum(nocc)+1):
            term = term @ t/k
            out = out+term
        return out

    def bar(op, t):
        return expm(-t) @ op @ expm(t)

    amp = np.zeros(len(tau))
    for _ in range(60):
        t = np.tensordot(amp, tau, 1)
        hb = bar(H, t)
        res = det @ hb @ ref
        A = det @ (hb @ (tau @ ref).T-np.einsum('kij,j->ik', tau, hb @ ref))
        if abs(res).max() < 1e-12:
            break
        amp = amp-np.linalg.solve(A, res)
    assert abs(res).max() < 1e-11
    row = ref @ hb @ (tau @ ref).T               # <HF|[Hbar, tau]|HF>
    lam = -np.linalg.solve(A.T, row)
    left = ref+lam @ det
    comm = np.array([hb @ x-x @ hb for x in tau])
    F = np.array([[left @ (c @ (y @ ref)-y @ (c @ ref)) for y in tau] for c in comm])
    rb = [bar(x, t) for x in R]
    xi = np.array([det @ x @ ref for x in rb])
    eta = np.array([[left @ (x @ (y @ ref)-y @ (x @ ref)) for y in tau] for x in rb])

    # EOM: biorthogonal states of Hbar in {HF, S, D}
    space = np.vstack((ref, det))
    e, right = np.linalg.eig(space @ hb @ space.T)
    inverse = np.linalg.inv(right)
    ground = np.argmin(abs(e-ref @ hb @ ref))
    l0 = left @ space.T
    mean = np.array([left @ x @ ref for x in rb])
    a = np.array([(l0 @ (space @ x @ space.T-m*np.eye(len(space)))) for x, m in zip(rb, mean)])
    a = a @ right
    b = (inverse @ (np.array([space @ x @ ref for x in rb])).T).T
    keep = np.arange(len(e)) != ground
    gap = (e-e[ground])[keep]

    def alpha(w):
        x = {z: -np.linalg.solve(A-z*np.eye(len(A)), xi.T) for z in (w, -w)}
        m = eta @ x[w]+(eta @ x[-w]).T+x[-w].T @ F @ x[w]
        s = sum((a[:, keep]/(gap-z)) @ b[:, keep].T for z in (w, -w))
        return -.5*(m+m.T), .5*(s+s.T)
    return alpha


CASES = [('rhf', dict(atom=WATER, frozen=1)),
         ('uhf', dict(atom='N .1 .05 0; H .08 .82 .55; H .13 -.76 .59', frozen=1, spin=1,
                      method=scf.UHF)),
         ('rohf', dict(atom='N .1 .05 0; H .08 .82 .55; H .13 -.76 .59', spin=1, method=scf.ROHF))]


@pytest.mark.parametrize('name,setup', CASES, ids=[c[0] for c in CASES])
def test_determinant_operators(name, setup):
    mc = _cc(**setup)
    ref = _exact_cc(mc)
    freqs = FREQS+[.23+.037j, -.37+.048j]
    out = cp.polarizability(mc, freqs, eom=True, tol=1e-9)
    for k, w in enumerate(freqs):
        lr, eom = ref(w)
        assert abs(out['alpha'][k]-lr).max() < 1e-6, (w, out['alpha'][k], lr)
        assert abs(out['alpha_eom'][k]-eom).max() < 1e-6
    assert abs(out['alpha']-out['alpha_eom']).max() > 1e-5
    assert abs((out['alpha']-out['alpha_eom']).imag).max() > 1e-6
    assert abs(out['alpha'][-1].imag).max() > 1.e-4
    assert out['lambda_error'] < 1e-6


def test_spin_orbital_form_equals_closed_shell_form():
    mc = _cc(WATER, '6-31g', frozen=1)
    a = cp.polarizability(mc, FREQS, eom=True, tol=1e-9)
    b = cp.polarizability(_solve(cc.UCCSD(mc._scf.to_uhf(), frozen=1)), FREQS, eom=True, tol=1e-9)
    for key in ('alpha', 'alpha_eom'):
        assert abs(a[key]-b[key]).max() < 1e-6


def _fci(H, R):
    e, c = np.linalg.eigh(H)
    d = np.array([c[:, 0] @ x @ c[:, 1:] for x in R])
    gap = e[1:]-e[0]

    def alpha(w):
        return 2*np.einsum('xk,yk,k->xy', d, d, gap/(gap**2-w*w))
    return alpha, d, gap


def test_two_electrons_equal_fci():
    mc = _cc('He 0 0 0; H .3 .5 .6', '6-31g**', charge=1)
    H, R, _, _ = _determinants(mc)
    fci, d, gap = _fci(H, R)
    freqs = [0., .3, .4j, .32+.05j, -.1+.04j]
    out = cp.polarizability(mc, freqs, eom=True, tol=1e-9)
    for k, w in enumerate(freqs):
        assert abs(out['alpha'][k]-fci(w)).max() < 1e-7
        assert abs(out['alpha_eom'][k]-fci(w)).max() < 1e-7
    # Casimir-Polder integral against the London double sum
    f = (d**2).sum(axis=0)/3
    london = 6*np.einsum('i,j,ij->', f, f, 1/(gap[:, None]+gap))
    assert cp.c6(mc, npoints=20, scale=1.)['c6'] == pytest.approx(london, rel=1e-6)


@pytest.mark.parametrize('df', [False, True])
def test_unrelaxed_finite_field(df):
    """The field enters the CCSD Fock matrix after the SCF."""
    mc = _cc(WATER, '6-31g', frozen=1, df=df)
    alpha = cp.polarizability(mc, tol=1e-9)['alpha']
    c = mc.mo_coeff[:, mc.get_frozen_mask()]
    r = np.array([c.T @ x @ c for x in mc.mol.intor('int1e_r')])
    no = mc.nocc

    def energy(f):
        eris = mc.ao2mo()
        eris.fock = eris.fock+np.tensordot(f, r, 1)
        new = _solve(mc.copy(), eris)
        # frozen-core and occupied expectation values are linear in the field
        assert abs(eris.fock-np.diag(eris.fock.diagonal()))[:no, no:].max() < .1
        return new.e_corr
    e0 = energy(np.zeros(3))
    axis = np.array([.3, .8, .52])
    axis /= np.linalg.norm(axis)
    d = [-(energy(h*axis)+energy(-h*axis)-2*e0)/h**2 for h in (.004, .008)]
    exact = axis @ alpha @ axis
    assert abs(d[0]-exact) < 1e-3
    assert (4*d[0]-d[1])/3 == pytest.approx(exact, abs=3e-6)


def test_relaxed_definition():
    """CCSD is FCI for two electrons, where the orbitals do not matter."""
    mc = _cc('He 0 0 0; H .3 .5 .6', '6-31g', charge=1)
    fci = _fci(*_determinants(mc)[:2])[0]
    errors = [abs(cp.relaxed_polarizability(mc, h)['alpha']-fci(0.)).max() for h in (.004, .008)]
    assert max(errors) < 3e-6

    # for more electrons the two definitions differ
    mc = _cc('Li 0 0 0; H 0 .4 1.5')
    relaxed = cp.relaxed_polarizability(mc, .002)
    lr = cp.polarizability(mc)
    assert relaxed['route'] == 'energy' and relaxed['definition'] != lr['definition']
    assert 1e-3 < abs(relaxed['alpha']-lr['alpha']).max() < 3
    # PySCF stores an ROHF reference as a UHF object that is not stationary
    with pytest.raises(ValueError, match='ROHF'):
        cp.relaxed_polarizability(_cc(**CASES[2][1]))


def test_poles_and_residue():
    mc = _cc(WATER, '6-31g', frozen=1)
    roots = mc.eomee_ccsd_singlet(nroots=3)[0]
    e = roots[0]
    # alpha = r/(w_k - w) + smooth: r from the odd part around the EOM root
    steps = np.array([1e-3, 5e-4, 2.5e-4])
    points = [e+x for s in steps for x in (-s, s, 1j*s)]
    out = cp.polarizability(mc, points, eom=True, tol=1e-9)
    residues = []
    for key in ('alpha', 'alpha_eom'):
        t = out[key]
        real = steps[:, None, None]*(t[::3]-t[1::3]).real/2
        damped = steps[:, None, None]*t[2::3].imag
        assert real[0].trace() > 1e-3
        assert real[0].trace() == pytest.approx(real[1].trace(), rel=2e-3)
        # Both limits recover the same tensor despite different regular
        # backgrounds on the real axis and above the pole.
        err = abs(damped-real).max(axis=(1, 2))
        assert np.all(err[1:] < .35*err[:-1])
        residues.append((4*damped[2]-damped[1])/3)
        assert abs((4*real[2]-real[1])/3-residues[-1]).max() < 2.e-7
    assert abs(residues[0]-residues[1]).max() > 1.e-5


def test_translation_and_rotation():
    mc = _cc(WATER, '6-31g', frozen=1)
    q = np.linalg.qr(np.array([[.3, .8, -.2], [1.1, .2, .4], [.1, -.5, .9]]))[0]
    mol = mc.mol.copy()
    mol.set_geom_(mc.mol.atom_coords() @ q.T+[1., -2., 3.], unit='B')
    new = _solve(cc.CCSD(scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9), frozen=1))
    a, b = (cp.polarizability(m, [.1, .2+.025j], eom=True, tol=1e-9) for m in (mc, new))
    for key in ('alpha', 'alpha_eom'):
        assert abs(q @ a[key] @ q.T-b[key]).max() < 1e-6


def test_size_extensivity():
    one = 'Li 0 0 0; H 0 0 1.6'
    points = [.05, .05+.02j]
    a = cp.polarizability(_cc(one), points, eom=True, tol=1e-9)
    b = cp.polarizability(_cc(one+'; Li 0 5000 0; H 0 5000 1.6'), points, eom=True, tol=1e-9)
    assert abs(b['alpha']-2*a['alpha']).max() < 1e-5
    assert np.all(abs(b['alpha_eom']-2*a['alpha_eom']).max(axis=(1, 2)) > 1e-3)


def test_restart_of_the_response_subspace():
    mc = _cc(WATER, '6-31g', frozen=1)
    a = cp.polarizability(mc, .1, tol=1e-9)['alpha']
    b = cp.polarizability(mc, .1, tol=1e-9, max_space=24)['alpha']
    assert abs(a-b).max() < 1e-7


def test_rejected_input():
    mc = _cc('H 0 0 0; F 0 0 .92')
    for bad in (complex(.1, np.inf), complex(np.nan, .1), np.nan, [[.1]], 'a', [], True):
        with pytest.raises(ValueError, match='frequencies must be finite|expected one frequency'):
            cp.polarizability(mc, bad)
    for mem in (1.e-6, -1., np.inf, np.nan, 'small', True):
        with pytest.raises(ValueError, match='max_memory'):
            cp.polarizability(mc, max_memory=mem)
    wrong = mc.copy()
    wrong.mo_coeff = mc.mo_coeff.astype(complex)
    with pytest.raises(ValueError, match='real orbitals'):
        cp.polarizability(wrong, .1+.03j)
    with pytest.raises(ValueError, match='tolerance'):
        cp.polarizability(mc, tol=0)
    with pytest.raises(ValueError, match='route'):
        cp.relaxed_polarizability(mc, route='dipole')
    wrong = mc.copy()
    wrong.t1, wrong.t2 = mc.t1, mc.t2*1.01
    with pytest.raises(ValueError, match='amplitudes'):
        cp.polarizability(wrong)
    cp.polarizability(mc)
    wrong = mc.copy()
    wrong.l1, wrong.l2 = mc.l1, mc.l2*1.1
    with pytest.raises(ValueError, match='Lambda'):
        cp.polarizability(wrong)
    ks = mc.copy()
    ks._scf = dft.RKS(mc.mol, xc='pbe')
    with pytest.raises(ValueError, match='Hartree-Fock'):
        cp.polarizability(ks)
    with pytest.raises(ValueError, match='converge'):
        cp.polarizability(cc.CCSD(mc._scf))


def test_damped_at_bright_pole_and_time_propagation():
    from benchmarks.ccsd_damping import two_electrons, finite_kick
    model, exact = two_electrons()
    assert abs(model.e_tot-exact.e_tot) < 2.e-11
    z = .35+.08j
    widths = np.array([.008, .004, .002, .001])
    points = [z, -z.conjugate(), z.conjugate(), -z, z, *list(exact.root+1j*widths)]
    out = cp.polarizability(model, points, eom=True, tol=2.e-10, max_space=24)
    assert np.array_equal(out['frequency'], points)
    assert out['residual'] < 2.e-10
    assert out['lambda_error'] < 1.e-8
    assert np.allclose(out['isotropic'], np.trace(out['alpha'], axis1=1, axis2=2)/3)
    target = np.asarray([exact.spectrum(w) for w in points])
    kicks = finite_kick(exact, z)
    for key in ('alpha', 'alpha_eom'):
        x = out[key]
        assert abs(x-x.transpose(0, 2, 1)).max() < 1.e-12
        assert x[0, 0, 2].imag > .01
        assert np.array_equal(x[0], x[1].conj())
        assert np.array_equal(x[0], x[2].conj())
        assert np.array_equal(x[0], x[3])
        assert np.array_equal(x[0], x[4])
        assert abs(x[:5]-target[:5]).max() < 2.e-9
        assert abs(x[5:]-target[5:]).max() < 5.e-6
        residue = widths[:, None, None]*x[5:].imag
        errors = abs(residue-exact.residue).max(axis=(1, 2))
        assert np.all(errors[1:] < .35*errors[:-1])
        assert errors[-1] < 1.e-8
        coarse, fine, extrapolated = [abs(k-x[0]).max() for k in kicks]
        assert fine < .3*coarse
        assert extrapolated < 8.e-9


def test_axis_limits_zero_sources_and_pole():
    # Only z couples to the dipole in this minimal, axial basis.
    m = _cc('H 0 0 0; H 0 0 1.3')
    root = m.eomee_ccsd_singlet(nroots=1)[0]
    axes = cp.polarizability(m, [0., .12, .08j], eom=True, tol=1.e-10)
    w = [.12+1.e-8j, 1.e-8+.08j, root+.001j, .12, .08j]
    out = cp.polarizability(m, w, eom=True, tol=1.e-10)
    for key in ('alpha', 'alpha_eom'):
        assert np.isrealobj(axes[key])
        x = out[key]
        assert np.iscomplexobj(x)
        assert abs(x[:, :2]).max() < 1.e-12
        assert abs(x[:, :, :2]).max() < 1.e-12
        assert abs(x[:2].real-axes[key][1:]).max() < 1.e-10
        assert abs(x[3:]-axes[key][1:]).max() < 1.e-10
        assert x[2, 2, 2].imag > 1.e3
    with pytest.raises(RuntimeError, match='pole|singular'):
        cp.polarizability(m, root, tol=1.e-10)
    # No dipole-accessible excitations in an s-only atom.
    dark = _cc('He 0 0 0', basis='6-31g')
    ans = cp.polarizability(dark, .9+.03j, eom=True)
    assert not np.any(ans['alpha']) and not np.any(ans['alpha_eom'])


def test_damped_restart_and_scalar_api():
    mc = _cc(WATER, '6-31g', frozen=1)
    z = .18+.022j
    scalar = cp.polarizability(mc, z, tol=1.e-9)
    batch = cp.polarizability(mc, [z], eom=True, tol=1.e-9, max_space=24)
    assert scalar['frequency'] == z and np.isscalar(scalar['isotropic'])
    assert 'alpha_eom' not in scalar and scalar['alpha'].shape == (3, 3)
    assert batch['alpha_eom'].shape == batch['alpha'].shape == (1, 3, 3)
    assert abs(scalar['alpha']-batch['alpha'][0]).max() < 5.e-8
    assert abs(scalar['isotropic']-batch['isotropic'][0]) < 5.e-8


def test_complex_shift_equations():
    mc = _cc(WATER, frozen=1)
    c, r, _ = cp._setup(mc, None)
    src = [cp._source(c, c.operator(op)) for op in r]
    z = .27+.025j
    log = cp.logger.new_logger(mc)
    vec, sol, err = cp._solve(c, src, [z, -z.conjugate()], 1.e-10, 90, 24, log, batched=True)
    assert err < 1.e-10
    for shift, parts in sol.items():
        for source, (x, y) in zip(src, parts):
            b = vec.pack(source)
            ax = vec.pack(cp._jacobian(c, vec.unpack(x)))
            ay = vec.pack(cp._jacobian(c, vec.unpack(y)))
            defect = ax+1j*ay-shift*(x+1j*y)+b
            assert np.linalg.norm(defect) < 2.e-10*np.linalg.norm(b)
    with pytest.raises(ValueError, match='max_memory'):
        cp.polarizability(mc, z, max_memory=.12)
