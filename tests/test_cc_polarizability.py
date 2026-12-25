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
        return -.5*(m+m.T).real, .5*(s+s.T).real
    return alpha


CASES = [('rhf', dict(atom=WATER, frozen=1)),
         ('uhf', dict(atom='N .1 .05 0; H .08 .82 .55; H .13 -.76 .59', frozen=1, spin=1,
                      method=scf.UHF)),
         ('rohf', dict(atom='N .1 .05 0; H .08 .82 .55; H .13 -.76 .59', spin=1, method=scf.ROHF))]


@pytest.mark.parametrize('name,setup', CASES, ids=[c[0] for c in CASES])
def test_determinant_operators(name, setup):
    mc = _cc(**setup)
    ref = _exact_cc(mc)
    out = cp.polarizability(mc, FREQS, eom=True, tol=1e-9)
    for k, w in enumerate(FREQS):
        lr, eom = ref(w)
        assert abs(out['alpha'][k]-lr).max() < 1e-6, (w, out['alpha'][k], lr)
        assert abs(out['alpha_eom'][k]-eom).max() < 1e-6
    assert abs(out['alpha']-out['alpha_eom']).max() > 1e-5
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
        return 2*np.einsum('xk,yk,k->xy', d, d, gap/(gap**2-(w*w).real))
    return alpha, d, gap


def test_two_electrons_equal_fci():
    mc = _cc('He 0 0 0; H .3 .5 .6', '6-31g**', charge=1)
    H, R, _, _ = _determinants(mc)
    fci, d, gap = _fci(H, R)
    freqs = [0., .3, .4j]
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
    steps = 1e-3, 5e-4
    out = cp.polarizability(mc, [e+x for s in steps for x in (-s, s)], eom=True, tol=1e-9)
    for key in ('alpha', 'alpha_eom'):
        t = np.trace(out[key], axis1=1, axis2=2)
        r = [(t[2*k]-t[2*k+1])*s/2 for k, s in enumerate(steps)]
        assert r[0] > 1e-3
        assert r[0] == pytest.approx(r[1], rel=2e-3)


def test_translation_and_rotation():
    mc = _cc(WATER, '6-31g', frozen=1)
    q = np.linalg.qr(np.array([[.3, .8, -.2], [1.1, .2, .4], [.1, -.5, .9]]))[0]
    mol = mc.mol.copy()
    mol.set_geom_(mc.mol.atom_coords() @ q.T+[1., -2., 3.], unit='B')
    new = _solve(cc.CCSD(scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9), frozen=1))
    a, b = (cp.polarizability(m, .1, eom=True, tol=1e-9) for m in (mc, new))
    for key in ('alpha', 'alpha_eom'):
        assert abs(q @ a[key] @ q.T-b[key]).max() < 1e-6


def test_size_extensivity():
    one = 'Li 0 0 0; H 0 0 1.6'
    a = cp.polarizability(_cc(one), .05, eom=True, tol=1e-9)
    b = cp.polarizability(_cc(one+'; Li 0 5000 0; H 0 5000 1.6'), .05, eom=True, tol=1e-9)
    assert abs(b['alpha']-2*a['alpha']).max() < 1e-5
    assert abs(b['alpha_eom']-2*a['alpha_eom']).max() > 1e-3


def test_restart_of_the_response_subspace():
    mc = _cc(WATER, '6-31g', frozen=1)
    a = cp.polarizability(mc, .1, tol=1e-9)['alpha']
    b = cp.polarizability(mc, .1, tol=1e-9, max_space=24)['alpha']
    assert abs(a-b).max() < 1e-7


def test_rejected_input():
    mc = _cc('H 0 0 0; F 0 0 .92')
    for bad in (.1+.1j, np.nan, [[.1]], 'a'):
        with pytest.raises(ValueError):
            cp.polarizability(mc, bad)
    with pytest.raises(ValueError, match='max_memory'):
        cp.polarizability(mc, max_memory=1e-6)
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
