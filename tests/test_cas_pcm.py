"""Variational PCM for CASCI and CASSCF, NEVPT2 and MP2 in a frozen field."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

from pyscf import ao2mo, fci, gto, mcscf, mp, mrpt, qmmm, scf, solvent
from pyscf.solvent.pcm import PCM

from electrolites import cas_pcm
from electrolites.cas_pcm import SolvatedCAS

H2CO = 'C 0 0 0; O 0 0 1.205; H 0 .943 -.587; H 0 -.943 -.587'


def _pcm(mol, method='C-PCM', eps=78.3553):
    sol = PCM(mol)
    sol.method, sol.eps, sol.lebedev_order = method, eps, 11
    return sol


def _scf(mol, method='C-PCM', eps=78.3553):
    mf = scf.RHF(mol).PCM(_pcm(mol, method, eps))
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)


def _tight(sol):
    sol.conv_tol, sol.conv_tol_grad, sol.conv_tol_charge = 1e-11, 1e-6, 1e-7
    return sol


@pytest.fixture(scope='module')
def mf():
    return _scf(gto.M(atom=H2CO, basis='6-31g', verbose=0))


def _pi(mc):
    """HF orbitals with pi and pi* active."""
    return mc.sort_mo([7, 9])


@pytest.fixture(scope='module')
def ss(mf):
    """CASSCF(2,2) ground state."""
    mc = mcscf.CASSCF(mf, 2, 2)
    return _tight(SolvatedCAS(mc)).run(_pi(mc))


@pytest.fixture(scope='module')
def sa(mf):
    mc = mcscf.CASSCF(mf, 3, 4).state_average_([.5, .3, .2])
    return _tight(SolvatedCAS(mc)).run()


@pytest.fixture(scope='module')
def ci(mf, sa):
    """Singlet CASCI(4,3) on the averaged orbitals, field of the ground state."""
    mc = mcscf.CASCI(mf, 3, 4)
    mc.fix_spin_(ss=0)
    return _tight(SolvatedCAS(mc)).run(sa.mo_coeff)


def _functional(mol, model, ncore, ncas, nelec, weights):
    """Independent: all MO integrals, FCI density matrices and PySCF's PCM energy."""
    h, eri_ao = scf.hf.get_hcore(mol), mol.intor('int2e')
    pcm = _pcm(mol, model.method, model.eps)
    nocc = ncore + ncas

    def energy(mo, cis):
        mo = mo[:, :nocc]
        h1 = mo.T @ h @ mo
        eri = ao2mo.kernel(eri_ao, mo, compact=False).reshape((nocc,) * 4)
        e, dm = 0., 0.
        for w, c in zip(weights, cis):
            c = c / np.linalg.norm(c)
            a1, a2 = fci.direct_spin1.make_rdm12(c, ncas, nelec)
            d1 = np.diag([2.] * ncore + [0.] * ncas)
            d1[ncore:, ncore:] = a1
            d2 = np.einsum('pq,rs->pqrs', d1, d1) - .5 * np.einsum('ps,rq->pqrs', d1, d1)
            d2[ncore:, ncore:, ncore:, ncore:] = a2
            e += w * (np.sum(h1 * d1) + .5 * np.sum(eri * d2))
            dm = dm + w * mo @ d1 @ mo.T
        return e + mol.energy_nuc() + pcm.kernel(dm)[0]
    return energy


def _own(mf, sol):
    mc = sol.base
    return _functional(mf.mol, mf.with_solvent, mc.ncore, mc.ncas, mc.nelecas, sol.weights)


def _rotation(sol, x):
    idx = sol.base.uniq_var_indices(sol.mo_coeff.shape[1], sol.base.ncore, sol.base.ncas, None)
    k = np.zeros(idx.shape)
    k[idx] = x
    return expm(k - k.T)


def test_energy_equals_independent_functional(mf, ss, sa):
    for sol, cis in ((ss, [ss.ci]), (sa, sa.ci)):
        f = _own(mf, sol)
        assert sol.converged
        assert abs(f(sol.mo_coeff, cis) - sol.e_tot) < 1e-10
        e, states = sol.energy(sol.mo_coeff, sol.ci)
        assert abs(e - sol.e_tot) < 1e-10 and np.allclose(states, sol.e_states, atol=1e-9)
        assert abs(sol.weights @ sol.e_states - sol.e_tot) < 1e-11
        assert abs(sol.e_vac_states @ sol.weights + sol.e_pol - sol.e_tot) < 1e-11


@pytest.mark.parametrize('average', (False, True))
def test_gradient_by_finite_differences(mf, ss, sa, average):
    """Orbital and CI derivatives away from the stationary point, zero at it."""
    sol = sa if average else ss
    cis = sol.ci if average else [sol.ci]
    g = sol.gradient()
    assert abs(g['orbital']).max() < 2e-6
    assert max(abs(x).max() for x in g['ci']) < 5e-6
    rng = np.random.default_rng(3)
    n = g['orbital'].size
    mo = sol.mo_coeff @ _rotation(sol, .05 * rng.normal(size=n))
    shape = cis[0].shape
    q = np.array([c.ravel() for c in cis]).T
    q = np.linalg.qr(q + .05 * rng.normal(size=q.shape))[0]
    cis = [v.reshape(shape) for v in q.T]
    g = sol.gradient(mo, cis if average else cis[0])
    assert abs(g['orbital']).max() > 1e-3
    f = _own(mf, sol)
    x = rng.normal(size=n)
    d = [rng.normal(size=c.shape) for c in cis]
    d = [a - np.vdot(a, c) * c for a, c in zip(d, cis)]
    ref = (g['orbital'] @ x, sum(np.vdot(a, b) for a, b in zip(g['ci'], d)))
    slopes = []
    for h in (2e-3, 1e-3):
        orb = f(mo @ _rotation(sol, h * x), cis) - f(mo @ _rotation(sol, -h * x), cis)
        ci = (f(mo, [c + h * a for c, a in zip(cis, d)])
              - f(mo, [c - h * a for c, a in zip(cis, d)]))
        slopes.append(np.array([orb, ci]) / (2 * h))
    assert np.allclose((4 * slopes[1] - slopes[0]) / 3, ref, rtol=0, atol=1e-7)


def test_vacuum_limit(mf):
    mol = mf.mol
    vac = scf.RHF(mol).run(conv_tol=1e-13)
    ref = mcscf.CASSCF(vac, 2, 2)
    sol = SolvatedCAS(ref, _pcm(mol, eps=1.)).run(_pi(ref))
    ref.conv_tol = 1e-11
    ref.kernel(_pi(ref))
    assert abs(sol.e_tot - ref.e_tot) < 1e-9 and abs(sol.e_pol) < 1e-14
    assert abs(sol.nevpt2()['e_corr'] - mrpt.NEVPT(ref).kernel()) < 1e-6


@pytest.mark.parametrize('method', ('C-PCM', 'IEF-PCM', 'SS(V)PE', 'COSMO'))
def test_one_determinant_is_rhf(mf, method):
    ref = mf if method == 'C-PCM' else _scf(mf.mol, method)
    for mc in (mcscf.CASCI(ref, 2, 4), mcscf.CASSCF(ref, 2, 4)):
        sol = SolvatedCAS(mc).run()
        assert abs(sol.e_tot - ref.e_tot) < 1e-10
        assert abs(sol.e_pol - ref.with_solvent.e) < 1e-8


def test_open_shell():
    """One determinant against ROHF, and UMP2 in explicit charges."""
    # not OH: only the cavity grid orients its degenerate pi shell, and the SCF stalls
    mol = gto.M(atom='N 0 0 0; H 0 .8 .64; H 0 -.8 .64', basis='6-31g', spin=1, verbose=0)
    ref = scf.ROHF(mol).PCM(_pcm(mol)).run(conv_tol=1e-12)
    for mc in (mcscf.CASCI(ref, 1, 1), mcscf.CASSCF(ref, 1, 1)):
        assert abs(SolvatedCAS(mc).run().e_tot - ref.e_tot) < 1e-9
    big = _tight(SolvatedCAS(mcscf.CASSCF(ref, 4, 5))).run()
    assert big.converged and big.e_tot < ref.e_tot - 1e-3
    assert abs(big.gradient()['orbital']).max() < 2e-6
    ref = scf.UHF(mol).PCM(_pcm(mol)).run(conv_tol=1e-12)
    field = cas_pcm.ReactionField(mol, ref.with_solvent)
    q = field.charges(field.potential(sum(ref.make_rdm1())))
    s = field.static.surface
    emb = qmmm.mm_charge(scf.UHF(mol), s['grid_coords'], q, radii=1 / s['charge_exp'],
                         unit='Bohr').run(conv_tol=1e-12)
    assert abs(mp.MP2(emb).kernel()[0] - cas_pcm.mp2_pte(ref)['e_corr']) < 1e-7


def test_full_ci_limit():
    """Direct minimization over all determinants, and no orbital dependence."""
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = _scf(mol)
    n, nelec = mol.nao, (2, 2)
    vac = scf.RHF(mol).run()
    e = [_tight(SolvatedCAS(mcscf.CASCI(mf, n, 4))).run(mo).e_tot
         for mo in (mf.mo_coeff, vac.mo_coeff)]
    e.append(SolvatedCAS(mcscf.CASSCF(mf, n, 4)).run().e_tot)
    assert np.ptp(e) < 1e-10
    mo, pcm = mf.mo_coeff, _pcm(mol)
    h1 = mo.T @ mf.get_hcore() @ mo
    h2 = fci.direct_spin1.absorb_h1e(h1, ao2mo.kernel(mol, mo), n, nelec, .5)

    def fun(x):
        s = np.linalg.norm(x)
        c = (x / s).reshape(15, 15)
        dm = mo @ fci.direct_spin1.make_rdm1(c, n, nelec) @ mo.T
        g, v = pcm.kernel(dm)
        hc = fci.direct_spin1.contract_2e(h2, c, n, nelec)
        grad = 2 * (hc + fci.direct_spin1.contract_1e(mo.T @ v @ mo, c, n, nelec)).ravel()
        grad -= c.ravel() * (c.ravel() @ grad)
        return np.vdot(c, hc) + g + mol.energy_nuc(), grad / s
    x0 = np.zeros(225)
    x0[0], x0[1:] = 1., .01
    r = minimize(fun, x0, jac=True, method='BFGS', options={'gtol': 1e-7, 'maxiter': 2000})
    assert abs(r.fun - e[0]) < 1e-9

    # Hellmann-Feynman: here the orbitals carry no error
    with mol.with_common_orig((0, 0, 0)):
        z = mol.intor_symmetric('int1e_r')[2]
    h0, slopes = mf.get_hcore(), []
    ref = _tight(SolvatedCAS(mcscf.CASCI(mf, n, 4))).run()
    for f in (2e-3, 1e-3):
        e = []
        for s in (f, -f):
            vac.get_hcore = lambda *args, s=s: h0 + s * z
            new = _tight(SolvatedCAS(mcscf.CASCI(vac, n, 4), _pcm(mol))).run(mo)
            e.append(new.e_tot - s * mol.atom_charges() @ mol.atom_coords()[:, 2])
        slopes.append((e[1] - e[0]) / (2 * f))
    assert abs((4 * slopes[1] - slopes[0]) / 3 - ref.dip_moment()[2]) < 1e-7


def test_dipole_from_finite_field(mf, ss, sa):
    """Hellmann-Feynman theorem for the state and for the state average.

    The dipole is linear in the residual gradient (2e-7), the energy is not."""
    mol = mf.mol
    with mol.with_common_orig((0, 0, 0)):
        z = mol.intor_symmetric('int1e_r')[2]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, 2]
    h0 = mf.get_hcore()
    for sol in (ss, sa):
        slopes = []
        for f in (2e-3, 1e-3):
            e = []
            for s in (f, -f):
                vac = scf.RHF(mol)
                vac.get_hcore = lambda *args, s=s: h0 + s * z
                mc = mcscf.CASSCF(vac, sol.base.ncas, sol.base.nelecas)
                if sol is sa:
                    mc.state_average_(sa.weights)
                new = _tight(SolvatedCAS(mc, mf.with_solvent)).run(sol.mo_coeff)
                e.append(new.e_tot - s * nuc)
            slopes.append((e[1] - e[0]) / (2 * f))
        assert abs((4 * slopes[1] - slopes[0]) / 3 - sol.dip_moment()[2]) < 1e-5


def test_active_rotation(mf, ss, sa):
    u = np.linalg.qr(np.random.default_rng(1).normal(size=(2, 2)))[0]
    mo = ss.mo_coeff.copy()
    mo[:, 7:9] = mo[:, 7:9] @ u
    mc = mcscf.CASCI(mf, 2, 2)
    a, b = (_tight(SolvatedCAS(mc)).run(x) for x in (ss.mo_coeff, mo))
    assert abs(a.e_tot - ss.e_tot) < 1e-10 and abs(b.e_tot - ss.e_tot) < 1e-10
    assert abs(b.nevpt2()['e_corr'] - ss.nevpt2()['e_corr']) < 1e-7
    # S1 has an active natural orbital with occupation 2, which must stay active
    u = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    mo = sa.mo_coeff.copy()
    mo[:, 6:9] = mo[:, 6:9] @ u
    b = _tight(SolvatedCAS(mcscf.CASCI(mf, 3, 4).state_average_(sa.weights))).run(mo)
    assert np.allclose(b.e_states, sa.e_states, atol=1e-8)
    assert abs(b.nevpt2(2)['e_corr'] - sa.nevpt2(2)['e_corr']) < 1e-7


@pytest.mark.parametrize('method', ('C-PCM', 'IEF-PCM'))
def test_pyscf_solvent_module(mf, method):
    vac = scf.RHF(mf.mol).run()
    mo = mcscf.CASCI(mf, 2, 2).sort_mo([7, 9])
    pcm = _pcm(mf.mol, method)
    pcm.conv_tol = 1e-11
    ref = solvent.PCM(mcscf.CASCI(vac, 2, 2), pcm)
    ref.kernel(mo)
    sol = SolvatedCAS(mcscf.CASCI(vac, 2, 2), _pcm(mf.mol, method)).run(mo)
    assert abs(sol.e_tot - ref.e_tot) < 1e-9


def test_pyscf_casscf_restarted():
    """PySCF 2.13 takes the reaction field in its macro iterations from the
    input orbitals, so one kernel() call reports converged but is not
    self-consistent.  Repeated calls approach the variational energy."""
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='6-31g', verbose=0)
    vac = scf.RHF(mol).run()
    sol = _tight(SolvatedCAS(mcscf.CASSCF(vac, 2, 2), _pcm(mol))).run()
    ref = solvent.PCM(mcscf.CASSCF(vac, 2, 2), _pcm(mol))
    ref.conv_tol, mo, err = 1e-11, vac.mo_coeff, []
    for _ in range(9):
        ref.kernel(mo)
        mo = ref.mo_coeff
        err.append(ref.e_tot - sol.e_tot)
    assert abs(err[0]) > 1e-3 and abs(err[-1]) < 1e-8


def _embedded(mol, field, charges):
    """RHF object in external Gaussian charges, PySCF QM/MM integrals."""
    s = field.static.surface
    return qmmm.mm_charge(scf.RHF(mol), s['grid_coords'], charges,
                          radii=1 / s['charge_exp'], unit='Bohr')


def test_nevpt2_and_mp2_in_explicit_charges(mf, ss, sa):
    mol = mf.mol
    emb = _embedded(mol, ss.field, ss.charges).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(emb, 2, 2)
    mc.conv_tol = 1e-11
    mc.kernel(ss.mo_coeff)
    r = ss.nevpt2()
    assert abs(mc.e_tot - ss.charges @ ss.phi + ss.e_pol - ss.e_tot) < 1e-8
    assert abs(mrpt.NEVPT(mc).kernel() - r['e_corr']) < 1e-6
    assert r['e_tot'] == r['e_ref'] + r['e_corr'] and 'PTE' in r['scheme']
    mc = mcscf.CASCI(_embedded(mol, sa.field, sa.charges), 3, 4)
    mc.fcisolver.nroots = 3
    mc.kernel(sa.mo_coeff)
    assert np.allclose(np.diff(mc.e_tot), np.diff(sa.e_states), atol=1e-8)
    # T1 has a doubly occupied active natural orbital: keep it active
    pt = mrpt.NEVPT(mc, root=1)
    pt.mo_coeff, _, pt.mo_energy = mc.canonicalize(ci=mc.ci[1], cas_natorb=False)
    pt.canonicalized = True
    assert abs(pt.kernel() - sa.nevpt2(1)['e_corr']) < 1e-7

    field = cas_pcm.ReactionField(mol, mf.with_solvent)
    phi = field.potential(mf.make_rdm1())
    emb = _embedded(mol, field, field.charges(phi)).run(conv_tol=1e-12)
    r = cas_pcm.mp2_pte(mf)
    assert abs(mp.MP2(emb).kernel()[0] - r['e_corr']) < 1e-8
    assert abs(r['e_tot'] - mf.e_tot - r['e_corr']) < 1e-12


def test_vertical_excitation(mf, ci):
    neq = ci.vertical(1)
    eq = ci.vertical(1, equilibrium=True)
    frozen = ci.vertical(1, eps_optical=1.)
    assert neq['converged'] and eq['converged']
    assert eq['excitation'] < neq['excitation'] < neq['corrected'] + 1e-12
    assert neq['corrected'] < neq['frozen'] - 1e-5
    same = ci.vertical(1, eps_optical=78.3553)
    assert abs(same['excitation'] - eq['excitation']) < 1e-10
    assert abs(frozen['excitation'] - neq['frozen']) < 1e-9
    assert abs(frozen['corrected'] - neq['frozen']) < 1e-10

    # equilibrium: the independent functional of the excited vector
    f = _functional(mf.mol, mf.with_solvent, 6, 3, (2, 2), [1.])
    assert abs(f(ci.mo_coeff, [eq['ci']]) - eq['e_tot']) < 1e-9
    # nonequilibrium: E_vac + 1/2 p2.Qf.p2 + p2.(Qs-Qf).p1 - 1/2 p1.(Qs-Qf).p1, with
    # PySCF energies G(eps; D) and the bilinear part from the mean density
    act = ci.mo_coeff[:, 6:9]
    core = 2 * ci.mo_coeff[:, :6] @ ci.mo_coeff[:, :6].T
    d1, d2 = (core + act @ fci.direct_spin1.make_rdm1(c, 3, (2, 2)) @ act.T
              for c in (ci.ci, neq['ci']))
    vac = _functional(mf.mol, _pcm(mf.mol, eps=1.), 6, 3, (2, 2), [1.])
    slow, fast = _pcm(mf.mol), _pcm(mf.mol, eps=1.78)

    def bilinear(p):
        return 4 * p.kernel((d1 + d2) / 2)[0] - p.kernel(d1)[0] - p.kernel(d2)[0]
    ref = (vac(ci.mo_coeff, [neq['ci']]) + fast.kernel(d2)[0] + bilinear(slow)
           - bilinear(fast) - slow.kernel(d1)[0] + fast.kernel(d1)[0])
    assert abs(ref - neq['e_tot']) < 1e-9
    r = ci.vertical(1, nevpt2=True)
    assert abs(r['e_corr_ref'] - ci.nevpt2()['e_corr']) < 1e-9
    assert abs(r['excitation_nevpt2'] - r['excitation'] - r['e_corr'] + r['e_corr_ref']) < 1e-12


def test_fast_and_slow_charges_of_cossi_and_barone(mf):
    """J. Chem. Phys. 112, 2427, Eqs. 20, 22 and 25, C-PCM.  Their slow charges
    also polarize the fast ones, so they are eps_opt times larger than ours.
    The charges and the energy agree if the slow-fast term has the factor 1/2.
    Eq. 27 prints 1, which misses the equilibrium energy, Eq. 23, for state 1.
    """
    eps, opt = mf.with_solvent.eps, 1.78
    field = cas_pcm.ReactionField(mf.mol, mf.with_solvent)
    dm = mf.make_rdm1()
    h = mf.get_hcore() - .05*mf.mol.intor('int1e_r')[2]
    e, c = scf.hf.eig(h + mf.get_veff(mf.mol, dm), mf.get_ovlp())
    p1, p2 = field.potential([dm, 2*c[:, :8] @ c[:, :8].T])
    neq = field.nonequilibrium(p1, opt)
    s = field.static._intermediates['K']
    q1 = field.charges(p1)
    slow = (eps-opt)/(eps-1)*q1

    def fast(phi):
        return -(opt-1)/opt*np.linalg.solve(s, phi + s @ slow)

    def energy(phi, factor):
        return (.5*fast(phi) @ phi + slow @ phi - .5*slow @ p1
                + factor*slow @ s @ fast(phi) - .5*slow @ s @ fast(p1))
    assert abs(fast(p1) - (opt-1)/(eps-1)*q1).max() < 1e-10
    assert abs(slow/opt - neq.slow).max() < 1e-10
    assert abs(fast(p2) + slow - neq.charges(p2)).max() < 1e-10
    assert abs(energy(p2, .5) - neq.energy(p2)) < 1e-10
    assert abs(energy(p1, .5) - field.energy(p1)) < 1e-10
    assert abs(energy(p1, 1.) - field.energy(p1)) > 1e-4


def test_nonequilibrium_casscf(mf, ss):
    """The reference state itself has no nonequilibrium correction, and an
    excited state gains energy from orbital relaxation."""
    mc = mcscf.CASSCF(mf, 2, 2)
    same = SolvatedCAS(mc, slow_dm=ss.dm, eps_optical=1.78).run(ss.mo_coeff)
    assert abs(same.e_tot - ss.e_tot) < 1e-9
    with pytest.raises(ValueError, match='equilibrium'):
        same.vertical(1)
    mc = mcscf.CASSCF(mf, 2, 2).state_specific_(1)
    exc = _tight(SolvatedCAS(mc, slow_dm=ss.dm, eps_optical=1.78)).run(ss.mo_coeff)
    assert exc.converged and abs(exc.gradient()['orbital']).max() < 2e-6
    assert exc.e_tot < ss.vertical(1)['e_tot']


def test_casci_field_of_one_root(mf):
    mc = mcscf.CASCI(mf, 3, 4)
    mc.fcisolver.nroots = 3
    f = _functional(mf.mol, mf.with_solvent, 6, 3, (2, 2), [1.])
    for k in (0, 1):
        sol = _tight(SolvatedCAS(mc, state=k)).run()
        assert sol.converged and abs(sol.e_tot - sol.e_states[k]) < 1e-11
        assert abs(f(sol.mo_coeff, [sol.ci[k]]) - sol.e_tot) < 1e-9
        assert max(abs(x).max() for x in sol.gradient()['ci']) < 1e-6
    avg = SolvatedCAS(mc, weights=[.5, .3, .2]).run()
    ref = SolvatedCAS(mcscf.CASCI(mf, 3, 4).state_average_([.5, .3, .2])).run()
    assert np.allclose(avg.e_states, ref.e_states, atol=1e-9)


def test_mixed_spin_average(mf):
    solvers = [fci.direct_spin1.FCI(mf.mol) for _ in range(2)]
    solvers[1].spin = 2
    mc = mcscf.CASSCF(mf, 3, 4)
    mcscf.state_average_mix_(mc, solvers, [.5, .5])
    sol = SolvatedCAS(mc).run()
    assert sol.converged
    for i, nelec in enumerate(((2, 2), (3, 1))):
        vac = _functional(mf.mol, _pcm(mf.mol, eps=1.), 6, 3, nelec, [1.])
        assert abs(vac(sol.mo_coeff, [sol.ci[i]]) - sol.e_vac_states[i]) < 1e-9
    assert abs(_pcm(mf.mol).kernel(sol.dm)[0] - sol.e_pol) < 1e-9
    assert abs(sol.weights @ sol.e_vac_states + sol.e_pol - sol.e_tot) < 1e-11
    with pytest.raises(NotImplementedError):
        sol.nevpt2()


def test_unsupported(mf, sa):
    mol = mf.mol
    average = mcscf.CASSCF(mf, 3, 4).state_average_([.5, .5])
    with pytest.raises(ValueError, match='variational'):
        SolvatedCAS(average, state=1)
    with pytest.raises(ValueError, match='PCM'):
        SolvatedCAS(mcscf.CASCI(mf, 3, 4), solvent.ddcosmo.DDCOSMO(mol))
    with pytest.raises(ValueError, match='dielectric'):
        SolvatedCAS(mcscf.CASCI(mf, 3, 4), _pcm(mol, eps=.5))
    with pytest.raises(ValueError, match='slow_dm'):
        SolvatedCAS(mcscf.CASCI(mf, 3, 4), eps_optical=1.78)
    with pytest.raises(ValueError, match='one reference state'):
        sa.vertical(1)
    with pytest.raises(ValueError, match='converge'):
        SolvatedCAS(mcscf.CASCI(mf, 3, 4)).nevpt2()
    with pytest.raises(ValueError, match='symmetry'):
        symmetric = gto.M(atom=H2CO, symmetry=True, verbose=0)
        SolvatedCAS(mcscf.CASCI(scf.RHF(symmetric), 3, 4), _pcm(symmetric, method='IEF-PCM'))
    with pytest.raises(ValueError, match='PCM'):
        cas_pcm.mp2_pte(scf.RHF(mol))


def test_gpu(mf, ss, sa):
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from electrolites import casscf_gpu
    for df in (False, True):
        gpu = mf.undo_solvent().to_gpu()
        gpu = (gpu.density_fit() if df else gpu).PCM()
        gpu.with_solvent.lebedev_order = 11
        gpu.run(conv_tol=1e-12)
        mc = casscf_gpu.CASSCF(gpu, 2, 2)
        mo = ss.mo_coeff
        sol = _tight(SolvatedCAS(mc, gpu.with_solvent)).run(mo)
        assert sol.gpu and sol.converged
        cpu = ss
        if df:
            cpu = mcscf.DFCASSCF(mf, 2, 2, auxbasis=mc.with_df.auxbasis)
            cpu = _tight(SolvatedCAS(cpu)).run(mo)
        assert abs(sol.e_tot - cpu.e_tot) < 1e-8 and abs(sol.e_pol - cpu.e_pol) < 1e-7
        assert abs(sol.gradient()['orbital']).max() < 5e-6
        a, b = sol.vertical(1), cpu.vertical(1)
        assert abs(a['excitation'] - b['excitation']) < 1e-7
        if not df:
            assert abs(sol.nevpt2()['e_corr'] - ss.nevpt2()['e_corr']) < 1e-6
            avg = casscf_gpu.CASSCF(gpu, 3, 4).state_average_(sa.weights)
            avg = _tight(SolvatedCAS(avg, gpu.with_solvent)).run()
            assert np.allclose(avg.e_states, sa.e_states, atol=1e-7)
