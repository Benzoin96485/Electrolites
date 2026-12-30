"""SOC response checks against finite perturbations, determinants and full CI."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import ao2mo, dft, fci, gto, lib, scf
from pyscf.fci import cistring
from pyscf.tdscf import ghf as tdghf, rks
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

from electrolites import _utd, soc_response, soc_td, somf

H2S = 'S 0 0 0; H .05 .97 .92; H 0 -.98 .90'
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
ONE = np.eye(2)


def reference(atom=H2S, basis='sto-3g', xc=None, solvent=False):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol)
    if xc:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 0
    if solvent:
        mf = mf.PCM()
        mf.with_solvent.set(eps=78., lebedev_order=11)
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=100)


def solve(mf, singlet, tda, n=3, **options):
    if hasattr(mf, 'xc') and not tda:
        td = rks.TDDFT(mf)
    else:
        td = (mf.TDA if tda else mf.TDHF)(**options)
    td.singlet, td.nstates = singlet, n
    o = mf.mol.nelectron//2
    soc_td._dense(td, o, mf.mol.nao-o, tda, n, np, 1e-8, use_action=True)
    return td


@pytest.fixture(scope='module')
def h2s():
    mf = reference(basis='6-31g')
    return mf, {tda: [solve(mf, s, tda) for s in (True, False)] for tda in (True, False)}


def test_operators():
    mf = reference()
    mol, dm = mf.mol, mf.make_rdm1()
    exact = somf.somf_integrals(mol, dm)
    for method, tol, opt in (('ri', 1e-5, {}), ('rijcosx', 1e-5, {}),
                             ('rijk', 2e-6, dict(auxbasis='def2-universal-jkfit'))):
        z = somf.somf_integrals(mol, dm, method, **opt)
        assert_allclose(z, exact, atol=tol, rtol=0)
        assert_allclose(z, -z.transpose(0, 2, 1), atol=1e-14)
    k = somf._jk_p1vxp1(mol, dm, with_j=False)[1]
    err = [abs(somf._k_cosx(mol, dm, level)-k).max()/abs(k).max() for level in (3, 6)]
    assert err[0] < 1e-6 and err[1] < .1*err[0]
    bare = somf.somf_integrals(mol, dm, 'zeff', zeff=mol.atom_charges())
    assert_allclose(bare, somf.somf_integrals(mol, dm, '1e'), atol=1e-14)
    named = somf.somf_integrals(mol, dm, 'zeff', zeff={'S': 5., 'H': 1.})
    assert_allclose(named, somf.somf_integrals(mol, dm, 'zeff', zeff=[5., 1., 1.]), atol=1e-15)
    for args in (dict(method='rijk'), dict(method='1e', zeff=[1, 1, 1]), dict(method='zeff', zeff=[1.])):
        with pytest.raises(ValueError):
            somf.somf_integrals(mol, dm, **args)
    for charges in (None, {'S': 5.}, [1., np.nan, 1.], [1., 1j, 1.], [True]*3):
        with pytest.raises(ValueError):
            somf.somf_integrals(mol, dm, 'zeff', zeff=charges)


def bp_spin_integrals(mol, k):
    """Full unscreened two-body operator in the alpha/beta AO product basis."""
    shape = (2*mol.nao,)*4
    g = .5j*somf.BP_PREFACTOR*mol.intor('int2e_p1vxp1', comp=3)[k]
    # Electron 1's angular momentum couples to s_1+2*s_2.
    spin = np.einsum('ab,cd->abcd', PAULI[k], ONE)+2*np.einsum('ab,cd->abcd', ONE, PAULI[k])
    direct = np.einsum('abcd,pqrs->apbqcrds', spin, g).reshape(shape)
    return direct+direct.transpose(2, 3, 0, 1)


def spinor_fock(g, dm):
    return np.einsum('pqrs,sr->pq', g, dm)-np.einsum('psrq,sr->pq', g, dm)


def finite(mf, z, k, step, tda, energy, static=0., optical=0., two_body=False):
    """Triplet moments of explicit spinor SCF and response equations with SOC.

    Build A and B from four-index integrals. static and optical add the
    solvent response to the Coulomb integrals of SCF and excitation.
    """
    mol = mf.mol
    n, o = mol.nao, mol.nelectron
    eri, d0 = mol.intor('int2e'), mf.make_rdm1()
    js, jo = eri+static, eri+optical
    h = mf.get_fock(dm=d0)-np.einsum('pqrs,sr->pq', js, d0)+.5*np.einsum('psrq,sr->pq', eri, d0)
    h = np.kron(ONE, h)+step*np.kron(PAULI[k]/2, 1j*z[k])
    s = np.kron(ONE, mol.intor('int1e_ovlp'))
    bp = step*bp_spin_integrals(mol, k) if two_body else None

    def fock(d):
        so = 0. if bp is None else spinor_fock(bp, d)
        d = d.reshape(2, n, 2, n)
        j = np.einsum('pqrs,asar->pq', js, d)
        return h+so+np.kron(ONE, j)-np.einsum('psrq,asbr->apbq', eri, d).reshape(2*n, 2*n)

    d, diis = np.kron(ONE, d0/2).astype(complex), lib.diis.DIIS()
    for _ in range(200):
        f = fock(d)
        err = f @ d @ s-s @ d @ f
        if abs(err).max() < 1e-13:
            break
        if abs(err).max() > 1e-7:
            f = diis.update(f, err)
        c = eigh(f, s)[1]
        d = c[:, :o] @ c[:, :o].conj().T
    assert abs(err).max() < 1e-11
    e, c = eigh(f, s)
    c2 = c.reshape(2, n, 2*n)

    def transform(g):
        a = np.einsum('apx,pqrs,aqy->xyrs', c2.conj(), g, c2, optimize=True)
        return np.einsum('xyrs,brz,bsw->xyzw', a, c2.conj(), c2, optimize=True)

    gj, gk = transform(jo), transform(eri)
    if bp is not None:
        delta = np.einsum('pqrs,pi,qj,rk,sl->ijkl', bp, c.conj(), c, c.conj(), c, optimize=True)
        gj, gk = gj+delta, gk+delta
    occ, vir, size = slice(0, o), slice(o, None), o*(2*n-o)
    a = np.einsum('aijb->iajb', gj[vir, occ, occ, vir])-np.einsum('abji->iajb', gk[vir, vir, occ, occ])
    b = np.einsum('aibj->iajb', gj[vir, occ, vir, occ])-np.einsum('ajbi->iajb', gk[vir, occ, vir, occ])
    a = a.reshape(size, size)+np.diag((e[o:]-e[:o, None]).ravel())
    return group(a, b.reshape(size, size), tda, energy, mol, c, o)/step**2


def group(a, b, tda, energy, mol, c, o, count=3):
    """Sum of moment products over the states next to an energy."""
    n = len(a)
    if tda:
        w, x = np.linalg.eigh(a)
        y = 0*x
    else:
        w, u = np.linalg.eig(np.block([[a, b], [-b.conj(), -a.conj()]]))
        x, y = u[:n], u[n:]
    i = np.argsort(abs(w-energy))[:count]
    x, y = x[:, i], y[:, i]
    norm = np.linalg.inv(np.linalg.cholesky(x.conj().T @ x-y.conj().T @ y)).conj().T
    x, y = [(v @ norm).reshape(o, -1, count) for v in (x, y)]
    r = np.array([c.conj().T @ np.kron(ONE, q) @ c for q in mol.intor('int1e_r')])
    m = np.einsum('dia,iax->xd', r[:, :o, o:], x)+np.einsum('dai,iax->xd', r[:, o:, :o], y)
    return (m.T @ m.conj()).real


@pytest.mark.parametrize('equilibrium', [None, False, True])
@pytest.mark.parametrize('tda', [True, False])
def test_finite_spin_orbit_field(tda, equilibrium):
    """The moments are derivatives of a spinor calculation, in vacuum and C-PCM."""
    mf = reference(solvent=equilibrium is not None)
    mol, n = mf.mol, mf.mol.nao
    opt = {} if equilibrium is None else dict(equilibrium_solvation=equilibrium)
    td = solve(mf, False, tda, **opt)
    solvent = [0., 0.]
    if equilibrium is not None:
        unit = np.eye(n*n).reshape(-1, n, n)
        unit = (unit+unit.transpose(0, 2, 1))/2
        for i, model in enumerate((mf.with_solvent, mf.with_solvent if equilibrium else td.with_solvent)):
            v = np.asarray(model._B_dot_x(unit)).reshape(n*n, n*n)
            solvent[i] = (.5*(v+v.T)).reshape((n,)*4)
    z = somf.somf_integrals(mol, mf.make_rdm1(), '1e')
    r = soc_response.moments(td, [1], method='1e', max_admixture=1.)
    assert r.metadata['solvent'] == {None: None, False: 'nonequilibrium', True: 'equilibrium'}[equilibrium]
    for k in range(3):
        ref = np.outer(r.length[0, k], r.length[0, k])
        err = [abs(finite(mf, z, k, h, tda, r.energies[0], *solvent)-ref).max() for h in (1., .5)]
        assert err[1] < 1.2e-10
        assert 3.8 < err[0]/err[1] < 4.2


@pytest.mark.parametrize('xc', ['lda,vwn', 'pbe0'])
@pytest.mark.parametrize('tda', [True, False])
def test_finite_field_dft(xc, tda):
    """PySCF's collinear spinor response treats the operator along z exactly."""
    mf = reference(xc=xc)
    mol = mf.mol
    z = somf.somf_integrals(mol, mf.make_rdm1(), '1e')
    td = solve(mf, False, tda)
    r = soc_response.moments(td, [1], method='1e', max_admixture=1.)
    ref = np.outer(r.length[0, 2], r.length[0, 2])
    err = []
    for step in (1., .5):
        gks = dft.GKS(mol, xc=xc)
        gks.collinear, gks.grids = 'col', mf.grids
        h = np.kron(ONE, mf.get_hcore())+step*np.kron(PAULI[2]/2, 1j*z[2])
        gks.get_hcore = lambda *args: h
        gks.conv_tol, gks.conv_tol_grad = 1e-13, 1e-8
        gks.kernel(np.kron(ONE, mf.make_rdm1()/2).astype(complex))
        assert gks.converged
        a, b = tdghf.get_ab(gks)
        n = a.shape[0]*a.shape[1]
        m = group(a.reshape(n, n), b.reshape(n, n), tda, r.energies[0], mol, gks.mo_coeff, len(a), 1)
        err.append(abs(m/step**2-ref).max())
    assert err[1] < 2e-10
    assert 3.5 < err[0]/err[1] < 4.5


def test_bp_channels_and_velocity():
    """Resolve spin and both orbital pairs before contracting a nonsymmetric density."""
    mf = reference()
    mol, c = mf.mol, mf.mo_coeff
    n, o = mol.nao, mol.nelectron//2
    d = np.random.default_rng(289).normal(size=(n, n))
    d0 = mf.make_rdm1()/2
    r = mol.intor('int1e_r', comp=3)
    direct = {name: soc_response._bp_field(mol, d, name) for name in ('ts', 'st', 'tt')}
    ground = soc_response._bp_field(mol, d0, 'st')
    z = somf.somf_integrals(mol, 2*d0)
    one = somf.somf_integrals(mol, 2*d0, method='1e')
    assert_allclose(ground, .5*(z-one), atol=1.e-14, rtol=0.)
    velocity = soc_response._bp_velocity(c.T @ direct['ts'] @ c, c.T @ r @ c, o, np)
    for k, p in enumerate(PAULI):
        g = bp_spin_integrals(mol, k)
        for channel, spin, out in [('ts', p, ONE), ('st', ONE, p),
                                   ('tt', PAULI[(k+1) % 3], p @ PAULI[(k+1) % 3])]:
            ref = spinor_fock(g, np.kron(spin, d))
            assert_allclose(1j*np.kron(out, direct[channel][k]), ref, atol=1.e-14, rtol=0.)
        for a, pos in enumerate(r):
            # Independent normal ordering of the commutator on electron 2.
            rin = np.linalg.solve(mol.intor('int1e_ovlp'), pos)
            delta = rin @ d0-d0 @ rin.T
            f = spinor_fock(g, np.kron(ONE, delta))
            ref = np.trace(f @ np.kron(p, d))/(2j)
            assert_allclose(velocity[k, a], ref, atol=1.e-14, rtol=0.)


@pytest.mark.parametrize('tda', [True, False])
def test_bp_field(tda):
    mf = reference().run(conv_tol=1.e-14, conv_tol_grad=1.e-10)
    assert mf.converged
    td = solve(mf, False, tda)
    z = somf.somf_integrals(mf.mol, mf.make_rdm1(), '1e')
    r = soc_response.moments(td, [1], method='breit-pauli', tol=1e-12)
    fixed = soc_response.moments(td, [1])
    assert np.linalg.norm(r.length-fixed.length) > 1.e-7
    for k in range(3):
        ref = np.outer(r.length[0, k], r.length[0, k])
        vals = [finite(mf, z, k, h, tda, r.energies[0], two_body=True) for h in (1., .5)]
        errors = np.max(abs(np.array(vals)-ref), axis=(1, 2))
        assert errors[1] < 1.e-10
        assert 3.8 < errors[0]/errors[1] < 4.2
        assert_allclose((4*vals[1]-vals[0])/3, ref, atol=1.e-13, rtol=0.)


@pytest.mark.parametrize('tda', [True, False])
def test_bp_mix(h2s, tda):
    channels = h2s[1][tda]
    for coupling in ('unrelaxed', 'response', 'residue'):
        spec = soc_response.mix(*channels, coupling=coupling, method='breit-pauli')
        assert spec.metadata['method'] == 'breit-pauli'
        assert np.isfinite(spec.energies).all()
        assert_allclose(spec.soc, spec.soc.conj().T, atol=1.e-14, rtol=0.)
    with pytest.raises(ValueError, match='projected'):
        soc_response.mix(*channels, coupling='projected', method='breit-pauli')
    with pytest.raises(NotImplementedError, match='RHF'):
        soc_response.moments(solve(reference(xc='pbe'), False, tda), method='breit-pauli')


def test_bp_direct_cis():
    """Compare every unrelaxed coupling with spin-orbital CIS, including spin flips."""
    mf = reference()
    s, t = [solve(mf, singlet, True) for singlet in (True, False)]
    spec = soc_response.mix(s, t, coupling='unrelaxed', method='breit-pauli')
    mol = mf.mol
    h = somf.somf_integrals(mol, mf.make_rdm1(), '1e')
    pair = sum(bp_spin_integrals(mol, k) for k in range(3))
    f = sum(.5j*np.kron(p, z) for p, z in zip(PAULI, h))
    f += spinor_fock(pair, np.kron(ONE, mf.make_rdm1()/2))
    o = mol.nelectron//2
    occupied = np.kron(ONE, mf.mo_coeff[:, :o])
    virtual = np.kron(ONE, mf.mo_coeff[:, o:])
    bra = np.array([[0., 1.], [0., 0.]])
    configs = [np.kron(ONE, x.T) for x, _ in s.xy]
    sp = np.sqrt(2.)
    configs += [np.kron(q, x.T) for x, _ in t.xy for q in (sp*bra, -PAULI[2], -sp*bra.T)]
    configs = np.array(configs)
    no = len(configs)+1
    matrix = np.zeros((no, no), dtype=complex)
    matrix[1:, 0] = np.einsum('nai,ai->n', configs, virtual.T @ f @ occupied)
    matrix[0, 1:] = matrix[1:, 0].conj()
    for j, a in enumerate(configs):
        temp = spinor_fock(pair, virtual @ a @ occupied.T)
        v = virtual.T @ f @ virtual @ a-a @ occupied.T @ f @ occupied+virtual.T @ temp @ occupied
        matrix[1:, 1+j] = np.einsum('nai,ai->n', configs, v)
    assert_allclose(spec.soc, matrix, atol=1.e-13, rtol=0.)


def test_dependent_sources(monkeypatch):
    """Reflection symmetry can remove an entire source or make two collinear."""
    monkeypatch.setattr(soc_response, 'DENSE_SIZE', 0)
    monkeypatch.setattr(soc_response, 'DENSE_LIMIT', 0)
    rng = np.random.default_rng(851)
    rhs = rng.normal(size=(3, 3, 5))
    rhs[1], rhs[2] = -2*rhs[0], 0.
    u = rng.normal(size=(4, 15))
    a = np.diag(np.linspace(.5, 1., 15))+.002*u.T @ u
    def action(x):
        return (x.reshape(-1, 15) @ a).reshape(x.shape)
    for b in (rhs, rhs*0.):
        x = soc_response._solve(action, b, np.diag(a).reshape(3, 5), 1.e-11)
        assert_allclose(action(x), b, atol=5.e-11, rtol=0.)


def test_full_ci_limit():
    """TDHF moments differ from full CI at second order of the interaction."""
    mol = gto.M(atom='Be 0 0 0; H .1 1. .85; H 0 -1.1 .75', basis='sto-3g', verbose=0)
    base = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=100)
    d, n, o = base.make_rdm1(), mol.nao, mol.nelectron//2
    z = somf.somf_integrals(mol, d, '1e')

    def strings(op, ne):
        link = cistring.gen_linkstr_index(range(n), ne)
        m = np.zeros((len(link),)*2)
        for j, rows in enumerate(link):
            for a, i, k, parity in rows:
                m[k, j] += parity*op[a, i]
        return m

    def one(op, sign, na=o, nb=o):
        a, b = strings(op, na), strings(op, nb)
        return np.kron(a, np.eye(len(b)))+sign*np.kron(np.eye(len(a)), b)

    def diagonalize(h, eri, na, nb):
        h2 = fci.direct_spin1.absorb_h1e(h, eri, n, (na, nb), .5)
        shape = cistring.num_strings(n, na), cistring.num_strings(n, nb)
        full = np.array([fci.direct_spin1.contract_2e(h2, v.reshape(shape), n, (na, nb)).ravel()
                         for v in np.eye(shape[0]*shape[1])])
        return *np.linalg.eigh(full), shape

    errors = {True: [], False: []}
    elements = []
    for g in (.2, .1, .05):
        # Keep the RHF orbitals while scaling the interaction.
        mf, h = scf.RHF(mol), base.get_hcore()+(1-g)*base.get_veff(mol, d)
        mf.get_hcore = lambda *args, h=h: h
        mf._eri = g*mol.intor('int2e', aosym='s8')
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=100)
        c = mf.mo_coeff
        eri = ao2mo.restore(1, ao2mo.kernel(mf._eri, c), n)
        e, u, shape = diagonalize(c.T @ h @ c, eri, o, o)
        wave = u.reshape(*shape, -1)
        # Odd exchange of alpha and beta strings marks a triplet for M=0.
        t = next(i for i in range(len(e)) if np.allclose(wave[..., i], -wave[..., i].T, atol=1e-7))
        so = u.T @ one(.5*c.T @ z[2] @ c, -1) @ u
        r = [-u.T @ one(c.T @ q @ c, 1) @ u for q in mol.intor('int1e_r')]

        high = diagonalize(c.T @ h @ c, eri, o+1, o-1)[1]
        high = high.T @ one(.5*c.T @ z[2] @ c, -1, o+1, o-1) @ high
        single = next(i for i in range(1, len(e)) if np.allclose(wave[..., i], wave[..., i].T, atol=1e-7))
        m = soc_response.mix(*[solve(mf, q, False) for q in (True, False)], method='1e', coupling='residue')
        assert_allclose([m.spin_free[1], m.spin_free[4]], e[[single, t]]-e[0], atol=.05*g)
        # S1-T1 with M=0 and T1-T2 with M=1.
        exact = np.array([abs(so[single, t]), abs(high[0, 1])])
        elements.append(abs(abs(m.soc[[1, 4], [5, 7]])-exact)/exact.max())

        def first(i):
            gap = e[i]-e
            return so[:, i]/np.where(abs(gap) < 1e-8, np.inf, gap)

        exact = np.array([q[0] @ first(t)-first(0) @ q[:, t] for q in r])
        for tda in errors:
            s = soc_response.moments(solve(mf, False, tda), [1], method='1e')
            m = s.length[0, 2]*np.sign(s.length[0, 2] @ exact)
            errors[tda].append([abs(m-exact).max()/abs(exact).max(),
                                abs(abs(s.coupling[0, 2]/so[t, 0])-1)])
    full = np.array(errors[False])
    assert np.all(full[-1] < 1e-3)
    assert np.all(full[:-1]/full[1:] > 3.5)
    elements = np.array(elements)
    assert np.all(elements[-1] < 2e-3)
    assert np.all(elements[:-1]/elements[1:] > 3.)
    assert np.all(np.array(errors[True])[-2]/np.array(errors[True])[-1] < 2.5)


def test_sum_over_states(h2s):
    """The linear solve equals the sum over every singlet of the orbital space."""
    mf = h2s[0]
    n = mf.mol.nelectron//2*(mf.mol.nao-mf.mol.nelectron//2)
    singlets, triplets = [solve(mf, s, True, n) for s in (True, False)]
    r = soc_response.moments(triplets, [1])
    ops = soc_response._Ops(singlets)
    s, t = [soc_response._amplitudes(td, ops) for td in (singlets, triplets)]
    z = ops.ao(somf.somf_integrals(mf.mol, mf.make_rdm1()))
    with mf.mol.with_common_orig(soc_response._origin(mf.mol, None)):
        x = ops.ao(mf.mol.intor('int1e_r'))
    u, f = ops.relax(.5*z, 1, 1e-10)
    w = soc_response._elements(ops, s[1:3], [a[:1] for a in t[1:3]], u, f, -1, True, False, True)[..., 0]
    mu = np.sqrt(2.)*np.einsum('dai,nai->nd', x[:, ops.o:, :ops.o], s[1])
    rho = ops.full(t[1][0], t[2][0])
    m = (w/(t[0][0]-s[0])) @ mu+np.sqrt(2.)*np.einsum('dpq,kqp->kd', x, u @ rho-rho @ u)
    assert_allclose(r.length[0], -m, atol=1e-10)


@pytest.mark.parametrize('tda', [True, False])
def test_relaxed_dipoles(h2s, tda):
    """Diagonal excited-state dipoles are electric field derivatives of the excitation energies."""
    mf, solved = h2s
    m = soc_response.mix(*solved[tda])
    mu = m.vectors @ m.dipoles @ m.vectors.conj().T
    values = []
    for step in (2e-3, 1e-3):
        e = []
        for sign in (1, -1):
            other = scf.RHF(mf.mol)
            h = mf.get_hcore()+sign*step*mf.mol.intor('int1e_r')[2]
            other.get_hcore = lambda *args: h
            other.run(conv_tol=1e-12, conv_tol_grad=1e-8)
            e.append(np.r_[solve(other, True, tda).e, solve(other, False, tda).e])
        values.append((e[1]-e[0])/(2*step))
    ref = mu[2].real.diagonal()[[1, 2, 3, 4, 7, 10]]
    assert_allclose((4*values[1]-values[0])/3, ref, atol=1e-6)


@pytest.mark.parametrize('tda', [True, False])
def test_state_interaction(h2s, tda):
    mf, solved = h2s
    pair = solved[tda]
    old = soc_td.mix(*pair, dipole_model='response')
    projected = soc_response.mix(*pair, coupling='projected')
    assert_allclose(projected.soc, old.soc, atol=1e-15)
    assert_allclose(projected.oscillator_strengths, old.oscillator_strengths, atol=1e-13)
    plain = soc_response.mix(*pair, coupling='unrelaxed')
    if tda:
        # Without Y and relaxation the elements are Slater-Condon expressions.
        assert_allclose(plain.soc, old.soc, atol=1e-14)
        assert_allclose(plain.oscillator_strengths, old.oscillator_strengths, atol=1e-12)
    full = soc_response.mix(*pair)
    assert full.metadata['dipoles'] == 'relaxed'
    assert abs(full.soc-plain.soc).max() > 1e-6
    # The response matrix is Hermitian, so both contraction orders agree.
    ops = soc_response._Ops(pair[0])
    s, t = [soc_response._amplitudes(td, ops)[1:3] for td in pair]
    u, f = ops.relax(.5*ops.ao(somf.somf_integrals(mf.mol, mf.make_rdm1())), 1, 1e-10)
    a = soc_response._elements(ops, t, s, u, f, -1, False, True, tda)
    b = soc_response._elements(ops, s, t, u, f, -1, True, False, tda)
    assert_allclose(a, -b.transpose(0, 2, 1), atol=1e-12)
    # The first row carries the linear response residue.
    r = soc_response.moments(pair[1], max_admixture=100.)
    row = full.soc[4:, 0].reshape(3, 3)
    assert_allclose(abs(row[:, 1]), abs(r.coupling[:, 2]), atol=1e-14)
    assert_allclose(np.sum(abs(row)**2, axis=1), np.sum(r.coupling**2, axis=1), rtol=1e-10)


def test_rotation_and_origin(h2s):
    mf, solved = h2s
    td = solved[False][1]
    r = soc_response.moments(td, [1])
    moved = soc_response.moments(td, 1, origin=[3., -4., 5.])
    assert_allclose(moved.length, r.length, atol=1e-13)
    assert_allclose(moved.velocity, r.velocity, atol=1e-12)
    assert_allclose(r.lifetimes(), 1./r.rates().mean(axis=1))
    rot = Rotation.from_rotvec([.3, .1, -.7]).as_matrix()
    mol = mf.mol.set_geom_(mf.mol.atom_coords() @ rot.T, unit='Bohr', inplace=False)
    other = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=100)
    turned = [solve(other, s, False) for s in (True, False)]
    q = soc_response.moments(turned[1], [1])
    for a, b in ((r.length[0], q.length[0]), (r.velocity[0], q.velocity[0])):
        sign = np.sign(np.sum(b*(rot @ a @ rot.T)))
        assert_allclose(b, sign*rot @ a @ rot.T, atol=1e-8)
    assert_allclose(q.lifetimes(), r.lifetimes(), rtol=1e-5)
    # Mixing the three sublevels leaves the summed strength unchanged.
    v = Rotation.from_rotvec([.5, -.2, .4]).as_matrix()
    assert_allclose(np.sum((v @ r.length[0])**2), np.sum(r.length[0]**2), rtol=1e-12)
    assert_allclose(soc_response.mix(*turned).energies, soc_response.mix(*solved[False]).energies, atol=1e-8)


def test_length_velocity():
    mf = reference(basis='def2-tzvpd')
    td = mf.TDHF().set(singlet=False, nstates=2, conv_tol=1e-7, lindep=1e-16, max_cycle=200)
    td.kernel()
    r = soc_response.moments(td, method='1e')
    assert_allclose(r.lifetimes('velocity'), r.lifetimes(), rtol=.08)


def lithium(states=3):
    mol = gto.M(atom='Li 0 0 0', basis='6-31g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    td = mf.TDA().set(nstates=states, conv_tol=1e-9)
    td.kernel()
    assert np.all(td.converged)
    return td


def test_open_shell_wavefunctions():
    """Compare with antisymmetric three-electron tensors and explicit spin lowering."""
    td = lithium()
    mf, n = td._scf, td.mol.nao
    out = soc_response.open_shell(td)
    s = td.mol.intor('int1e_ovlp')
    w, v = np.linalg.eigh(s)
    half = v*np.sqrt(w) @ v.T
    back = np.linalg.inv(half)
    ca, cb = [half @ c for c in mf.mo_coeff]
    zero = np.zeros(n)
    alpha, beta = [np.r_[c, zero] for c in ca.T], [np.r_[zero, c] for c in cb.T]

    def determinant(*orbitals):
        t = np.einsum('i,j,k->ijk', *orbitals)
        t = t+t.transpose(1, 2, 0)+t.transpose(2, 0, 1)
        return (t-t.transpose(1, 0, 2))/np.sqrt(6.)

    def apply(op, t):
        return sum(np.moveaxis(np.tensordot(op, t, axes=(1, i)), 0, i) for i in range(3))

    waves = [determinant(alpha[0], alpha[1], beta[0])]
    data = _utd.read(td, True, 1e-5)
    xa, xb = [ch.unit for ch in data.channels]
    for a, b in zip(xa, xb):
        t = sum(a[0, i]*determinant(alpha[i+2], alpha[1], beta[0]) for i in range(n-2))
        t = t+sum(a[1, i]*determinant(alpha[0], alpha[i+2], beta[0]) for i in range(n-2))
        waves.append(t+sum(b[0, i]*determinant(alpha[0], alpha[1], beta[i+1]) for i in range(n-1)))
    lower = np.kron([[0, 0], [1, 0]], np.eye(n))
    basis = []
    for t in waves:
        t2 = apply(lower, t)
        basis += [t, t2/np.linalg.norm(t2)]
    z = np.array([back @ q @ back for q in somf.somf_integrals(td.mol, mf.make_rdm1())])
    so = sum(np.kron(PAULI[k]/2, 1j*z[k]) for k in range(3))
    ref = np.array([[np.vdot(a, apply(so, b)) for b in basis] for a in basis])
    assert_allclose(out.soc, ref, atol=1e-4*abs(ref).max())
    r = np.kron(ONE, back @ td.mol.intor('int1e_r')[2] @ back)
    ref = -np.array([[np.vdot(a, apply(r, b)) for b in basis] for a in basis])
    mu = (out.vectors @ out.dipoles @ out.vectors.conj().T)[2]
    assert_allclose(mu, ref, atol=1e-4*abs(ref).max())
    # A 2P term splits into two and four levels around a fixed centre.
    e = out.energies
    assert_allclose(np.diff(e[2:4]), 0, atol=1e-11)
    assert_allclose(e[4:], e[4], atol=1e-11)
    assert_allclose(2*(e[2]-data.energy[0])+4*(e[4]-data.energy[0]), 0, atol=1e-11)
    assert_allclose(out.oscillator_strengths()[2:].sum()/out.oscillator_strengths()[:2].sum(), 2, rtol=1e-4)


def test_open_shell_refusals():
    td = lithium()
    with pytest.raises(ValueError, match='spin contamination'):
        soc_response.open_shell(td, s2_tol=1e-6)
    for states in ([], [1, 1], [0], [4], [1.5]):
        with pytest.raises(ValueError):
            soc_response.open_shell(td, states)
    oh = scf.UHF(gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)).run(conv_tol=1e-11)
    roots = oh.TDA().set(nstates=8)
    roots.kernel()
    with pytest.raises(ValueError, match='spin contamination'):
        soc_response.open_shell(roots)
    full = td._scf.TDHF().set(nstates=1)
    full.kernel()
    with pytest.raises(NotImplementedError):
        soc_response.open_shell(full)


def test_refusals(h2s):
    mf, solved = h2s
    s, t = solved[False]
    for call in (lambda: soc_response.moments(s), lambda: soc_response.moments(t, [4]),
                 lambda: soc_response.moments(t, [1], tol=0.), lambda: soc_response.mix(t, s),
                 lambda: soc_response.moments(t, [1, 1]), lambda: soc_response.moments(t, [True]),
                 lambda: soc_response.mix(s, t, tol=np.inf), lambda: soc_response.mix(s, t, tol=True),
                 lambda: soc_response.mix(s, t, coupling='x'), lambda: soc_response.mix(s, solved[True][1]),
                 lambda: soc_response.moments(t, [1], method='x'),
                 lambda: soc_response.moments(t, [1], max_admixture=1e-9)):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(NotImplementedError):
        soc_response.mix(s, t, coupling='projected', dipoles='relaxed')
    bad = copy(t)
    bad.converged = [False]*3
    with pytest.raises(ValueError):
        soc_response.moments(bad)
    meta = reference(xc='tpss')
    with pytest.raises(NotImplementedError):
        soc_response.moments(solve(meta, False, True))


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
@pytest.mark.parametrize('xc,solvent', [(None, False), ('pbe0', False), (None, True)])
def test_gpu(xc, solvent):
    """Repeat the CPU contractions with GPU4PySCF response kernels."""
    mf = reference(basis='6-31g', xc=xc, solvent=solvent)
    pair = [solve(mf, s, False) for s in (True, False)]
    dev = mf.to_gpu()
    o, v = mf.mol.nelectron//2, mf.mol.nao-mf.mol.nelectron//2
    other = []
    for td in pair:
        if xc:
            from gpu4pyscf.tdscf import rks as gpu_rks
            q = gpu_rks.TDDFT(dev)
        else:
            q = dev.TDHF()
        if solvent:
            q.with_solvent.eps = td.with_solvent.eps
            q.with_solvent.build()
        q.singlet, q.nstates = td.singlet, td.nstates
        import cupy
        soc_td._dense(q, o, v, False, 3, cupy, 1e-8, use_action=True)
        other.append(q)
    a, b = [soc_response.moments(p[1], [1]) for p in (pair, other)]
    assert b.metadata['backend'] == 'gpu'
    assert_allclose(b.strengths(), a.strengths(), atol=1e-11)
    assert_allclose(b.lifetimes('velocity'), a.lifetimes('velocity'), rtol=1e-5)
    a, b = [soc_response.mix(*p) for p in (pair, other)]
    assert_allclose(b.energies, a.energies, atol=1e-8)
    assert_allclose(b.oscillator_strengths, a.oscillator_strengths, atol=1e-7)
    if xc is None and not solvent:
        # T2 is only 2.17e-4 Eh above S1. A first-order expansion
        # for it fails on both devices. Include it in mix below.
        for p in (pair, other):
            with pytest.raises(ValueError, match='mixes strongly'):
                soc_response.moments(p[1], [2], method='breit-pauli')
        a, b = [soc_response.moments(p[1], [1, 3], method='breit-pauli') for p in (pair, other)]
        assert b.metadata['backend'] == 'gpu'
        for gauge in ('length', 'velocity'):
            assert_allclose(b.strengths(gauge), a.strengths(gauge), atol=1.e-11, rtol=0.)
        a, b = [soc_response.mix(*p, method='breit-pauli') for p in (pair, other)]
        assert_allclose(b.energies, a.energies, atol=1.e-8, rtol=0.)
        assert_allclose(b.oscillator_strengths, a.oscillator_strengths, atol=1.e-7, rtol=0.)


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
def test_open_shell_gpu():
    td = lithium()
    q = td._scf.to_gpu().TDA().set(nstates=3, conv_tol=1e-9)
    q.kernel()
    a, b = soc_response.open_shell(td), soc_response.open_shell(q)
    assert_allclose(b.energies, a.energies, atol=1e-8)
    assert_allclose(b.oscillator_strengths(), a.oscillator_strengths(), atol=1e-6)
