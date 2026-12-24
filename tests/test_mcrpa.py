"""CASSCF linear response against determinant-space operators and exact limits."""
import numpy as np
import pytest
import scipy.linalg
from pyscf import fci, gto, mcscf, scf, tdscf
from pyscf.mcscf import newton_casscf

from benchmarks.mcrpa import compare, reference
from electrolites import mcrpa

H4 = 'H 0 0 0; H 0.1 0.2 0.9; H 1.1 0.1 1.6; H 1.3 -0.4 2.7'
LIH = 'Li 0 0 0; H 0.2 0.3 1.5'
ETHYLENE = '; '.join(['C 0 0 0.669', 'C 0 0 -0.669', 'H 0 0.927 1.204', 'H 0 -0.927 1.204',
                      'H 0 0.927 -1.204', 'H 0 -0.927 -1.204'])
WATER = 'O 0 0 0.1; H 0 0.76 -0.48; H 0.1 -0.75 -0.5'


def casscf(atom, basis, ncas, nelecas, spin=0, field=None, df=False, mo=None, ci=None):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = scf.ROHF(mol) if spin else scf.RHF(mol)
    if df:
        mf = mf.density_fit()
    if field is not None:
        h = mf.get_hcore()+np.einsum('x,xpq->pq', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *a: h
    mf.run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    if field is not None:
        mc.get_hcore = lambda *a: h
    mc.fcisolver.conv_tol = 1e-14
    mc.max_cycle_macro = 200
    mc.conv_tol, mc.conv_tol_grad = 1e-9, 1e-5
    mc.kernel(mo, ci)
    assert mc.converged
    return mcrpa.refine(mc, 1e-9)


def full_space(mc):
    """H, E^alpha_pq, E^beta_pq and the embedding of active CI vectors."""
    mol, mo, n = mc.mol, mc.mo_coeff, mc.mo_coeff.shape[1]
    nc = mc.ncore
    nelec = tuple(x+nc for x in mc.nelecas)
    na, nb = (fci.cistring.num_strings(n, k) for k in nelec)

    def single(k, size):
        out = np.zeros((n, n, size, size))
        for i, row in enumerate(fci.cistring.gen_linkstr_index(range(n), k)):
            for a, b, j, sign in row:
                out[a, b, j, i] += sign
        return out
    ea = np.einsum('pqij,kl->pqikjl', single(nelec[0], na), np.eye(nb)).reshape(n, n, na*nb, -1)
    eb = np.einsum('pqkl,ij->pqikjl', single(nelec[1], nb), np.eye(na)).reshape(n, n, na*nb, -1)
    h1 = mo.T @ mc.get_hcore() @ mo
    eri = mol.ao2mo(mo, compact=False).reshape((n,)*4)
    h2 = fci.direct_spin1.absorb_h1e(h1, eri, n, nelec, .5)
    ham = np.array([fci.direct_spin1.contract_2e(h2, v, n, nelec).ravel()
                    for v in np.eye(na*nb).reshape(-1, na, nb)])
    rows = [[fci.cistring.str2addr(n, k, (int(s) << nc) | ((1 << nc)-1))
             for s in fci.cistring.make_strings(range(mc.ncas), k-nc)] for k in nelec]

    def embed(c):
        # The occupied core strings add one common phase.
        full = np.zeros((na, nb))
        full[np.ix_(*rows)] = np.asarray(c).reshape(len(rows[0]), len(rows[1]))
        return full.ravel()
    return ham, ea, eb, embed


def operators(r, ea, eb, embed):
    """Excitation operators of the orthonormal coordinates as matrices."""
    e = ea-eb if r.triplet else ea+eb
    v0 = embed(r.c0)
    out = []
    for y in r.basis().T:
        z, c = r.unpack(y)
        out.append(np.einsum('pq,pqij->ij', z, e)+np.outer(embed(c), v0))
    return v0, out


CASES = [(LIH, 2, 2, 0, False), (LIH, 2, 2, 0, True), (H4, 3, 2, 0, True),
         (LIH, 3, (2, 0), 2, False), (H4, 3, 2, 0, False)]


@pytest.mark.parametrize('atom,ncas,nelecas,spin,triplet', CASES)
def test_hessian_metric_and_density(atom, ncas, nelecas, spin, triplet):
    """A, B, metric and transition density from explicit commutators."""
    mc = casscf(atom, 'sto-3g', ncas, nelecas, spin)
    r = mcrpa.Response(mc, triplet=triplet)
    ham, ea, eb, embed = full_space(mc)
    v0, ops = operators(r, ea, eb, embed)
    assert abs(v0 @ ham @ v0+mc.mol.energy_nuc()-mc.e_tot) < 1e-10
    n = len(ops)
    assert n == r.dimension
    hv = ham @ v0

    def double(left, right):
        # <0|[P,[H,Q]]|0> = <PHQ> - <PQH> - <HQP> + <QHP>
        out = np.empty((n, n))
        for i, p in enumerate(left):
            bra, ket = p.T @ v0, p @ v0
            hb, hk = ham @ bra, ham @ ket
            for j, q in enumerate(right):
                out[i, j] = hb @ (q @ v0)-(q.T @ bra) @ hv-hv @ (q @ ket)+(q.T @ v0) @ hk
        return out
    down = [o.T for o in ops]
    a, b = double(down, ops), -double(down, down)
    # The orbital-CI block of B is <0|[[q,H],R]|0>, the transpose of the
    # CI-orbital block <0|[R,[H,q]]|0> (Olsen and Jorgensen).
    m = r.norb_rot
    b[:m, m:] = b[m:, :m].T
    up0, dn0 = np.array([o @ v0 for o in ops]), np.array([o.T @ v0 for o in ops])
    metric, delta = up0 @ up0.T-dn0 @ dn0.T, up0 @ dn0.T-dn0 @ up0.T
    aa, bb = r.dense()
    assert abs(metric-np.eye(n)).max() < 1e-9 and abs(delta).max() < 1e-9
    assert abs(aa-a).max() < 1e-8 and abs(bb-b).max() < 1e-8
    res, u = r.kernel(4, dense=True), r.basis()
    q = sum(x*o for x, o in zip(res['x'][2] @ u, ops))
    q = q-sum(y*o.T for y, o in zip(res['y'][2] @ u, ops))
    e = ea-eb if triplet else ea+eb
    gamma = np.einsum('i,pqij,j->pq', v0, e, q @ v0)-np.einsum('i,pqij,j->pq', q.T @ v0, e, v0)
    assert abs(gamma-r._density(res['x'][2], res['y'][2])).max() < 1e-9


@pytest.mark.parametrize('sign', [1, -1])
def test_energy_differentiation(sign):
    """Second derivatives of <exp(-K) H exp(K)> for real and imaginary K."""
    mc = casscf(LIH, 'sto-3g', 3, 2)
    r = mcrpa.Response(mc)
    ham, ea, eb, embed = full_space(mc)
    v0, ops = operators(r, ea, eb, embed)
    y = np.random.default_rng(1).standard_normal(len(ops))
    y /= np.linalg.norm(y)
    m = r.norb_rot
    # Orbital and CI rotations act in turn, as the CASSCF manifold requires.
    split = [sum(a*o for a, o in zip(y[s], ops[s])) for s in (slice(m), slice(m, None))]
    ko, kc = (q-q.T if sign == 1 else 1j*(q+q.T) for q in split)

    def energy(t):
        v = scipy.linalg.expm(t*ko) @ (scipy.linalg.expm(t*kc) @ v0)
        return np.vdot(v, ham @ v).real
    # E(t) = E(0) + t^2 y (A +- B) y + O(t^3)
    values = [(energy(h)+energy(-h)-2*energy(0.))/(2*h*h) for h in (2e-3, 1e-3)]
    full = r.basis() @ y
    plus, minus = r.products(full[None], full[None])
    ref = full @ (plus if sign == 1 else minus)[0]
    assert abs((4*values[1]-values[0])/3-ref) < 1e-6
    assert abs(values[1]-ref) < .3*abs(values[0]-ref)+1e-7


@pytest.mark.parametrize('df', [False, True])
def test_newton_hessian(df):
    """The real-rotation block equals PySCF's second-order CASSCF Hessian."""
    mc = casscf(WATER, '6-31g', 6, 8, df=df)
    r = mcrpa.Response(mc)
    hop = newton_casscf.gen_g_hop(mc, mc.mo_coeff, mc.ci, mc.ao2mo(mc.mo_coeff))[2]
    y = r.project(np.random.default_rng(3).standard_normal(r.size))[0]
    z, c = r.unpack(y)
    ref = hop(np.concatenate((mc.pack_uniq_var(z), c.ravel())))*.5
    n = ref.size-c.size
    got = r.products(y[None], [])[0][0]
    assert abs(got-r.pack(np.tril(mc.unpack_uniq_var(ref[:n])), ref[n:])).max() < 1e-7
    if df:
        exact = mcrpa.run(casscf(WATER, '6-31g', 6, 8), 3)
        assert abs(r.kernel(3)['energy']-exact['energy']).max() < 2e-4


def test_one_determinant_is_tdhf():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    mc = mcscf.CASSCF(mf, 2, 4)
    mc.mo_coeff, mc.ci, mc.converged = mf.mo_coeff, np.ones((1, 1)), True
    for tda in (False, True):
        for triplet in (False, True):
            td = (tdscf.TDA if tda else tdscf.TDHF)(mf)
            td.singlet, td.conv_tol = not triplet, 1e-10
            td.kernel(nstates=5)
            r = mcrpa.run(mc, 5, tda=tda, triplet=triplet, conv_tol=1e-7)
            # Inactive-active rotations are redundant here.
            assert r['response'].dimension == 5*8
            assert r['converged'].all() and abs(r['energy']-td.e).max() < 1e-8
            if triplet:
                continue
            assert abs(r['f_length']-td.oscillator_strength()).max() < 1e-6
            assert abs(r['f_velocity']-td.oscillator_strength(gauge='velocity')).max() < 1e-6
            for amplitude in ('x', 'x+y'):
                t = td.xy[0][0]+(td.xy[0][1] if amplitude == 'x+y' else 0)
                w = np.linalg.svd(t, compute_uv=False)**2
                got = r['response'].nto(r, 1, amplitude)[0]
                assert abs(got[:5]-w/w.sum()).max() < 1e-6


@pytest.mark.parametrize('spin', [0, 2])
def test_full_active_space_is_fci(spin):
    nelec = (3, 1) if spin else (2, 2)
    mc = casscf(H4, '6-31g', 8, nelec, spin)
    r = mcrpa.run(mc, 4, conv_tol=1e-8)
    h1, _ = mc.get_h1eff()
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=5., ss=spin/2*(spin/2+1))
    solver.conv_tol, solver.max_cycle, solver.max_space = 1e-13, 500, 40
    e, c = solver.kernel(h1, mc.get_h2eff(), 8, nelec, nroots=5)
    assert abs(r['energy']-(e[1:]-e[0])).max() < 1e-8
    o = mc.mo_coeff.T @ mc.mol.intor('int1e_r') @ mc.mo_coeff
    d = [np.einsum('xpq,pq->x', o, fci.direct_spin1.trans_rdm1(c[0], v, 8, nelec)) for v in c[1:]]
    f = 2/3*r['energy']*np.sum(np.square(d), axis=1)
    assert abs(r['f_length']-f).max() < 1e-7


def test_triplet_full_active_space():
    mc = casscf(H4, 'sto-3g', 4, 4)
    r = mcrpa.run(mc, 3, triplet=True, conv_tol=1e-8)
    h1, _ = mc.get_h1eff()
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=5., ss=2)
    e = solver.kernel(h1, mc.get_h2eff(), 4, (3, 1), nroots=3)[0]
    assert abs(r['energy']-(e-mc.e_cas)).max() < 1e-8


def test_length_velocity_basis_limit():
    """For FCI, length and velocity approach each other with the basis."""
    gap = []
    # The p shell alone carries this sigma to sigma transition near the limit.
    large = {'H': [b for b in gto.basis.load('aug-cc-pvtz', 'H') if b[0] < 2]}
    for basis in ('cc-pvdz', large):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.9', basis=basis, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        mc = mcscf.CASSCF(mf, mol.nao, 2)
        mc.fcisolver.conv_tol = 1e-14
        mc.kernel()
        r = mcrpa.run(mc, 3, conv_tol=1e-7)
        gap.append(abs(r['f_velocity'][0]/r['f_length'][0]-1))
    assert gap[1] < .02 and gap[1] < .4*gap[0]


def test_polarizability():
    mc = casscf(H4, '6-31g', 2, 2)
    alpha = mcrpa.polarizability(mc)
    slopes = []
    for h in (4e-3, 2e-3):
        out = np.empty((3, 3))
        for i in range(3):
            dip = []
            for s in (1, -1):
                m = casscf(H4, '6-31g', 2, 2, field=s*h*np.eye(3)[i], mo=mc.mo_coeff, ci=mc.ci)
                dip.append(-np.einsum('xpq,qp->x', m.mol.intor('int1e_r'), m.make_rdm1()))
            out[i] = (dip[0]-dip[1])/(2*h)
        slopes.append(out)
    assert abs((4*slopes[1]-slopes[0])/3-alpha).max() < 2e-5
    # Sum over all states, below the first pole and between two poles.
    r = mcrpa.Response(mc)
    with pytest.raises(ValueError, match='omega'):
        r.polarizability(np.nan)
    res = r.kernel(r.dimension, dense=True)
    d, e = r.moments(res)['dipole'], res['energy']
    for w in (0., .1, .5*(e[2]+e[3])):
        sos = np.einsum('n,nx,ny->xy', 2*e/(e*e-w*w), d, d)
        assert abs(r.polarizability(w)-sos).max() < 1e-5*max(1., abs(sos).max())


def test_solver_and_core():
    mc = casscf(WATER, '6-31g', 6, 8)
    ref = mcrpa.run(mc, 6, conv_tol=1e-7)
    dense = mcrpa.run(mc, 6, dense=True)
    assert ref['converged'].all() and ref['energy'][0] > .1
    assert abs(ref['energy']-dense['energy']).max() < 1e-9
    assert abs(ref['f_length']-dense['f_length']).max() < 1e-6
    tda = mcrpa.run(mc, 6, tda=True, conv_tol=1e-7)
    assert abs(tda['energy']-mcrpa.run(mc, 6, tda=True, dense=True)['energy']).max() < 1e-9
    core = mcrpa.run(mc, 4, core=[0])
    assert core['response'].dimension == 12 and core['energy'][0] > 19.


def test_orbital_invariance():
    """Rotate the inactive, active and virtual orbitals among themselves."""
    mc = casscf(ETHYLENE, '6-31g', 2, 2)
    ref = mcrpa.run(mc, 6, conv_tol=1e-7)
    rng = np.random.default_rng(5)
    nc, na, n = mc.ncore, mc.ncas, mc.mo_coeff.shape[1]
    u = scipy.linalg.block_diag(*(scipy.linalg.expm(a-a.T) for a in (
        rng.standard_normal((k, k)) for k in (nc, na, n-nc-na))))
    mc.ci = fci.addons.transform_ci(mc.ci, mc.nelecas, u[nc:nc+na, nc:nc+na])
    mc.mo_coeff = mc.mo_coeff @ u
    rot = mcrpa.run(mc, 6, conv_tol=1e-7)
    assert abs(rot['energy']-ref['energy']).max() < 1e-8
    assert abs(rot['f_velocity']-ref['f_velocity']).max() < 1e-6
    for i in (1, 3):
        assert abs(rot['response'].nto(rot, i)[0]-ref['response'].nto(ref, i)[0]).max() < 1e-5


@pytest.mark.parametrize('names', [('c2h4_rpa', 'c2h4_rpa8', 'c2h4_tda'),
                                   ('ch2_rpa', 'ch2_tda'), ('h2o_cvs',)])
def test_orca(names):
    mc = reference(names[0])
    for name in names:
        out, r = compare(name, mc)
        assert out['converged'] and abs(out['e_cas']) < 1e-8
        assert np.abs(out['energy']).max() < 1e-6
        assert max(np.abs(out[k]).max() for k in ('f_length', 'f_velocity')) < 1e-6
        assert np.max(out.get('nto', 0.)) < 1e-5
        assert out.get('polarizability', 0.) < 1e-5
        # The six-root ORCA run skips the lowest ethylene state.
        assert out['index'][0] == (name == 'c2h4_rpa')


def test_unsupported_input():
    mc = casscf(H4, 'sto-3g', 2, 2)
    with pytest.raises(ValueError, match='state-specific'):
        mcrpa.Response(mc.state_average([.5, .5]))
    with pytest.raises(ValueError, match='inactive'):
        mcrpa.Response(mc, core=[1])
    with pytest.raises(ValueError, match='gradient'):
        mcrpa.Response(mc, grad_tol=1e-15)
    with pytest.raises(ValueError, match='nstates'):
        mcrpa.run(mc, 0)
    with pytest.raises(ValueError, match='polarizability'):
        mcrpa.polarizability(mc, triplet=True)
    mc.converged = False
    with pytest.raises(ValueError, match='converge'):
        mcrpa.Response(mc)
