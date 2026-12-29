"""ROHF canonicalizations, semicanonical orbitals and averaged open shells."""
import itertools

import numpy as np
import pytest

from pyscf import ao2mo, dft, fci, gto, mcscf, scf
from pyscf.scf import atom_hf

from electrolites import rohf_variants as rv
from electrolites._population import host

CH2 = 'C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35'


@pytest.fixture(scope='module')
def ch2():
    mol = gto.M(atom=CH2, basis='6-31g', spin=2, verbose=0)
    return scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)


def atom_orbitals(mol, open_l, elem=None):
    """Spherical starting orbitals, the valence shell open_l after the closed ones."""
    e, c, occ = next(iter(atom_hf.get_atm_nrhf(elem or mol).values()))[1:]
    return c[:, np.argsort(np.where(occ > 1.99, e-100, np.where(occ > 0, e-50, e)), kind='stable')]


@pytest.mark.parametrize('scheme', rv.SCHEMES)
def test_energy_density_and_eigenvalues(ch2, scheme):
    r = rv.canonicalize(ch2, scheme)
    c, s = r['mo_coeff'], ch2.get_ovlp()
    dm = ch2.make_rdm1(c, r['mo_occ'])
    assert abs(np.asarray(dm)-np.asarray(ch2.make_rdm1())).max() < 1.e-10
    assert abs(ch2.energy_tot(dm)-ch2.e_tot) < 1.e-10
    assert abs(r['fock'] @ c-s @ c*r['mo_energy']).max() < 1.e-7
    A = r['coefficients']
    want = [A[2*k]*a+A[2*k+1]*b for k, a, b in zip(
        (2-r['mo_occ']).astype(int), r['mo_energy_alpha'], r['mo_energy_beta'])]
    assert np.allclose(want, r['mo_energy'], atol=1.e-10)


def test_guest_saunders_is_pyscf(ch2):
    r = rv.canonicalize(ch2)
    assert np.allclose(r['mo_energy'], ch2.canonicalize(ch2.mo_coeff, ch2.mo_occ)[0], atol=1.e-8)
    fock = ch2.get_fock(dm=ch2.make_rdm1())
    assert abs(r['fock']-fock).max() < 1.e-7
    assert np.allclose(rv.canonicalize(ch2, [.5]*6)['mo_energy'], r['mo_energy'])


def test_koopmans_energies_of_spin_projected_ions():
    """CSF energies of the frozen-orbital ions from the full CI Hamiltonian."""
    mol = gto.M(atom=CH2, basis='sto-3g', spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    n, (na, nb) = mol.nao, mol.nelec
    occ = np.sort(host(mf.mo_occ))[::-1]
    spin = .5*mol.spin
    for scheme, target in (('plakhutin_davidson', spin+.5), ('plakhutin_davidson_2', spin-.5)):
        r = rv.canonicalize(mf, scheme)
        c = r['mo_coeff']
        h = c.T @ mf.get_hcore() @ c
        eri = ao2mo.restore(1, ao2mo.full(mol, c), n)
        ci = np.zeros((fci.cistring.num_strings(n, na), fci.cistring.num_strings(n, nb)))
        ci[0, 0] = 1.

        def ion(p):
            # Koopmans: remove (closed, open) or add (virtual) one electron.
            # The second set uses the spin S - 1/2 ions, so the open shell
            # takes a beta electron there.
            if occ[p] == 2:
                m = (na, nb-1) if target > spin else (na-1, nb)
                op = fci.addons.des_b if target > spin else fci.addons.des_a
            elif occ[p] == 1:
                m = (na-1, nb) if target > spin else (na, nb+1)
                op = fci.addons.des_a if target > spin else fci.addons.cre_b
            else:
                m = (na+1, nb) if target > spin else (na, nb+1)
                op = fci.addons.cre_a if target > spin else fci.addons.cre_b
            v = op(ci, n, (na, nb), p)
            if occ[p] != 1 and target < spin:
                other = spin+.5                              # annihilate S + 1/2
                v = fci.spin_op.contract_ss(v, n, m)-other*(other+1)*v
            v = v/np.linalg.norm(v)
            hv = fci.direct_spin1.contract_2e(
                fci.direct_spin1.absorb_h1e(h, eri, n, m, .5), v, n, m)
            return np.vdot(v, hv).real+mol.energy_nuc(), sum(m)
        for p in range(n):
            e, count = ion(p)
            sign = 1. if count > mol.nelectron else -1.
            assert abs(sign*(e-mf.e_tot)-r['mo_energy'][p]) < 1.e-8, (scheme, p)


def test_semicanonical(ch2):
    r = rv.semicanonical(ch2)
    dm = ch2.make_rdm1()
    f = ch2.get_hcore()+ch2.get_veff(ch2.mol, dm)
    assert np.allclose(np.einsum('spi,si,sqi->spq', r['mo_coeff'], r['mo_occ'], r['mo_coeff']),
                       np.asarray(dm), atol=1.e-10)
    for s in range(2):
        g = r['mo_coeff'][s].T @ f[s] @ r['mo_coeff'][s]
        no = int(r['mo_occ'][s].sum())
        assert np.allclose(g[no:, no:], np.diag(r['mo_energy'][s, no:]), atol=1.e-9)
        assert np.allclose(g[:no, :no], np.diag(r['mo_energy'][s, :no]), atol=1.e-9)
        assert np.allclose(g[:no, no:], r['fov'][s], atol=1.e-9)
    assert abs(r['fov'][0]).max() > 1.e-3                   # ROHF singles remain


def test_roks():
    mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617', basis='6-31g', spin=1, verbose=0)
    mf = dft.ROKS(mol, xc='pbe0').run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    r = rv.canonicalize(mf, 'davidson')
    assert abs(mf.energy_tot(mf.make_rdm1(r['mo_coeff'], r['mo_occ']))-mf.e_tot) < 1.e-9


# ------------------------------------------------------------ energy averages
def determinant_mean(mf, r, shells, kind):
    """Mean diagonal FCI element over the determinants of the average."""
    closed = 0 if len(r['shells']) == len(shells)+1 else r['shells'][0].stop
    ncas, ne = sum(k for k, _ in shells), sum(k for _, k in shells)
    cas = mcscf.CASCI(mf, ncas, (ne, 0) if ne <= ncas else (ncas, ne-ncas))
    h, core = cas.get_h1eff(np.asarray(r['mo_coeff']), ncore=closed)
    eri = ao2mo.restore(1, cas.get_h2eff(np.asarray(r['mo_coeff'])[:, closed:closed+ncas]), ncas)
    edge = np.append(0, np.cumsum([k for k, _ in shells]))
    top = sum(min(k, 2*m-k) for m, k in shells)
    values = []
    for bits in itertools.combinations(range(2*ncas), ne):
        up = [p for p in bits if p < ncas]
        dn = [p-ncas for p in bits if p >= ncas]
        count = [[sum(i <= p < j for p in x) for x in (up, dn)] for i, j in zip(edge, edge[1:])]
        if any(sum(x) != k for x, (_, k) in zip(count, shells)):
            continue
        if kind == 'high_spin' and abs(len(up)-len(dn)) != top:
            continue
        if kind == 'sahf' and any(abs(x[0]-x[1]) != min(k, 2*m-k)
                                  for x, (m, k) in zip(count, shells)):
            continue
        e = core+sum(h[p, p] for p in up+dn)
        for x in (up, dn):
            e += .5*sum(eri[p, p, q, q]-eri[p, q, q, p] for p in x for q in x)
        values.append(e+sum(eri[p, p, q, q] for p in up for q in dn))
    return np.mean(values)


@pytest.mark.parametrize('shells', [[(2, 2)], [(2, 3)], [(1, 1), (1, 1)], [(2, 2), (1, 1), (1, 1)],
                                    [(1, 1), (3, 2)], [(3, 4), (1, 1), (1, 1)]])
@pytest.mark.parametrize('kind', ['cahf', 'sahf', 'high_spin'])
def test_average_energy_is_determinant_mean(ch2, shells, kind):
    if sum(k for _, k in shells) % 2:
        mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617', basis='6-31g', spin=1, verbose=0)
        mf = scf.ROHF(mol).run(conv_tol=1.e-10)
    else:
        mf = ch2
    # Any orthonormal orbitals test the energy expression.
    c = mf.mo_coeff
    n, a, b = rv.coupling(shells, kind)
    nc = (mf.mol.nelectron-sum(k for _, k in shells))//2
    edge = nc+np.append(0, np.cumsum([k for k, _ in shells]))
    blocks = [slice(0, nc), *(slice(i, j) for i, j in zip(edge, edge[1:])), slice(edge[-1], None)]
    dm = np.array([c[:, p] @ c[:, p].T for p in blocks[1:-1]])
    core = 2*c[:, :nc] @ c[:, :nc].T
    j, k = mf.get_jk(mf.mol, np.concatenate((core[None], dm)))
    h = mf.get_hcore()
    v = j[0]-.5*k[0]
    e = mf.energy_nuc()+np.sum(core*(h+.5*v))+np.einsum('a,apq,pq', n, dm, h+v)
    e += .5*np.einsum('ab,apq,bpq', a, dm, j[1:])-.5*np.einsum('ab,apq,bpq', b, dm, k[1:])
    r = dict(shells=blocks, mo_coeff=c)
    assert abs(e-determinant_mean(mf, r, shells, kind)) < 1.e-9


@pytest.mark.parametrize('kind', ['cahf', 'sahf'])
def test_average_scf_is_state_averaged_casscf(kind):
    """p^2: all 15 states, or the nine 3P states only."""
    mol = gto.M(atom='C', basis='6-31g', spin=2, verbose=0)
    r = rv.average_scf(scf.ROHF(mol), [(3, 2)], kind, mo_coeff=atom_orbitals(mol, 1))
    assert np.ptp(r['mo_energy'][r['shells'][1]]) < 1.e-8
    mc = mcscf.CASSCF(scf.ROHF(mol).run(), 3, 2)
    triplet = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=2)
    triplet.spin, triplet.nroots = 2, 3
    if kind == 'sahf':
        mc.fcisolver = triplet
        mc = mc.state_average_([1/3]*3)
    else:
        singlet = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=0)
        singlet.spin, singlet.nroots = 0, 6
        mc = mcscf.state_average_mix_(mc, [triplet, singlet], [3/15]*3+[1/15]*6)
    mc.conv_tol = 1.e-11
    mc.kernel(np.asarray(r['mo_coeff']))
    assert mc.converged and abs(mc.e_tot-r['e_tot']) < 1.e-8


def test_high_spin_average_is_rohf(ch2):
    for shells, kind in (([(2, 2)], 'sahf'), ([(1, 1), (1, 1)], 'high_spin'), ([(2, 2)], ([[1]], [[2]]))):
        r = rv.average_scf(ch2, shells, kind)
        assert abs(r['e_tot']-ch2.e_tot) < 1.e-9
        assert np.allclose(r['mo_energy'][:3], rv.canonicalize(ch2)['mo_energy'][:3], atol=1.e-6)


def test_coefficients_of_stavrev_and_zerner():
    """Eqs. 11, 13 and 14; the spin-averaged ones need the spin of the shell."""
    for m in range(2, 8):
        for n in range(1, 2*m):
            k, s = m/((m*m-1)*n*n), .5*min(n, 2*m-n)
            want = dict(cahf=[2*m*(n-1)/(n*(2*m-1))]*2, sahf=[
                k*(m*n*(n-1)+n*(n-4)/2+2*s*(s+1)), k*(2*n*(n-1)+m*n*(n-4)+4*m*s*(s+1))])
            for kind, x in want.items():
                occ, a, b = rv.coupling([(m, n)], kind)
                np.testing.assert_allclose([a[0, 0]/occ[0]**2, 2*b[0, 0]/occ[0]**2], x, atol=1e-12)


def test_coefficients_of_edwards_and_zerner():
    """Table 1 of Theor. Chim. Acta 72, 347: high-spin shells, and a sum rule for each row."""
    def zerner(shells):
        n, a, b = rv.coupling(shells, 'high_spin')
        return a/np.outer(n, n), 2*b/np.outer(n, n)

    def pairs(shells, a, b):
        """Electron pairs in the energy: all integrals set to one, J_pp = K_pp once per orbital."""
        m, e = np.array(shells, dtype=float).T
        n = e/m
        a, b = a*np.outer(n, n), .5*b*np.outer(n, n)
        return .5*(m @ a @ m-np.diag(b) @ m)

    for m in range(2, 8):
        for n in range(1, 2*m):
            a, b = zerner([(m, n)])
            if n <= m:
                want = m*(n-1)/(n*(m-1)), 2*m*(n-1)/(n*(m-1))
            else:           # the printed B has 2 M^2 N^2 for 2 M^2 + N^2
                want = (m*(2*m+n*n-3*n)/(n*n*(m-1)),
                        2*m*(2*m*m+n*n-n-2*n*m)/(n*n*(m-1)))
            if n == m+1:
                np.testing.assert_allclose(want, [m*(m+2)/(m+1)**2, 2*m*m/(m+1)**2])
            np.testing.assert_allclose([a[0, 0], b[0, 0]], want, atol=1e-12)
    # t2g and eg shells: (tt, te, ee)
    for t, e, a0, b0 in ((1, 1, (0, 1, 0), (0, 2, 0)), (1, 2, (0, 1, 1), (0, 2, 2)),
                         (3, 1, (1, 1, 0), (2, 2, 0)), (2, 2, (.75, 1, 1), (1.5, 2, 2)),
                         (3, 2, (1, 1, 1), (2, 2, 2)), (5, 2, (.96, 1, 1), (.96, 1.2, 2))):
        a, b = zerner([(3, t), (2, e)])
        np.testing.assert_allclose(a[[0, 0, 1], [0, 1, 1]], a0, atol=1e-12)
        np.testing.assert_allclose(b[[0, 0, 1], [0, 1, 1]], b0, atol=1e-12)
        assert np.isclose(pairs([(3, t), (2, e)], a, b), (t+e)*(t+e-1)/2)
    # The quartet of t2g(2)eg(1) is printed with 3/4 and 3/2 between the shells. It misses half a pair.
    a, b = zerner([(3, 2), (2, 1)])
    np.testing.assert_allclose([a[0, 1], b[0, 1]], [1, 2], atol=1e-12)
    a[0, 1] = a[1, 0] = .75
    assert np.isclose(pairs([(3, 2), (2, 1)], a, b), 2.5)
    # The singlet of four electrons in three orbitals counts seven pairs instead of six.
    b = 9/16*np.array([[2/3, 1, 1], [1, 2/3, 1], [1, 1, 2/3]])
    assert np.isclose(pairs([(1, 4/3)]*3, np.full((3, 3), 15/16), b), 7)


def test_coefficients_of_kollmar():
    """Table I of Int. J. Quantum Chem. 62, 617: e(3) and e(3)a(1) triplet."""
    n, a, b = rv.coupling([(2, 3), (1, 1)], 'high_spin')
    a, b = a/np.outer(n, n), 2*b/np.outer(n, n)
    np.testing.assert_allclose([a[0, 0], a[0, 1], b[0, 0], b[0, 1], b[1, 1]],
                               [8/9, 1, 8/9, 4/3, 0], atol=1e-12)


@pytest.mark.parametrize('atom,spin,shells,kind', [
    (CH2, 2, [(2, 2)], 'high_spin'), (CH2, 2, [(1, 1), (1, 1)], 'cahf'),
    (CH2, 2, [(1, 1), (1, 1)], ([[0, 1], [1, 0]], [[0, -2], [-2, 0]])),
    ('C 0 0 0; H 0 0 1.1', 3, [(3, 3)], 'high_spin')])
def test_orbital_rotations(atom, spin, shells, kind):
    """The rotations of Kollmar from the initial guess end at the same energy."""
    mf = scf.ROHF(gto.M(atom=atom, basis='6-31g', spin=spin, verbose=0))
    c = mf.eig(mf.get_fock(dm=mf.get_init_guess()), mf.get_ovlp())[1]
    a, b = (rv.average_scf(mf, shells, kind, mo_coeff=c, update=k) for k in ('diagonalize', 'rotate'))
    assert abs(a['e_tot']-b['e_tot']) < 1.e-9 and b['cycles'] < 20
    assert abs(a['mo_energy']-b['mo_energy']).max() < 1.e-5
    if kind == 'high_spin':
        assert abs(b['e_tot']-mf.run(conv_tol=1.e-12).e_tot) < 1.e-9


def test_rotation_is_the_newton_step():
    """Gradient and one-electron Hessian from finite differences, Eq. 84."""
    from scipy.linalg import expm
    rng = np.random.default_rng(2)
    m = [x+x.T for x in rng.normal(size=(2, 6, 6))]
    m[0] += np.diag(np.arange(6)*40.)
    m[1] += np.diag(np.arange(6)*15.)
    blocks = [slice(0, 2), slice(2, 4), slice(4, 6)]
    q = rv._rotation(np, m, blocks, [2., 1.], largest=1e3)

    def energy(i, j, t):
        x = np.zeros((6, 6))
        x[i, j], x[j, i] = t, -t
        u = expm(x)
        return sum(np.trace(u[:, p].T @ f @ u[:, p]) for f, p in zip(m, blocks))
    for i, j in ((0, 2), (1, 3), (0, 5), (3, 4)):
        t = 1.e-3
        e = [energy(i, j, k*t) for k in (-1, 0, 1)]
        assert abs(q[i, j]+(e[2]-e[0])/2*t/(e[2]-2*e[1]+e[0])) < 1.e-4


def test_open_shell_singlet_coupling(ch2):
    """A = 1, B = -2 is the open-shell singlet of two orbitals, E = J + K."""
    r = rv.average_scf(ch2, [(1, 1), (1, 1)], ([[0, 1], [1, 0]], [[0, -2], [-2, 0]]))
    c = r['mo_coeff']
    cas = mcscf.CASCI(ch2, 2, (1, 1))
    h, core = cas.get_h1eff(c)
    eri = ao2mo.restore(1, cas.get_h2eff(c[:, 3:5]), 2)
    e = core+h[0, 0]+h[1, 1]+eri[0, 0, 1, 1]+eri[0, 1, 1, 0]
    assert abs(e-r['e_tot']) < 1.e-9


def test_average_scf_is_stationary(ch2):
    """The energy rises quadratically along random orbital rotations."""
    from scipy.linalg import expm
    shells = [(1, 1), (1, 1)]
    r = rv.average_scf(ch2, shells, 'cahf', conv_tol_grad=1.e-9)
    n = len(r['mo_occ'])
    x = np.random.default_rng(1).normal(size=(n, n))
    x -= x.T

    def energy(t):
        return determinant_mean(ch2, dict(r, mo_coeff=r['mo_coeff'] @ expm(t*x)), shells, 'cahf')
    slope = [(energy(t)-energy(-t))/(2*t) for t in (1.e-3, 2.e-3)]
    assert abs(slope[1]/slope[0]-4) < .05                   # cubic term only
    assert abs((4*slope[0]-slope[1])/3) < 1.e-6
    assert energy(1.e-3) > r['e_tot']


def test_input_errors(ch2):
    with pytest.raises(ValueError):
        rv.canonicalize(ch2, 'unknown')
    with pytest.raises(ValueError):
        rv.coupling([(3, 6)])
    with pytest.raises(ValueError):
        rv.average_scf(ch2, [(2, 1)])
    with pytest.raises(ValueError, match='update'):
        rv.average_scf(ch2, [(2, 2)], update='newton')
    with pytest.raises(ValueError):
        rv.canonicalize(scf.RHF(gto.M(atom='He', verbose=0)).run())
    with pytest.raises(ValueError, match='nonstationary'):
        mf = ch2.copy()
        q = np.linalg.qr(np.eye(len(ch2.mo_occ))+1.e-2*np.tri(len(ch2.mo_occ)))[0]
        mf.mo_coeff = ch2.mo_coeff @ q
        rv.canonicalize(mf)


def test_gpu(ch2):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf import scf as gscf
    mf = gscf.ROHF(ch2.mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    for scheme in rv.SCHEMES:
        a, b = rv.canonicalize(mf, scheme), rv.canonicalize(ch2, scheme)
        assert isinstance(a['mo_coeff'], cupy.ndarray)
        assert np.allclose(a['mo_energy'], b['mo_energy'], atol=1.e-6)
    assert np.allclose(rv.semicanonical(mf)['mo_energy'], rv.semicanonical(ch2)['mo_energy'], atol=1.e-6)
    a = rv.average_scf(mf, [(1, 1), (1, 1)])
    assert abs(a['e_tot']-rv.average_scf(ch2, [(1, 1), (1, 1)])['e_tot']) < 1.e-8
    b = rv.average_scf(mf, [(1, 1), (1, 1)], update='rotate')
    assert abs(a['e_tot']-b['e_tot']) < 1.e-8
