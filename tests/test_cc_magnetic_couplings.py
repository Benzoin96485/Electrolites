"""Static nuclear moment response against a two-electron spinor FCI and finite fields."""
import numpy as np
import pytest
from pyscf import ao2mo, dft
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import cc_magnetic as mag
from electrolites import epr_response, nmr
from tests.test_cc_magnetic import B, M, PerturbedCC, _moment, _pair
from tests.test_nmr_response import NH2, WATER, _run

H3 = 'H 0 .1 -.2; H .3 0 1.3; H 1.55 .54 .2'
K_UNIT = (nist.HARTREE2J/nist.NUC_MAGNETON**2*1e-19
          * (.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4)


def _spin(mol, a):
    """FC and SD from the AO Hessian of the Coulomb potential by parts."""
    with mol.with_rinv_origin(mol.atom_coord(a)):
        t = mol.intor('int1e_ipiprinv', comp=9)+mol.intor('int1e_iprinvip', comp=9)
    t = (t+t.transpose(0, 2, 1)).reshape(3, 3, mol.nao, mol.nao)
    fc = -np.einsum('aaij,bc->bcij', t, np.eye(3))/3
    return fc, .5*(t+fc)


def _fci(mf):
    """All Slater determinants including both spin flips, exact spectral response.

    A non-collinear geometry tests mixed Cartesian components and the ordering
    of the two nuclei. The reference has no spin projection constraint.
    """
    mol, c = mf.mol, mf.mo_coeff
    n = mol.nao
    a, b = np.triu_indices(2*n, 1)
    p, q = a[:, None], b[:, None]
    g = ao2mo.restore(1, ao2mo.kernel(mol, c), n)

    def two(r, s):
        return g[p % n, r % n, q % n, s % n]*(p//n == r//n)*(q//n == s//n)

    def one(x):
        return (x[p, a]*(q == b)+x[q, b]*(p == a)-x[p, b]*(q == a)-x[q, a]*(p == b))

    h = one(np.kron(np.eye(2), c.T @ mf.get_hcore() @ c))+two(a, b)-two(b, a)
    e, u = eigh(h)
    # Transition amplitudes from a fully spin-dependent one-body operator.
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])

    def amplitudes(k):
        def project(ops):
            return np.asarray([one(x) @ u[:, 0] for x in ops]) @ u[:, 1:]

        def spin_op(t):
            return project([sum(np.kron(s, c.T @ y @ c) for s, y in zip(pauli, x))
                            for x in t])
        with mol.with_rinv_origin(mol.atom_coord(k)):
            orbital = -1j*mol.intor_asymmetric('int1e_prinvxp', comp=3)
        fc, sd = _spin(mol, k)
        return dict(pso=project([np.kron(np.eye(2), c.T @ x @ c) for x in orbital]),
                    fc=spin_op(fc), sd=spin_op(sd))

    left, right = amplitudes(0), amplitudes(1)

    def mixed(x, y):
        return 2*((left[x].conj()/(e[0]-e[1:])) @ right[y].T).real

    result = {t: mixed(t, t) for t in left}
    result['fc_sd'] = mixed('fc', 'sd')+mixed('sd', 'fc')
    # Integrate the product of the vector potentials over the FCI density.
    t = np.zeros((2*n, 2*n))
    t[a, b], t[b, a] = u[:, 0], -u[:, 0]
    d = t @ t.T
    dm = c @ (d[:n, :n]+d[n:, n:]) @ c.T
    grid = dft.gen_grid.Grids(mol)
    grid.level = 6
    grid.build()
    dso = np.zeros((3, 3))
    for first in range(0, len(grid.coords), 10000):
        block = slice(first, first+10000)
        xyz = grid.coords[block]
        ao = dft.numint.eval_ao(mol, xyz)
        rho = np.einsum('gi,gi->g', ao @ dm, ao)*grid.weights[block]

        def potential(k):
            d = xyz-mol.atom_coord(k)
            return np.cross(np.eye(3)[:, None], d/np.linalg.norm(d, axis=1)[:, None]**3)
        dso += np.einsum('xgi,ygi,g->xy', potential(0), potential(1), rho)
    result['dso'] = dso
    return {k: t*K_UNIT for k, t in result.items()}


def test_spinor_fci():
    mf = _run(H3, basis='6-31g**', charge=1)
    ref = _fci(mf)
    for mode in ('unrelaxed', 'relaxed'):
        st = mag.solve(mf, orbitals=mode, tol=1e-10)
        q = mag.spin_spin(st, [(0, 1), (1, 0)], terms=mag.J_TERMS)
        for t, x in ref.items():
            a, b = q['K'][t]
            assert abs(x).max() > 1e-5
            np.testing.assert_allclose(a, b.T, atol=1e-7)
            np.testing.assert_allclose(a, x, atol=2e-5 if t == 'dso' else 1e-7)
        np.testing.assert_allclose(q['K']['total'][0], sum(ref.values()), atol=2e-5)
        assert abs(q['K_iso']['fc_sd']).max() < 1e-10
        assert abs(q['K_fc']-q['K_iso']['fc']).max() < 1e-12
        g = q['g_factors'][0]*q['g_factors'][1]
        conv = g*1e19*nist.NUC_MAGNETON**2/nist.PLANCK
        np.testing.assert_allclose(q['J']['total'], q['K']['total']*conv, atol=1e-9)


@pytest.mark.parametrize('mode, frozen', [('relaxed', 1), ('unrelaxed', 0)])
def test_mixed_moments(mode, frozen):
    """Finite fields on two sites with complex orbital and real spin operators."""
    mf = _run(WATER, basis='sto-3g')
    mol = mf.mol
    st = mag.solve(mf, frozen=frozen, orbitals=mode, tol=1e-10)
    ref = PerturbedCC(mf, frozen=frozen, fixed=mode == 'unrelaxed')
    pairs = [(0, 1)]
    got = mag.spin_spin(st, pairs, terms=mag.J_TERMS)['K']
    if mode == 'relaxed':
        scf = nmr.spin_spin(mf, pairs, tol=1e-11)['K']
        got = {t: x-scf[t] for t, x in got.items()}

    def ops(k, direction):
        p = 1j*_moment(mol, k, direction)
        f = np.einsum('x,xwij->wij', direction, sum(_spin(mol, k)))
        return np.array([p, p]), [np.array([x, -x]) for x in f]

    (x, a), (y, b) = ops(0, B), ops(1, M)
    pso = _pair(ref, x, y)*K_UNIT
    spin = sum(_pair(ref, v, w, 1e-3) for v, w in zip(a, b))*K_UNIT
    np.testing.assert_allclose(B @ got['pso'][0] @ M, pso, atol=1e-6, rtol=2e-5)
    total = sum(got[t][0] for t in ('fc', 'sd', 'fc_sd'))
    np.testing.assert_allclose(B @ total @ M, spin, atol=1e-6, rtol=2e-5)


def test_selection_and_limits():
    mf = _run(WATER, basis='sto-3g', unrestricted=True)
    st = mag.solve(mf)
    before = set(st.work.cache)
    fc = mag.spin_spin(st, [(1, 0)])
    assert set(fc['J']) == {'fc', 'total'}
    assert set(st.work.cache)-before == {('contact', 0)}
    q = mag.spin_spin(st, [(1, 0)], terms='sd')
    assert set(q['J']) == {'sd', 'total'}
    assert set(st.work.cache)-before == {('contact', 0), ('sd', 0)}
    for kw in (dict(terms=()), dict(terms=['bogus']), dict(nquad=0), dict(nquad=True)):
        with pytest.raises(ValueError):
            mag.spin_spin(st, **kw)
    for kw in (dict(tol=0), dict(tol=np.nan), dict(max_cycle=False), dict(max_memory=np.nan)):
        with pytest.raises(ValueError):
            mag.solve(mf, **kw)
    uhf = mag.solve(_run(NH2, spin=1, basis='sto-3g'))
    with pytest.raises(NotImplementedError, match='closed-shell'):
        mag.spin_spin(uhf, terms=['sd'])
    a = mag.hyperfine(uhf, [0])[0]
    b = mag.hyperfine(uhf, [0], g_factor=nist.G_ELECTRON/2)[0]
    for k in ('A', 'A_iso', 'A_dip', 'principal_dip', 'A_orb', 'A_total'):
        np.testing.assert_allclose(a[k], 2*b[k])
    assert a['rho_spin'] == b['rho_spin']


def test_rotation_and_isotopes():
    """The two nuclear axes transform separately, K is isotope-independent."""
    rot = np.array([[-20, 4, 22], [20, -10, 20], [10, 28, 4]])/30

    def transform(mf):
        xyz = mf.mol.atom_coords() @ rot+[3., -2., 5.]
        atoms = [(mf.mol.atom_symbol(k), r) for k, r in enumerate(xyz)]
        return _run(atoms, spin=mf.mol.spin, basis='sto-3g')

    mf = _run(WATER, basis='sto-3g')
    s = mag.solve(mf, orbitals='unrelaxed', tol=1e-10)
    t = mag.solve(transform(mf), orbitals='unrelaxed', tol=1e-10)
    a = mag.spin_spin(s, [(0, 1)], terms=mag.J_TERMS)
    b = mag.spin_spin(t, [(0, 1)], terms=mag.J_TERMS, g_factors={1: -a['g_factors'][1]})
    for k in a['K']:
        np.testing.assert_allclose(rot.T @ a['K'][k] @ rot, b['K'][k], atol=1e-6)
        np.testing.assert_allclose(rot.T @ a['J'][k] @ rot, -b['J'][k], atol=1e-6)
    uhf = _run(NH2, spin=1, basis='sto-3g')
    u, v = [mag.hyperfine_gauge(mag.solve(x), [1]).A for x in (uhf, transform(uhf))]
    np.testing.assert_allclose(rot.T @ u @ rot, v, atol=1e-8)


@pytest.mark.parametrize('mode', ['relaxed', 'unrelaxed'])
def test_intersite_gauge(mode):
    """Independent real-space quadrature and a field in the CCSD Hamiltonian."""
    mf = _run(NH2, spin=1, basis='sto-3g')
    mol = mf.mol
    s = mag.solve(mf, orbitals=mode, frozen=1, tol=1e-10)
    got = mag.hyperfine_gauge(s, [1])
    g = got.g_N[0]
    unit = (.5*nist.G_ELECTRON*nist.ALPHA**4*g*nist.E_MASS/nist.PROTON_MASS
            * nist.HARTREE2J/nist.PLANCK*1e-6/4)
    a = got.A[0]
    ref = epr_response.hyperfine_gauge_integrals(mol, 1, np.eye(mol.nao))
    grid = unit*np.einsum('xyij,ji->yx', ref, s.dm[0]-s.dm[1])
    np.testing.assert_allclose(a, grid, rtol=2e-5, atol=1e-7)
    np.testing.assert_allclose(mag.hyperfine_gauge(s, [1], nquad=150).A, got.A, atol=1e-9)
    assert abs(a-a.T).max() > 1e-5
    # A target charge must have no effect, unlike a remote SOC centre.
    b = mag.hyperfine_gauge(s, [1], charges=[14, 0, 2], g_factors={'H': g/2})
    np.testing.assert_allclose(a, b.A[0])
    with pytest.raises(ValueError, match='quadrature|nquad'):
        mag.hyperfine_gauge(s, nquad=0)

    op = np.einsum('x,y,yxij->ij', B, M, ref)
    field = PerturbedCC(mf, frozen=1, fixed=mode == 'unrelaxed')
    t = np.array([op, -op])
    fd = [(field.e_corr(operator=h*t)-field.e_corr(operator=-h*t))/(2*h)
          for h in (2e-4, 1e-4, 5e-5)]
    dm0 = mf.make_rdm1()
    corr = B @ a @ M-unit*np.einsum('ij,ji->', op, dm0[0]-dm0[1])
    for x, y in zip(fd, fd[1:]):
        np.testing.assert_allclose(corr, unit*(4*y-x)/3, atol=2e-8, rtol=1e-4)
