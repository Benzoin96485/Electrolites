"""ROHF of a single configuration state function."""
from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from pyscf import ao2mo, fci, gto, mcscf, scf

from electrolites import csf_rohf as cr
from electrolites import rohf_variants as rv
from electrolites._population import host

N2 = 'N 0 0 0; N 0 0 2.2'
NOH = 'O 0 0 0; N 0 0 2.3; H 0 1 2.3'
CH2 = 'C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35'


def paths(n):
    """All CSFs of n electrons."""
    return [''.join(x) for x in product('+-', repeat=n)
            if min(np.cumsum([1 if k == '+' else -1 for k in x])) >= 0]


def reference(atom, spin, fragments=None, df=False, **kwargs):
    mf = scf.ROHF(gto.M(atom=atom, spin=spin, verbose=0, **({'basis': '6-31g'} | kwargs)))
    if df:
        mf = mf.density_fit(auxbasis='def2-svp-jkfit')
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    return mf, cr.fragment_orbitals(mf, fragments) if fragments else mf.mo_coeff


@pytest.fixture(scope='module')
def noh():
    return reference(NOH, 4, [(0, 2), (1, 2)])


def cas_energy(mf, c, csf):
    """Expectation value of the determinant expansion with the CASCI Hamiltonian."""
    n, ne = len(csf), (csf.count('+'), csf.count('-'))
    nc = (mf.mol.nelectron-n)//2
    cas = mcscf.CASCI(mf, n, ne)
    h, core = cas.get_h1eff(c, ncore=nc)
    eri = ao2mo.restore(1, cas.get_h2eff(c[:, nc:nc+n]), n)
    return core+fci.direct_spin1.energy(h, eri, cr.ci_vector(csf), n, ne)


@pytest.mark.parametrize('n', range(1, 7))
def test_coefficients_from_determinants(n):
    groups = {}
    for csf in paths(n):
        ne = (csf.count('+'), csf.count('-'))
        ci = cr.ci_vector(csf)
        # The spins of the first k orbitals define the genealogical path.
        rdm1, rdm2 = fci.direct_spin1.make_rdm12(ci, n, ne)
        assert np.allclose(rdm1, np.eye(n), atol=1.e-12)
        dot = -.5*(np.einsum('tuut->tu', rdm2)+.5)          # <E_tu E_ut> - 1 = -1/2 - 2 s_t.s_u
        np.fill_diagonal(dot, .75)
        corr = cr.spin_correlation(csf)
        assert np.allclose(dot, corr, atol=1.e-12)
        spin = np.cumsum([.5 if k == '+' else -.5 for k in csf])
        assert np.allclose([corr[:k, :k].sum() for k in range(1, n+1)], spin*(spin+1), atol=1.e-12)
        assert abs(fci.spin_op.spin_square(ci, n, ne)[0]-spin[-1]*(spin[-1]+1)) < 1.e-10
        groups.setdefault(ne, []).append(ci.ravel())
        # one value for all pairs of two runs
        shells, (_, b) = cr.coupling(csf)
        label = np.repeat(np.arange(len(shells)), [k for k, _ in shells])
        full = 1+4*corr
        np.fill_diagonal(full, 2.)
        assert np.allclose(full, b[np.ix_(label, label)], atol=1.e-12)
    for v in groups.values():
        assert np.allclose(np.array(v) @ np.array(v).T, np.eye(len(v)), atol=1.e-12)


def test_published_coefficients():
    """Tables 1 and 2 of J. Phys. Chem. A 128, 5041 (2024)."""
    table = {'+-': [[2, -2], [-2, 2]], '++-': [[2, -1], [-1, 2]],
             '+-+': [[2, -2, 1], [-2, 2, 1], [1, 1, 2]], '++++-': [[2, -1/2], [-1/2, 2]],
             '+++-+': [[2, -2/3, 11/6], [-2/3, 2, 1/2], [11/6, 1/2, 2]],
             '++-++': [[2, -1, 5/3], [-1, 2, 2/3], [5/3, 2/3, 2]],
             '+++--': [[2, -2/3], [-2/3, 2]],
             '++-+-': [[2, -1, 5/3, -1/3], [-1, 2, 2/3, 5/3], [5/3, 2/3, 2, -1], [-1/3, 5/3, -1, 2]]}
    for csf, b in table.items():
        assert np.allclose(cr.coupling(csf)[1][1], b, atol=1.e-12)
    # two high-spin centres s coupled to a singlet: s_t.s_u = -s(s+1)/(2s)^2
    assert np.allclose(cr.coupling('+'*20+'-'*20)[1][1][0, 1], 1-4*110/400)


@pytest.mark.parametrize('df', [False, True])
@pytest.mark.parametrize('csf', ['++--', '+-+-', '+++-', '++-+', '+-++'])
def test_energy_is_casci_expectation_value(csf, df):
    mf, c = reference(NOH, 4, [(0, 2), (1, 2)], df)
    r = cr.scf(mf, csf, mo_coeff=c)
    assert r['grad'] < 1.e-6
    assert abs(cas_energy(mf, r['mo_coeff'], csf)-r['e_tot']) < 1.e-9
    n, ne = 4, (csf.count('+'), csf.count('-'))
    up, down = fci.direct_spin1.make_rdm1s(cr.ci_vector(csf), n, ne)
    assert np.allclose(np.diag(up-down), r['spin_population'], atol=1.e-12)


@pytest.mark.parametrize('df', [False, True])
def test_high_spin_is_rohf(df):
    mf, c = reference(CH2, 2, df=df)
    r = cr.scf(mf, '++', mo_coeff=c, conv_tol_grad=1.e-8)
    assert abs(r['e_tot']-mf.e_tot) < 1.e-9 and r['spin'] == 1
    assert abs(cr.gradient(mf, r)-mf.nuc_grad_method().kernel()).max() < 1.e-7


def test_separated_atoms_do_not_couple():
    """The six electrons of two distant N atoms give the same energy for S = 0 and 3."""
    mf, c = reference('N 0 0 0; N 0 0 30', 6, [(0, 3), (1, 3)])
    r = cr.scf(mf, '+++---', mo_coeff=c)
    atom = scf.ROHF(gto.M(atom='N', basis='6-31g', spin=3, verbose=0)).run(conv_tol=1.e-12)
    assert abs(r['e_tot']-2*atom.e_tot) < 1.e-8 and abs(mf.e_tot-2*atom.e_tot) < 1.e-8


def test_exchange_splitting():
    """With the same orbitals, S = 0 and S = 3 differ by the exchange integrals alone."""
    mf, c = reference('N 0 0 0; N 0 0 3.6', 6, [(0, 3), (1, 3)])
    r = cr.scf(mf, '+++---', mo_coeff=c)
    fixed = [cas_energy(mf, r['mo_coeff'], k) for k in ('+++---', '++++++')]
    k = ao2mo.kernel(mf.mol, r['mo_coeff'][:, 4:10], compact=False).reshape([6]*4)
    total = np.einsum('tuut->', k[:3, 3:, 3:, :3])
    # E = const - 2 K_tu <s_t.s_u>: -5/12 and 1/4
    assert abs(fixed[1]-fixed[0]+2*total*(1/4+5/12)) < 1.e-10


@pytest.mark.parametrize('csf', ['++--', '+++-'])
def test_stationary_with_exact_hessian(noh, csf):
    mf, c = noh
    r = cr.scf(mf, csf, mo_coeff=c, conv_tol_grad=1.e-8)
    x = np.random.default_rng(3).normal(size=(c.shape[1],)*2)*.1
    x -= x.T
    e = {t: cas_energy(mf, r['mo_coeff'] @ expm(t*x), csf) for t in (0, .01, -.01, .02, -.02)}
    slope = [(e[t]-e[-t])/(2*t) for t in (.01, .02)]
    assert abs((4*slope[0]-slope[1])/3) < 1.e-6
    model = cr._ShellModel(mf, np.asarray(r['mo_coeff']), r)
    point = cr.trah._Point(model, model.start)
    pairs = x[model.pairs[0]]
    curvature = [(e[t]+e[-t]-2*e[0])/t**2 for t in (.01, .02)]
    assert abs((4*curvature[0]-curvature[1])/3-2*pairs @ point.product(pairs[None])[0]) < 2.e-4*abs(curvature[0])


def test_saddle_point(noh):
    mf, c = noh
    a = cr.scf(mf, '+++-', mo_coeff=c)
    low = cr.stability(mf, a)
    assert low['stable'] is False and low['eigenvalues'][0] < -1.e-3
    b = cr.scf(mf, '+++-', mo_coeff=c, update='trah')
    assert b['e_tot'] < a['e_tot']-1.e-3 and cr.stability(mf, b)['stable'] is True
    assert abs(cas_energy(mf, b['mo_coeff'], '+++-')-b['e_tot']) < 1.e-9
    assert cr.stability(mf, cr.scf(mf, '++--', mo_coeff=c))['stable'] is True


@pytest.mark.parametrize('kind,csf', [('exact', '++--'), ('exact', '++-+'), ('df', '+++-'),
                                      ('x2c', '+-'), ('ecp', '+-+'), ('cahf', None)])
def test_gradient(kind, csf):
    setup = dict(exact=(NOH, 4, [(0, 2), (1, 2)], {}), df=(NOH, 4, [(0, 2), (1, 2)], {}),
                 x2c=(CH2, 2, None, {}), cahf=(CH2, 2, None, {}),
                 ecp=('Zn 0 0 0; N 0 .1 2.1', 3, None, dict(basis='lanl2dz', ecp={'Zn': 'lanl2dz'})))
    atom, spin, fragments, options = setup[kind]
    mol = gto.M(atom=atom, spin=spin, verbose=0, **({'basis': '6-31g'} | options))

    def field(m):
        mf = scf.ROHF(m)
        return mf.density_fit() if kind == 'df' else mf.sfx2c1e() if kind == 'x2c' else mf

    def solve(mf, c):
        s = mf.get_ovlp()
        c = c @ np.linalg.inv(np.linalg.cholesky(c.T @ s @ c)).T
        if csf is None:
            return rv.average_scf(mf, [(2, 2)], 'cahf', mo_coeff=c, update='rotate',
                                  conv_tol_grad=1.e-8)
        return cr.scf(mf, csf, mo_coeff=c, conv_tol_grad=1.e-8, max_cycle=500)
    mf = field(mol).run(conv_tol=1.e-11)
    c = cr.fragment_orbitals(mf, fragments) if fragments else mf.mo_coeff
    r = solve(mf, c)
    g = cr.gradient(mf, r)
    x = mol.atom_coords()
    error = []
    for h in (1.e-2, 5.e-3):
        e = []
        for t in (h, -h):
            y = x.copy()
            y[1, 2] += t
            e.append(solve(field(mol.set_geom_(y, unit='Bohr', inplace=False)), r['mo_coeff'])['e_tot'])
        error.append((e[0]-e[1])/(2*h)-g[1, 2])
    assert abs((4*error[1]-error[0])/3) < 3.e-7
    assert abs(error[1]) < 5.e-6 and abs(g.sum(axis=0)).max() < 1.e-6


def test_doubly_occupied_and_empty_orbitals_in_the_pattern(noh):
    mf, c = noh
    nc = int((mf.mo_occ == 2).sum())
    a = cr.scf(mf, '++--', mo_coeff=c)
    order = np.arange(c.shape[1])
    # window: open, closed, open, virtual, open, open
    order[nc-1:nc+5] = [nc, nc-1, nc+1, nc+4, nc+2, nc+3]
    b = cr.scf(mf, [1, 2, 1, 0, -1, -1], mo_coeff=c[:, order])
    assert abs(a['e_tot']-b['e_tot']) < 1.e-9 and b['csf'] == '++--'


def test_input_errors(noh):
    mf, c = noh
    for bad in ('-+', '+-*', '', [1, 3], '+--'):
        with pytest.raises(ValueError):
            cr.coupling(bad)
    with pytest.raises(ValueError, match='number of electrons'):
        cr.scf(mf, '+-+', mo_coeff=c)
    with pytest.raises(ValueError, match='all open orbitals'):
        cr.fragment_orbitals(mf, [(0, 2)])
    r = cr.scf(mf, '++--', mo_coeff=c, conv_tol=1.e9, conv_tol_grad=1.e9)
    with pytest.raises(ValueError, match='nonstationary'):
        cr.gradient(mf, r)
    ks = gto.M(atom='He', verbose=0).ROKS()
    with pytest.raises(NotImplementedError):
        cr.gradient(ks, dict(r, grad=0.))


def test_gpu(noh):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf import scf as gscf
    for df in (False, True):
        cpu, c = reference(NOH, 4, [(0, 2), (1, 2)], df)
        gpu = gscf.ROHF(cpu.mol)
        if df:
            gpu = gpu.density_fit(auxbasis='def2-svp-jkfit')
        gpu.mo_coeff, gpu.mo_occ = cupy.asarray(cpu.mo_coeff), cupy.asarray(cpu.mo_occ)
        c = cr.fragment_orbitals(gpu, [(0, 2), (1, 2)])
        for csf, update in (('++--', 'rotate'), ('+++-', 'trah')):
            a = cr.scf(cpu, csf, mo_coeff=host(c), update=update, conv_tol_grad=1.e-7)
            b = cr.scf(gpu, csf, mo_coeff=c, update=update, conv_tol_grad=1.e-7)
            assert isinstance(b['mo_coeff'], cupy.ndarray)
            assert abs(a['e_tot']-b['e_tot']) < 1.e-8
            assert abs(cr.gradient(cpu, a)-cr.gradient(gpu, b)).max() < 1.e-6
            assert np.allclose(cr.stability(cpu, a)['eigenvalues'],
                               cr.stability(gpu, b)['eigenvalues'], atol=1.e-5)
        q = rv.average_scf(gpu, [(2, 2), (2, 2)], 'cahf', mo_coeff=c, update='rotate',
                           conv_tol_grad=1.e-7)
        p = rv.average_scf(cpu, [(2, 2), (2, 2)], 'cahf', mo_coeff=host(c), update='rotate',
                           conv_tol_grad=1.e-7)
        assert abs(cr.gradient(cpu, p)-cr.gradient(gpu, q)).max() < 1.e-6
