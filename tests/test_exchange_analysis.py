"""Heisenberg levels, spin projection, corresponding orbitals and J decomposition."""
from itertools import combinations, product

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, scf
from pyscf.data.nist import HARTREE2WAVENUMBER
from scipy.optimize import minimize

from benchmarks.exchange_analysis import DATA, decomposition, fci_levels, network
from benchmarks.exchange_analysis import effective_couplings
from electrolites import csf_rohf
from electrolites import exchange_analysis as ea
from electrolites.exchange import (fit_exchange, follow_stability, multicenter_exchange,
                                   spin_flip)

H3 = 'H 0 0 0; H 0 0 2.4; H 2.35 0 1.1'


def _spin_matrices(spins):
    """S_i^x, S_i^y, S_i^z in the full product space, without sparse algebra."""
    dims = [int(2*s)+1 for s in spins]
    out = []
    for k, s in enumerate(spins):
        m = np.arange(s, -s-1, -1)
        up = np.array([[np.sqrt(s*(s+1)-b*(b+1)) if a == b+1 else 0. for b in m] for a in m])
        ops = []
        for x in ((up+up.T)/2, (up-up.T)/2j, np.diag(m)):
            full = np.eye(1)
            for n, d in enumerate(dims):
                full = np.kron(full, x if n == k else np.eye(d))
            ops.append(full)
        out.append(ops)
    return out


@pytest.mark.parametrize('spins', [(2, 1.5), (.5, 1, 1.5), (.5, .5, .5, .5), (1, .5, 1, .5)])
def test_levels_against_full_diagonalization(spins):
    rng = np.random.default_rng(4)
    n = len(spins)
    J = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        J[i, j] = J[j, i] = rng.uniform(-60, 60)
    ops = _spin_matrices(spins)
    dot = lambda i, j: sum(ops[i][k] @ ops[j][k] for k in range(3))  # noqa: E731
    h = sum(-2*J[i, j]*dot(i, j) for i, j in combinations(range(n), 2))
    total = sum(dot(i, j) for i, j in product(range(n), repeat=2))
    lv = ea.spin_levels(spins, J, offset=-1.)
    multiplicity = (lv.count*(2*lv.S+1)).astype(int)
    assert multiplicity.sum() == len(h)
    np.testing.assert_allclose(np.repeat(lv.energies, multiplicity), np.linalg.eigvalsh(h), atol=1e-9)
    # A weak field on S_z and S^2 terms separates the states of one level.
    sz = sum(o[2] for o in ops)
    e, v = np.linalg.eigh(h+1e-3*total-1e-4*sz)
    for k, S in enumerate(lv.S):
        i = np.argmin(abs(e-(lv.energies[k]+1e-3*S*(S+1)-1e-4*S)))
        site = [np.vdot(v[:, i], o[2] @ v[:, i]).real for o in ops]
        np.testing.assert_allclose(site, S*lv.projection[k], atol=1e-6)
    np.testing.assert_allclose(lv.projection.sum(axis=1), lv.S > 0, atol=1e-10)
    np.testing.assert_allclose(lv.correlation.sum(axis=(1, 2)), lv.S*(lv.S+1), atol=1e-9)
    np.testing.assert_allclose(lv.total, -1+lv.energies/HARTREE2WAVENUMBER)
    # Hellmann-Feynman: dE/dJ_01 = -2 <S_0 . S_1>
    for step in (1e-2, 1e-3):
        d = np.zeros_like(J)
        d[0, 1] = d[1, 0] = step
        up, down = (ea.spin_levels(spins, J+x*d) for x in (1, -1))
        slope = (up.energies-down.energies)/(2*step)
        np.testing.assert_allclose(slope, -2*lv.correlation[:, 0, 1], atol=1e-4)


def test_two_and_three_spin_formulas():
    a, b, J = 2., 1.5, -152.48
    lv = ea.spin_levels([a, b], [[0, J], [J, 0]])
    S = lv.S
    np.testing.assert_allclose(lv.energies, -J*(S*(S+1)-a*(a+1)-b*(b+1)), atol=1e-9)
    np.testing.assert_allclose(lv.projection[:, 0], .5+(a*(a+1)-b*(b+1))/(2*S*(S+1)), atol=1e-12)
    # The Mn(III)Mn(IV) ground doublet has the coefficients 2 and -1.
    np.testing.assert_allclose(lv.projection[0], [2, -1], atol=1e-12)
    # Isosceles triangle (Kambe): S_12 is a good quantum number.
    s, J, K = 2.5, -30., -11.
    lv = ea.spin_levels([s]*3, [[0, K, J], [K, 0, J], [J, J, 0]])
    want = []
    for s12 in range(6):
        for S in np.arange(abs(s12-s), s12+s+1):
            e = -K*(s12*(s12+1)-2*s*(s+1))-J*(S*(S+1)-s12*(s12+1)-s*(s+1))
            want.append((e, S))
    want = np.array(sorted(want))
    np.testing.assert_allclose(np.repeat(lv.energies, lv.count), want[:, 0], atol=1e-8)
    # Equilateral spin frustration: two degenerate doublets, average c = 1/3.
    lv = ea.spin_levels([.5]*3, -10.*(1-np.eye(3)))
    assert lv.count.tolist() == [2, 1] and lv.S.tolist() == [.5, 1.5]
    np.testing.assert_allclose(lv.energies, [-15, 15], atol=1e-10)
    np.testing.assert_allclose(lv.projection, 1/3, atol=1e-10)
    np.testing.assert_allclose(lv.populations(1e7), [.5, .5], atol=1e-4)


def _h3(cls=scf.ROHF, atom=H3, spin=3, basis='6-31g'):
    mf = cls(gto.M(atom=atom, spin=spin, basis=basis, verbose=0))
    mf.conv_tol_grad = 1e-8
    return mf.run(conv_tol=1e-13)


def _neutral_block(mol, core, c):
    """CI matrix of the determinants with one electron in each orbital, S = low."""
    n = c.shape[1]
    dm = 2*core @ core.T
    jk = scf.hf.get_jk(mol, dm)
    veff = jk[0]-.5*jk[1]
    h = scf.hf.get_hcore(mol)
    const = mol.energy_nuc()+np.sum(dm*(h+.5*veff))
    h1, h2 = c.T @ (h+veff) @ c, ao2mo.kernel(mol, c)
    nelec = (n+1)//2, n//2
    dets = []
    for up in combinations(range(n), nelec[0]):
        a = sum(1 << k for k in up)
        dets.append((fci.cistring.str2addr(n, nelec[0], a),
                     fci.cistring.str2addr(n, nelec[1], (1 << n)-1-a)))
    size = [fci.cistring.num_strings(n, k) for k in nelec]
    hop = fci.direct_spin1.absorb_h1e(h1, h2, n, nelec, .5)
    out = np.zeros((len(dets),)*2)
    for k, d in enumerate(dets):
        x = np.zeros(size)
        x[d] = 1
        y = fci.direct_spin1.contract_2e(hop, x, n, nelec)
        out[:, k] = [y[i] for i in dets]
    return out+const*np.eye(len(dets)), h2


def test_direct_exchange_is_the_neutral_ci_limit():
    # Fixed orthogonal orbitals: J0_ij = K_ij for S = 1/2 and H is exactly Heisenberg.
    mf = _h3()
    d = ea.decompose(mf, [[0], [1], [2]], [.5]*3)
    c = d.orbitals
    hmat, eri = _neutral_block(mf.mol, np.zeros((mf.mol.nao, 0)), c)
    k = ao2mo.restore(1, eri, 3)
    np.testing.assert_allclose(d.direct, [k[i, j, i, j]*HARTREE2WAVENUMBER for i, j in d.pairs],
                               atol=2e-5)
    assert abs(d.residuals['nopt']).max() < 1e-10
    fit = ea.fit_exchange([.5]*3, d.signs, d.energies['nopt'])
    levels = ea.spin_levels(fit)
    np.testing.assert_allclose(np.linalg.eigvalsh(hmat), np.repeat(levels.total, levels.count),
                               atol=1e-9)
    assert d.energies['nopt'][0] == pytest.approx(mf.e_tot, abs=1e-10)
    # The relaxation energies are variational bounds.
    assert np.all(d.energies['core'] < d.energies['nopt']+1e-11)
    assert np.all(d.energies['magnetic'] < d.energies['nopt']+1e-11)


def test_direct_exchange_of_triplet_centers_against_csf():
    # Two OH radicals with doubly occupied orbitals, then two CH2 triplets.
    mf = _h3(atom='O 0 0 0; H 0 0 .97; O 0 0 3.2; H .3 0 4.13', spin=2, basis='6-31g')
    d = ea.decompose(mf, [[0, 1], [2, 3]], [.5, .5])
    hmat, _ = _neutral_block(mf.mol, mf.mo_coeff[:, mf.mo_occ == 2], d.orbitals)
    lv = ea.spin_levels(ea.fit_exchange([.5]*2, d.signs, d.energies['nopt']))
    np.testing.assert_allclose(np.linalg.eigvalsh(hmat), lv.total, atol=1e-9)
    mf = _h3(atom='C 0 0 0; H 0 .99 .3; H 0 -.99 .3; C 0 0 3.; H .99 0 3.3; H -.99 0 3.3',
             spin=4, basis='sto-3g')
    d = ea.decompose(mf, [[0, 1, 2], [3, 4, 5]], [1., 1.])
    hmat, _ = _neutral_block(mf.mol, mf.mo_coeff[:, mf.mo_occ == 2], d.orbitals)
    lv = ea.spin_levels(ea.fit_exchange([1.]*2, d.signs, d.energies['nopt']))
    # The diagonal energy of the CSF whose sites have S = 1.
    for csf in ('++++', '++--'):
        corr = csf_rohf.spin_correlation(csf)
        k = np.array([[_exchange(mf.mol, x, y) for y in d.orbitals.T] for x in d.orbitals.T])
        i, j = np.triu_indices(4, 1)
        e = d.energies['nopt'][0]+np.sum(k[i, j]*(.5-2*corr[i, j]))
        S = 2 if csf == '++++' else 0
        assert lv.total[lv.S == S][0] == pytest.approx(e, abs=1e-9)


def _exchange(mol, x, y):
    return np.einsum('ij,i,j->', scf.hf.get_jk(mol, np.outer(y, y))[1], x, x)


def test_kinetic_step_is_the_minimum_in_the_magnetic_space():
    mf = _h3(scf.UHF, 'H 0 0 -1.5; He 0 0 0; H 0 0 1.6', 2)
    d = ea.decompose(mf, [[0], [2]], [.5, .5])
    core = ea._shells(mf, np, mf.get_ovlp(), 'qro')[0]
    energy = ea._Energy(mf, np, mf.get_ovlp())
    # Unrestricted energy as a function of the two rotation angles of the pair.
    def e(x):
        return energy(np.hstack([core, d.orbitals @ [[np.cos(x[0])], [np.sin(x[0])]]]),
                      np.hstack([core, d.orbitals @ [[-np.sin(x[1])], [np.cos(x[1])]]]))[0]

    grid = np.linspace(-np.pi/2, np.pi/2, 13)
    start = min(product(grid, grid), key=e)
    best = minimize(e, start, tol=1e-9).fun
    assert d.energies['core'][1] == pytest.approx(best, abs=1e-9)
    # A UHF contains its QRO open shells: freezing them costs no energy.
    assert d.energies['magnetic'][0] == pytest.approx(mf.e_tot, abs=1e-9)
    assert max(max(g) for g in d.gradients.values() if g) < 1e-6
    y = d.yamaguchi
    assert y['direct'] == pytest.approx(d.direct[0], abs=1e-6)
    assert y['sum'] == pytest.approx(y['direct']+y['kinetic']+y['polarization'])


def test_two_center_projection_uses_the_manual_gaps():
    # Section 5.29 of the ORCA 7 manual. Use different <S^2> in every
    # determinant, including the two that must *not* supply denominators.
    signs = np.array([[1, 1], [1, -1]])
    e = {key: np.array(row)/HARTREE2WAVENUMBER for key, row in
         [('nopt', (-200., -150.)), ('core', (-200., -260.)), ('magnetic', (-250., -190.))]}
    s2 = {'nopt': np.array([3.75, 1.75]), 'core': np.array([3.75, 1.35]),
          'magnetic': np.array([3.79, 1.91])}
    expected = dict(direct=25., kinetic=-50., polarization=5., sum=-20.)
    for order in ([0, 1], [1, 0]):
        got = ea._orca_pair_projection(signs[order], {k: x[order] for k, x in e.items()},
                                       {k: x[order] for k, x in s2.items()})
        assert got == pytest.approx(expected, abs=1e-12)
    assert ea._orca_pair_projection(np.ones((4, 3)), e, s2) == {}
    s2['core'][1] = s2['nopt'][0]
    with pytest.raises(ValueError, match='spin-square gap'):
        ea._orca_pair_projection(signs, e, s2)


def test_stored_orca_pair_energy_scale():
    # At NOpt, alpha and beta magnetic orbitals are orthogonal. For
    # n_a,n_b singly occupied orbitals, <S^2>_HS - <S^2>_BS = n_a*n_b.
    # Each printed coupling is rounded to 0.01 cm^-1. Find the scale
    # interval common to the direct and polarization terms of every run.
    intervals = []
    for ref in DATA['decomposition'].values():
        na, nb = map(int, ref['input'].split('DecompositionPath ')[1].split()[0].split(','))
        e = ref['energies']
        direct = (e['bs_nopt'] - e['hs_reference'])/(na*nb)
        polarization = (e['bs_magnetic'] - e['hs_magnetic'])/(na*nb) - direct
        for key, value in [('J_0', direct), ('J_SP', polarization)]:
            printed = ref['printed_J_cm'][key]
            intervals.append(sorted(((printed-.005)/value, (printed+.005)/value)))
    lo = max(a for a, _ in intervals)
    hi = min(b for _, b in intervals)
    assert 219454.27 < lo < hi < 219454.51 < HARTREE2WAVENUMBER


@pytest.mark.parametrize('name', ['hhe_uhf', 'hhe_rohf', 'hfh_uhf', 'hfh_rohf', 'nhh_uhf', 'nhh_rohf'])
def test_orca_decomposition(name):
    r = decomposition(name)
    assert max(map(abs, r['errors'].values())) < 3e-9
    for mine, orca in (('direct', 'J_0'), ('kinetic', 'J_KE'), ('polarization', 'J_SP')):
        # The printed ORCA results are consistent with a scale smaller by 9e-5.
        assert r['J_cm'][mine] == pytest.approx(r['printed'][orca], rel=2e-4, abs=.02)


def test_network_overlaps_and_hyperfine():
    r = network()
    assert r['errors']['energy'] < 2e-9 and r['errors']['spin_square'] < 2e-6
    assert r['errors']['contact'] < .01 and r['errors']['dipolar'] < 5e-4
    last = DATA['network']['states'][3]['uco_overlap'][:4]
    np.testing.assert_allclose(r['overlaps'][3], last, atol=1e-5)
    # Two M=3/2 determinants of N + 2H. N_beta=3. Reconstruct the third
    # singular value from the independently printed <S^2> and first two.
    for i in (1, 2):
        row = DATA['network']['states'][i]
        s1, s2, printed = row['uco_overlap']
        missing = np.sqrt(1.5*2.5 + 3 - s1**2 - s2**2 - row['spin_square'])
        assert printed == 0. and missing > .15
        assert r['overlaps'][i][2] == pytest.approx(missing, abs=8e-5)
    for sigma, square in zip(r['overlaps'], r['pair_square']):
        sigma = np.array(sigma)
        assert np.triu(square).sum() == pytest.approx((sigma[sigma < .85]**2).sum(), abs=1e-12)


def test_projection_against_full_ci():
    r = fci_levels([(0, 0, 0), (0, 0, 3.), (2.9, 0, 1.3)])
    assert [x['S'] for x in r['levels']] == [x['S'] for x in r['fci']]
    for a, b in zip(r['levels'], r['fci']):
        assert b['ss'] == pytest.approx(b['S']*(b['S']+1), abs=1e-6)
        assert a['E'] == pytest.approx(b['E'], abs=4e-5)
        np.testing.assert_allclose(a['c'], b['c'], atol=3e-3)


def test_hyperfine_projection_and_spin_flip():
    from electrolites import efg_hfc
    high = _h3(scf.UHF, spin=3)
    calc = multicenter_exchange(high, [[0], [1], [2]], [.5]*3, keep_states=True, conv_tol=1e-12)
    a, residual = ea.site_hyperfine(calc, [0, 1, 2])
    lv = ea.spin_levels(calc.fit)
    top = int(np.flatnonzero(lv.S == 1.5)[0])
    direct = np.array([x['A'] for x in efg_hfc.hfc(high, verbose=0)])
    # The quartet is the high-spin determinant up to the fit residual (2M = 3).
    np.testing.assert_allclose(ea.project(lv, a, top), direct, atol=1.01*residual/3+1e-8)
    # Single-determinant form: a_i = A M/(+-S_i).
    one, _ = ea.site_hyperfine(calc, [0, 1, 2], owners=[0, 1, 2], state=1)
    state = calc.states[1]
    ref = efg_hfc.hfc(state, verbose=0)
    for i in range(3):
        sign = calc.fit.signs[1, i]
        np.testing.assert_allclose(one[i, i], ref[i]['A']*.5*state.mol.spin/(.5*sign), atol=1e-9)
    with pytest.raises(ValueError, match='S = 0'):
        ea.project(ea.spin_levels([.5, .5], [[0, -1], [-1, 0]]), np.ones(2), 0)
    flipped, dm0 = spin_flip(high, [1], .5)
    flipped.conv_tol = 1e-12
    e = flipped.kernel(dm0)
    assert abs(calc.fit.energies-e).min() < 1e-9 and high.mol.spin == 3


def test_invalid_input():
    with pytest.raises(ValueError, match='J must'):
        ea.spin_levels([.5, .5], [[0, 1], [2, 0]])
    with pytest.raises(ValueError, match='J must'):
        ea.spin_levels([.5, .5])
    with pytest.raises(ValueError, match='J must'):
        ea.spin_levels([.5, .5], [[0, 1j], [-1j, 0]])
    with pytest.raises(ValueError, match='max_block'):
        ea.spin_levels([2.5]*8, np.zeros((8, 8)))
    mf = _h3(scf.UHF)
    for spin in (1, np.inf, np.nan):
        with pytest.raises(ValueError, match='final_ms'):
            spin_flip(mf, [0], spin)
    with pytest.raises(ValueError, match='nonempty'):
        ea.magnetic_orbitals(mf, [])
    invalid = mf.copy()
    invalid.mo_occ = np.array(mf.mo_occ)
    invalid.mo_occ[0, [0, -1]] = .5
    with pytest.raises(ValueError, match='integer occupations'):
        ea.decompose(invalid, [[0], [1], [2]], [.5]*3)
    invalid = mf.copy()
    invalid.mo_coeff = np.asarray(mf.mo_coeff, dtype=complex)
    with pytest.raises(NotImplementedError, match='real'):
        ea.recompose(invalid, [[0], [1], [2]])
    with pytest.raises(ValueError, match='high-spin'):
        ea.decompose(mf, [[0], [1]], [.5, .5])
    with pytest.raises(ValueError, match='of its population'):
        ea.decompose(mf, [[0], [1], [2]], [.5]*3, min_weight=.9999999)
    calc = multicenter_exchange(mf, [[0], [1], [2]], [.5]*3)
    with pytest.raises(ValueError, match='keep_states'):
        ea.site_hyperfine(calc, [0])


def test_generalized_projection_reproduces_published_tables():
    """Tables 1 to 4 of Shoji et al. (10.1016/j.cplett.2006.10.023).

    Input: printed Ising J and <S_i . S_j>. Output: printed Heisenberg J.
    """
    nickel = (1., 1.), [(-1.002, 4.64, 4.64), (-1.002, 3.38, 3.37), (-1.014, -68.91, -68.44),
                        (-1., 4.51, 4.51), (-1., 5.54, 5.54), (-1.003, -29.29, -29.25),
                        (-1.003, 3.19, 3.19), (-1.003, 4.32, 4.31), (-1.007, -16.35, -16.29),
                        (-1., 4.40, 4.40), (-1.001, 6.27, 6.26), (-1.004, .73, .73)]
    mixed = (2.5, 2.), [(-5.216, -196.74, -192.58), (-5.217, -207.45, -203.04),
                        (-5.090, -132.27, -131.09), (-5.086, -113.36, -112.40)]
    iron = (2., 2.), [(-4.178, 75.01, 73.37), (-4.203, -54.57, -53.22), (-4.069, 113.70, 112.72),
                      (-4.072, -89.28, -88.48), (-4.014, -82.40, -82.26), (-4.024, 50.61, 50.46),
                      (-4.057, 88.76, 88.12), (-4.049, 37.53, 37.30), (-4.020, 149.71, 149.33),
                      (-4.014, -21.30, -21.26), (-4.009, -52.05, -52.00), (-4.021, -23.57, -23.51)]
    for (a, b), rows in (nickel, mixed, iron):
        for anti, ising, want in rows:
            gap = -4*a*b*ising/HARTREE2WAVENUMBER          # E(parallel) - E(antiparallel)
            fit = fit_exchange([a, b], [[1, 1], [1, -1]], [gap, 0.])
            square = a*(a+1)+b*(b+1)+2*np.array([a*b, anti])+.05
            gp = ea.generalized_projection(fit, square)
            assert gp.couplings[0] == pytest.approx(want, abs=.013)
            # Both J columns have two decimals and spin correlations have three.
            # The propagated input interval must intersect the printed J interval.
            bounds = [(ising+dj)*2*a*b/(a*b-anti-ds)
                      for dj, ds in product((-.005, .005), (-.0005, .0005))]
            assert min(bounds) <= want + .005 and max(bounds) >= want - .005
            assert gp.antiparallel[0] == pytest.approx(anti) and gp.polarization == pytest.approx(.05)


def test_generalized_projection_of_a_network():
    mf = _h3(scf.UHF)
    calc = multicenter_exchange(mf, [[0], [1], [2]], [.5]*3, keep_states=True, conv_tol=1e-12)
    gp = ea.generalized_projection(calc)
    np.testing.assert_allclose(gp.fitted, calc.fit.fitted, atol=1e-11)
    np.testing.assert_allclose(gp.fitted+gp.residuals, calc.fit.energies, atol=1e-11)
    assert abs(gp.square_residuals).max() < 1e-12 and abs(gp.polarization) < 1e-9
    # Without core electrons T^2 is the squared overlap of the magnetic orbitals.
    pairs = np.mean([ea.magnetic_orbitals(x, calc.centers).pair_square for x in calc.states[1:]],
                    axis=0)*3/2                             # antiparallel in two of three states
    np.testing.assert_allclose(gp.overlap_square, [pairs[p] for p in gp.pairs], atol=2e-4)
    assert np.all(abs(gp.couplings) < abs(calc.fit.couplings))
    levels = ea.spin_levels(gp)                             # the quartet is the HS energy
    assert levels.total[levels.S == 1.5][0] == pytest.approx(mf.e_tot, abs=1e-10)
    # Two centers: the Yamaguchi formula.
    two = _h3(scf.UHF, 'H 0 0 -1.5; He 0 0 0; H 0 0 1.6', 2)
    calc = multicenter_exchange(two, [[0], [2]], [.5]*2, conv_tol=1e-12)
    e, s2 = calc.fit.energies, calc.spin_square
    want = -HARTREE2WAVENUMBER*(e[0]-e[1])/(s2[0]-s2[1])
    assert ea.generalized_projection(calc).couplings[0] == pytest.approx(want, abs=1e-8)
    with pytest.raises(ValueError, match='per state'):
        ea.generalized_projection(calc.fit, [1.])


def test_hubbard_parameters_reproduce_published_table():
    """Tables S3 (input) and 2 (output, cm^-1) of 10.1021/acs.jctc.2c01022."""
    neutral = {'a': -.01819826, 'b': -.01796489, 'c': -.01820390}
    rows = [('a', -.01893403, 1.745954, -2534, 39589, -162), ('b', -.01870272, 1.745937, -2535, 39532, -163),
            ('b', -.01885803, 1.743968, -2516, 32105, -197), ('a', -.01909133, 1.743978, -2518, 32156, -197),
            ('b', -.01881140, 1.744006, -2393, 30624, -187), ('c', -.01905027, 1.744017, -2394, 30676, -187),
            ('c', -.01887221, 1.746355, -2425, 39947, -147), ('b', -.01863509, 1.746341, -2427, 39906, -148)]
    for flipped, e, s2, t, u, kinetic in rows:
        got = ea.hubbard_parameters(HARTREE2WAVENUMBER*(e-neutral[flipped]), 1.75-s2)
        np.testing.assert_allclose(got, (t, u, kinetic), rtol=0, atol=.51)
    # For the four weak AC relaxations the difference of two 8-place
    # energies is only 18 to 20 units in the last place. Propagate the
    # rounding of both energies and of the six-place spin expectation.
    for flipped, e, t, u in [('a', -.01819844, -28, 19753), ('c', -.01820410, -29, 20850),
                              ('c', -.01820409, -31, 21947), ('a', -.01819846, -31, 21947)]:
        bounds = np.array([ea.hubbard_parameters(HARTREE2WAVENUMBER*(e-neutral[flipped]+de), w)
                           for de, w in product((-1e-8, 1e-8), (1.5e-6, 2.5e-6))])
        assert np.all(bounds[:, :2].min(axis=0) <= np.array([t, u]) + .5)
        assert np.all(bounds[:, :2].max(axis=0) >= np.array([t, u]) - .5)
        assert np.max(np.abs(bounds[:, 2])) < .05
    # Direct exchange and polarization of the same table, through our network fit.
    signs = [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    direct = fit_exchange([.5]*3, signs, [-.01843990, -.01819826, -.01796489, -.01820390])
    frozen = fit_exchange([.5]*3, signs, [-.02255228, -.02230829, -.02206889, -.02231113])
    np.testing.assert_allclose(direct.couplings, [53, 0, 52], atol=.6)
    np.testing.assert_allclose(frozen.couplings-direct.couplings, [1, 0, 1], atol=.6)
    assert ea.hubbard_parameters(0., 0.)[2] == 0
    with pytest.raises(ValueError, match='mainly'):
        ea.hubbard_parameters(-1., .6)


def test_recomposition_against_effective_hamiltonian():
    mf = _h3(atom='H 0 0 0; He 0 0 1.6; H 0 0 3.2; He 0 0 4.75; H 0 0 6.3')
    centers = [[0], [2], [4]]
    r = ea.recompose(mf, centers, conv_tol=1e-12, conv_tol_grad=1e-8)
    d = ea.decompose(mf, centers, [.5]*3, conv_tol=1e-12, conv_tol_grad=1e-8)
    np.testing.assert_allclose(r.direct, d.direct, atol=1e-6)
    np.testing.assert_allclose(r.polarization, d.polarization, atol=1e-4)
    exact = effective_couplings(mf, r.orbitals, r.pairs)-r.direct
    # Neighbours: within 1 % for both. The coupling of the outer pair through the
    # central atom is of higher order and is absent from t^2/U.
    for x in (r.kinetic, r.kinetic_other, d.kinetic):
        np.testing.assert_allclose(x[[0, 2]], exact[[0, 2]], rtol=.012)
    assert exact[1] == pytest.approx(-.9, abs=.1) and r.kinetic[1] > -.3
    assert d.kinetic[1] == pytest.approx(exact[1], abs=.3)
    np.testing.assert_allclose(-r.hopping**2/r.repulsion,
                               np.where(r.mixing > 0, -abs(r.hopping**2/r.repulsion), 0))
    np.testing.assert_allclose(r.J[0, 1], r.sum[0])


def test_relaxed_orbital_against_the_angle_scan():
    # E(theta) of eq 21 is exact for Hartree-Fock: t and U from integrals.
    mf = _h3()
    r = ea.recompose(mf, [[0], [1], [2]], conv_tol=1e-13, conv_tol_grad=1e-9)
    c, n = r.orbitals, mf.mol.nao
    h = c.T @ mf.get_hcore() @ c
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), 3)
    # alpha a and c, beta b: a relaxes into b
    fock = h+g[:, :, 1, 1]+g[:, :, 2, 2]-g[:, 2, 2, :]
    u, t = fock[1, 1]-fock[0, 0], fock[0, 1]
    assert r.repulsion[0, 0] == pytest.approx(u*HARTREE2WAVENUMBER, rel=1e-6)
    assert abs(r.hopping[0, 0]) == pytest.approx(abs(t)*HARTREE2WAVENUMBER, rel=1e-6)
    assert n == 6


def test_follow_stability():
    mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='6-31g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()/2
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel(dm0=np.array([dm, dm]))
    # The unstable direction has another spatial symmetry than the determinant.
    stable, lowest = follow_stability(mf)
    assert lowest > 0 and stable is not mf and stable.e_tot < mf.e_tot-1e-3
    assert stable.spin_square()[0] > .5 and follow_stability(stable)[0] is stable
    calc = multicenter_exchange(_h3(scf.UHF), [[0], [1], [2]], [.5]*3, stability=True)
    assert calc.fit.dof == 0 and calc.hessian_minimum.min() > 0
