"""AC0 and NEVPTS (docs/M4_AC0.md) against determinant vectors, the slope of
the full adiabatic connection, MP2, invariances and ORCA 7 numbers."""
import numpy as np
import pytest
from pyscf import fci, gto, mcscf, mp, scf

from benchmarks.ac0 import compare, load
from electrolites import ac0
from electrolites.mrpt2_ref import Reference

WATER = 'O 0 0 0; H .05 .76 .60; H 0 -.81 .56'
METHODS = ('AC0', 'NEVPTS')


def casscf(atom, n, nelec, spin=0, basis='6-31g', weights=None, df=False,
           **kw):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0, **kw)
    mf = (scf.ROHF if spin else scf.RHF)(mol)
    if df:
        mf = mf.density_fit()
    mf.run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, n, nelec)
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    if weights:
        mc = mc.state_average_(weights)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-11, 1e-6, 300
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    assert mc.converged
    return mc


@pytest.fixture(scope='module')
def water():
    return casscf(WATER, 4, 4)


@pytest.fixture(scope='module')
def triplet():
    """Two electrons in three orbitals: occupations 1, 1, 0."""
    return casscf('C 0 0 0; H 0 .99 .4; H 0 -.99 .4', 3, 2, spin=2)


def determinant_energy(mc, ci, method, negative, single=None):
    """The energy expression from vectors in the space of all determinants:
    no contraction formula, no density matrix beyond the first.  single:
    only the terms with the active excitation of that energy."""
    ref = Reference(mc.mol, mc.mo_coeff, ci, mc.ncore, mc.ncas, mc.nelecas)
    sp, c0 = ref.full_space(), ref.c0
    nc, na, norb = ref.ncore, ref.ncas, ref.norb
    hc = sp.apply_2e(ref.h1, ref.eri, c0)
    e_act = ref.h0_dyall(c0)[1]
    spaces = {'c': range(nc), 'a': range(nc, nc + na),
              'v': range(nc + na, norb)}

    def h0(v):
        return ref.h0_dyall(v)[0] + e_act * v

    def solve(a, s):
        e, u = np.linalg.eigh(s)
        x = u[:, e > 1e-8] / np.sqrt(e[e > 1e-8])
        w, y = np.linalg.eigh(x.T @ (a + a.T) @ x / 2)
        return w, x @ y

    def flat(v):
        return v.reshape(len(v), -1)
    ops, omega, act = [], [], []
    for x, y in ('vc', 'ac', 'va'):
        pq = [(p, q) for p in spaces[x] for q in spaces[y]]
        v = np.array([sp.apply(p, q, c0) for p, q in pq])
        w, z = solve(flat(v) @ flat(ref.h0_dyall(v)[0]).T, flat(v) @ flat(v).T)
        for k in range(len(w)):
            m = np.zeros((norb, norb))
            for (p, q), c in zip(pq, z[:, k]):
                m[p, q] = c
            ops.append(m)
        omega.extend(w)
        act.extend([False] * len(w))
    pq = [(p, q) for p in spaces['a'] for q in spaces['a']]
    v = np.array([sp.apply(p, q, c0) for p, q in pq])
    if method == 'NEVPTS':
        o = flat(v) @ c0.ravel()
        v0 = v - o[:, None, None] * c0
        w, z = solve(flat(v0) @ flat(ref.h0_dyall(v0)[0]).T,
                     flat(v0) @ flat(v0).T)
        zs = z.reshape(na, na, -1)
    else:
        # <[E_tu, [H0, E_vw]]> from E_ut|0>, H0 E_vw|0>
        d = v.reshape(na, na, *c0.shape)
        hd = h0(v).reshape(d.shape)
        h0c = h0(c0)
        ec = np.array([[sp.apply(p, q, h0c) for q in spaces['a']]
                       for p in spaces['a']])
        dm = ref.dm1[nc:nc + na, nc:nc + na]
        n, u = np.linalg.eigh(-dm)
        n = -n
        ldc = np.einsum('utIJ,vwIJ->tuvw', d, hd) \
            - np.einsum('utIJ,vwIJ->tuvw', d, ec) \
            - np.einsum('wvIJ,tuIJ->tuvw', ec, d) \
            + np.einsum('wvIJ,tuIJ->tuvw', d, hd)
        ldc = np.einsum('pqrs,pi,qj,rk,sl->ijkl', ldc, u, u, u, u)
        w, zs = ac0.erpa_modes(ldc, n)
        zs = np.einsum('pi,ijm,qj->pqm', u, zs, u)
    for k in range(len(w)):
        if negative == 'drop' and w[k] <= 0:
            continue
        m = np.zeros((norb, norb))
        m[nc:nc + na, nc:nc + na] = zs[..., k]
        if method == 'NEVPTS':
            m -= np.eye(norb) * np.vdot(c0, sp.apply_1e(m, c0)) / sum(sp.nelec)
        ops.append(m)
        omega.append(w[k])
        act.append(True)
    act = np.array(act)
    v = np.array([sp.apply_1e(m, c0) for m in ops])
    vt = np.array([sp.apply_1e(m.T, c0) for m in ops])
    hv = sp.apply_2e(ref.h1, ref.eri, v)
    x = np.array([sp.apply_1e(m, hc) for m in ops])
    xt = np.array([sp.apply_1e(m.T, hc) for m in ops])
    v, vt, hv, x, xt = map(flat, (v, vt, hv, x, xt))
    e = np.array([[sp.apply(q, p, c0) for q in range(norb)]
                  for p in range(norb)]).reshape(norb, norb, -1)
    t = np.einsum('pqI,mI->pqm', e, v)               # <E_pq O_m>
    if method == 'AC0':
        t -= np.einsum('qpI,mI->pqm', e, vt)
        q = -(vt @ hv.T - vt @ x.T - (xt @ v.T).T + (vt @ hv.T).T)
        q = (q + q.T) / 2
    else:
        q = xt @ v.T                                 # <H O_m O_n>
        q = np.where(act[:, None], q.T, q)           # O_act acts first
    g = ref.eri.copy()
    a = slice(nc, nc + na)
    g[a, a, a, a] = 0
    gt = np.einsum('pqm,pqrs,rsn->mn', t, g, t, optimize=True)
    gt[np.ix_(act, act)] = 0
    omega = np.array(omega)
    pairs = -.5 * gt * q / (omega[:, None] + omega) * ~np.outer(act, act)
    if single is not None:
        k = act & (abs(omega - single) < 1e-7)
        assert k.any()
        return (pairs[k].sum() + pairs[:, k].sum()) / k.sum()
    return pairs.sum()


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('case', ['singlet', 'triplet', 'casci', 'excited'])
def test_determinant_vectors(method, case):
    spin = 2 if case == 'triplet' else 0
    mol = gto.M(atom='B 0 0 0; H .1 .2 1.25', basis='6-31g', spin=spin,
                verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-12)
    if case in ('casci', 'excited'):
        mc = mcscf.CASCI(mf, 3, 4)
        mc.fix_spin_(ss=0)
        mc.fcisolver.nroots = 3
    else:
        mc = mcscf.CASSCF(mf, 3, 4)
        mo = mc.set(conv_tol=1e-10, max_cycle_macro=200).run().mo_coeff
        # the CI vector of the final orbitals, to machine precision
        mc = mcscf.CASCI(mf, 3, 4).set(mo_coeff=mo)
    mc.fcisolver.conv_tol = 1e-14
    mc.kernel()
    root = 1 if case == 'excited' else 0
    ci = mc.ci[root] if isinstance(mc.ci, list) else mc.ci
    for negative in ('drop', 'keep'):
        r = ac0.analyze(mc, method, root=root, negative=negative)
        ref = determinant_energy(mc, ci, method, negative)
        assert abs(r['correlation'] - ref) < 1e-11
    if case == 'casci':
        assert r['brillouin'] > 1e-3
    if case == 'excited' and method == 'NEVPTS':
        assert r['active_excitations'].min() < 0


def test_slope_of_adiabatic_connection(water, triplet):
    for mc, kw in ((water, {}), (water, {'nfrozen': 1}), (triplet, {})):
        e = ac0.analyze(mc, **kw)['correlation']
        ac = ac0.adiabatic_connection(mc, npoints=2, **kw)
        assert abs(e - ac['linearized']) < 1e-9
        assert abs(e - ac['linearized_wide']) < 1e-8


def test_full_connection_quadrature(water):
    a, b = (ac0.adiabatic_connection(water, npoints=k)['correlation']
            for k in (4, 7))
    assert abs(a - b) < 1e-5
    assert abs(a - ac0.analyze(water)['correlation']) > 1e-3


@pytest.mark.parametrize('method', METHODS)
def test_single_determinant_is_mp2(method):
    mf = scf.RHF(gto.M(atom=WATER, basis='6-31g', verbose=0)).run(
        conv_tol=1e-13)
    ref = mp.MP2(mf).run().e_corr
    frozen = mp.MP2(mf, frozen=1).run().e_corr
    # one doubly occupied active orbital, one empty one, or none
    for ncas, nel in ((1, 2), (1, 0)):
        mc = mcscf.CASCI(mf, ncas, nel).run()
        assert abs(ac0.analyze(mc, method)['correlation'] - ref) < 1e-9
        assert abs(ac0.analyze(mc, method, nfrozen=1)['correlation']
                   - frozen) < 1e-9


def test_integer_occupations(triplet):
    """Occupations 1, 1, 0 and 2, 1, 1: singular metrics."""
    r = ac0.analyze(triplet)
    assert np.allclose(r['occupations'], [1, 1, 0], atol=1e-8)
    assert len(r['active_excitations']) == 2
    n = ac0.analyze(triplet, 'NEVPTS')
    assert abs(r['correlation'] - n['correlation']) < 1e-7
    for th in (1e-8, 1e-4):
        for null in ('drop', 'limit'):
            x = ac0.analyze(triplet, occ_thresh=th, metric_thresh=th,
                            null=null)
            assert abs(x['correlation'] - r['correlation']) < 1e-9
    holes = casscf(WATER, 3, 4, spin=2)
    h = ac0.analyze(holes)
    assert np.allclose(h['occupations'], [2, 1, 1], atol=1e-8)
    assert abs(h['correlation'] - ac0.adiabatic_connection(
        holes, npoints=1)['linearized']) < 1e-9
    # no active excitation at all: V0_ia must stay
    two = casscf(WATER, 2, 2, spin=2)
    t = ac0.analyze(two)
    assert len(t['active_excitations']) == 0
    assert t['components']['it,ua'] < -5e-3


def test_degenerate_occupations():
    """H3+: the e' pair couples to a1' -> e'.  Lifting the symmetry a little
    must not switch the treatment of the pair."""
    # The AC0 energy itself is not stationary in the CASSCF orbitals.
    # Use two-step CASSCF to reconverge the CI after each orbital change.
    # The default AH and CI linear-dependence cutoffs can suppress updates
    # before a 1e-8 orbital gradient is reached at this degeneracy.
    e = []
    for shift in (0, 1e-6, 1e-5):
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {.9 + shift}; H 0 .7794228634059948 .45',
                    basis='6-31g**', charge=1, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        mc = mcscf.CASSCF(mf, 3, 2)
        mc.conv_tol, mc.conv_tol_grad = 1e-13, 1e-8
        mc.ah_start_tol, mc.ah_conv_tol, mc.ah_lindep = 1e-9, 1e-13, 1e-24
        mc.fcisolver.conv_tol, mc.fcisolver.lindep = 1e-14, 1e-24
        mc.fcisolver.conv_tol_residual = 1e-11
        mc.mc2step()
        assert mc.converged
        r = ac0.analyze(mc)
        assert r['equal_occupations'] == 1
        e.append(r['correlation'])
    assert abs(e[1] - e[0]) < 1e-8 and abs(e[2] - e[0]) < 1e-7
    # the other limit depends on the orientation of the pair
    lim = ac0.analyze(mc, null='limit')['correlation']
    assert 1e-6 < abs(lim - e[2]) < 1e-4


@pytest.mark.parametrize('method', METHODS)
def test_orbital_rotations(water, method):
    ref = ac0.analyze(water, method)['components']
    rng = np.random.default_rng(3)
    mo = water.mo_coeff.copy()
    nc, nocc = water.ncore, water.ncore + water.ncas
    ci = water.ci
    for a, b in ((0, nc), (nc, nocc), (nocc, mo.shape[1])):
        u = np.linalg.qr(rng.normal(size=(b - a, b - a)))[0]
        mo[:, a:b] = mo[:, a:b] @ u
        if a == nc:
            ci = fci.addons.transform_ci_for_orbital_rotation(
                ci, water.ncas, water.nelecas, u)
    new = mcscf.CASCI(water._scf, water.ncas, water.nelecas)
    new.mo_coeff, new.ci, new.e_tot = mo, ci, water.e_tot
    new.converged = True
    got = ac0.analyze(new, method)['components']
    assert max(abs(got[k] - ref[k]) for k in ref) < 1e-10


def test_spin_projection(triplet):
    """M_S = 1 and M_S = 0 components of one triplet."""
    mc = mcscf.CASCI(triplet._scf, 3, (1, 1))
    mc.fix_spin_(ss=2)
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel(triplet.mo_coeff)
    for m in METHODS:
        assert abs(ac0.analyze(mc, m)['correlation']
                   - ac0.analyze(triplet, m)['correlation']) < 1e-8


@pytest.mark.parametrize('second', [.9, .75])
def test_size_consistency(second):
    """Two H2 far apart, also with equal occupations in both."""
    def atoms(r, x):
        return f'H {x} 0 0; H {x} 0 {r};'

    def run(atom, n):
        mol = gto.M(atom=atom, basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-13)
        mc = mcscf.CASSCF(mf, n, n)
        mc.conv_tol, mc.max_cycle_macro = 1e-12, 200
        mc.fcisolver.conv_tol = 1e-14
        mc.kernel()
        return mc
    parts = [run(atoms(r, 0), 2) for r in (.75, second)]
    pair = run(atoms(.75, 0) + atoms(second, 1000), 4)
    for m in METHODS:
        e = sum(ac0.analyze(x, m)['correlation'] for x in parts)
        assert abs(ac0.analyze(pair, m)['correlation'] - e) < 1e-7


def test_state_average_and_negative_excitations():
    mc = casscf('C 0 0 0; H 0 .99 .4; H 0 -.99 .4', 3, 2, spin=2,
                weights=[.5, .5])
    s = ac0.spectrum(mc)
    low, high = s['states']
    assert s['excitation'][1] == pytest.approx(high['total'] - low['total'])
    assert low['brillouin'] > 1e-4
    assert len(low['omitted_excitations']) == 0
    # the second root has the first one below it
    assert np.allclose(high['omitted_excitations'],
                       -(mc.e_states[1] - mc.e_states[0]), atol=1e-7)
    keep = ac0.analyze(mc, root=1, negative='keep')
    slope = ac0.adiabatic_connection(mc, npoints=1, root=1)['linearized']
    assert abs(keep['correlation'] - slope) < 1e-8
    assert abs(high['correlation'] - slope) > 1e-3


@pytest.fixture(scope='module')
def ethylene():
    """Ground and pi-pi* singlets, two electrons in two orbitals."""
    mol = gto.M(atom='C 0 0 .668; C 0 0 -.668; H 0 .923 1.238;'
                'H 0 -.923 1.238; H 0 .923 -1.238; H 0 -.923 -1.238',
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 2, 2)
    mc.fix_spin_(ss=0)
    mc.fcisolver.nroots = 3
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel()
    return mc


@pytest.mark.parametrize('spin', [0, 2])
def test_ac0d_determinant_vectors(spin):
    mol = gto.M(atom='B 0 0 0; H .1 .2 1.25', basis='6-31g', spin=spin,
                verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 4 if spin else 3, 4)
    mc.fix_spin_(ss=spin)
    mc.fcisolver.nroots = 4
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    states = ac0.spectrum(mc, 'AC0D')['states']
    assert states[0]['transitions'] == []
    used = 0
    for root, x in enumerate(states):
        ref = determinant_energy(mc, mc.ci[root], 'AC0', 'drop')
        for t in x['transitions']:
            if t['excitation'] is None:
                continue
            one = determinant_energy(mc, mc.ci[t['root']], 'AC0', 'drop',
                                     t['excitation'])
            assert abs(one - t['correlation']) < 1e-11
            ref += one
            used += 1
        assert abs(x['correlation'] - ref) < 1e-11
        assert x['total'] == pytest.approx(x['reference']
                                           + sum(x['classes'].values()))
    assert used >= 3


def test_ac0d_two_electrons(ethylene):
    """The extended RPA is exact for a two-electron ground state: the
    transition is the CI one."""
    for assign in ('order', 'overlap'):
        s = ac0.spectrum(ethylene, 'AC0D', assign=assign)
        t, = s['states'][1]['transitions']
        assert abs(t['excitation'] - t['reference_excitation']) < 1e-7
        assert abs(t['weight'] - 1) < 1e-7
        assert t['correlation'] < -1e-3
    # g -> g double excitation: no one-electron transition from the ground
    # state, hence no term from it
    t = s['states'][2]['transitions'][0]
    assert t['excitation'] is None and t['correlation'] == 0


def test_ac0d_assignment():
    """Water in C2v: the active excitation taken for a root must have the
    symmetry of the CI transition, without any symmetry input."""
    def run(symmetry):
        mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587',
                    basis='6-31g', symmetry=symmetry, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        mc = mcscf.CASCI(mf, 5, 6)
        mc.fcisolver = fci.direct_spin1.FCI(mol)     # roots of any symmetry
        mc.fix_spin_(ss=0)
        mc.fcisolver.nroots = 5
        mc.fcisolver.conv_tol = 1e-12
        mc.kernel()
        return mc
    mc = run(True)
    orb = mc.mo_coeff.orbsym[mc.ncore:mc.ncore + mc.ncas]
    irrep = [fci.addons.guess_wfnsym(c, mc.ncas, mc.nelecas, orb)
             for c in mc.ci]
    assert len(set(irrep)) > 2
    s = ac0._Setup(mc, 0, 0, None, None, None)
    ac = ac0.ActiveSpace(s.fock_core['aa'], s.gact, s.d1, s.d2)
    nat = orb[np.argmax(abs(s.rot), axis=0)]
    pairs = [np.unravel_index(np.argmax(abs(ac.z[..., m])), (5, 5))
             for m in range(len(ac.w))]
    sym = np.array([nat[t] ^ nat[u] for t, u in pairs])
    seen = {}
    states = ac0.spectrum(mc, 'AC0D')['states']
    for root in range(1, 5):
        t = states[root]['transitions'][0]
        k = irrep[root] ^ irrep[0]
        expected = np.sort(ac.w[sym == k])[seen.get(k, 0)]
        seen[k] = seen.get(k, 0) + 1
        assert abs(t['excitation'] - expected) < 1e-8
    plain = ac0.spectrum(run(False), 'AC0D')['states']
    for a, b in zip(states, plain):
        assert abs(a['correlation'] - b['correlation']) < 1e-8


def test_ac0d_separable(ethylene):
    """A distant closed shell adds its own AC0 energy only."""
    mol = gto.M(atom=ethylene.mol.atom + '; He 0 200 0', basis='6-31g',
                verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 2, 2)
    mc.fix_spin_(ss=0)
    mc.fcisolver.nroots = 3
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel()
    he = mp.MP2(scf.RHF(gto.M(atom='He', basis='6-31g', verbose=0)).run(
        conv_tol=1e-12)).run().e_corr
    for root in (0, 1):
        a = ac0.analyze(mc, 'AC0D', root=root)['correlation']
        b = ac0.analyze(ethylene, 'AC0D', root=root)['correlation']
        assert abs(a - b - he) < 1e-7


def test_unstable_active_excitations():
    """omega^2 = -1/4 is left out and counted, or refused."""
    ap, am = np.diag([1., -.5]), np.diag([1., .5])
    w, x, y = ac0._solve_erpa(ap, am, 'drop')
    assert np.allclose(w, [1]) and x.shape == y.shape == (2, 1)
    with pytest.raises(ValueError, match='imaginary'):
        ac0._solve_erpa(ap, am)


def test_density_fitting(water):
    mc = casscf(WATER, 4, 4, df=True)
    for m in METHODS:
        fit = ac0.analyze(mc, m)
        assert fit['density_fit']
        exact = ac0.analyze(water, m)['correlation']
        assert abs(fit['correlation'] - exact) < 2e-3
        other = ac0.analyze(mc, m, auxbasis='weigend')
        assert abs(other['correlation'] - fit['correlation']) > 1e-7
        # a nearly complete fitting basis closes the gap
        big = gto.expand_etbs([(k, 14, .06, 2.) for k in range(4)])
        r = ac0.analyze(water, m, density_fit=True,
                        auxbasis={'O': big, 'H': big})
        assert abs(r['correlation'] - exact) < 2e-5


def test_orca_numbers():
    data = load()
    for name in ('h2o_cas44', 'h2o_triplet_cas44', 'ch2_triplet_cas32',
                 'h2o_hf_orbitals', 'ch2_two_roots'):
        for row in compare(data['cases'][name]):
            assert row['max_difference'] < 2e-8, (name, row)


def test_rejected_input(water):
    with pytest.raises(ValueError, match='method'):
        ac0.analyze(water, 'AC1')
    with pytest.raises(ValueError, match='one state'):
        ac0.analyze(water, root=1)
    with pytest.raises(ValueError, match='nfrozen'):
        ac0.analyze(water, nfrozen=9)
    with pytest.raises(ValueError, match='negative'):
        ac0.analyze(water, negative='flip')
    with pytest.raises(ValueError, match='AC0D'):
        ac0.analyze(water, 'AC0D', negative='keep')
    with pytest.raises(ValueError, match='assign'):
        ac0.analyze(water, 'AC0D', assign='guess')
    with pytest.raises(ValueError, match='run the CASCI'):
        ac0.analyze(mcscf.CASCI(water._scf, 2, 2))
    with pytest.raises(TypeError):
        ac0.analyze(water._scf)
    with pytest.raises(ValueError, match='dense reference'):
        ac0.adiabatic_connection(water, max_orbitals=5)


def test_gpu_matches_cpu(water, ethylene):
    pytest.importorskip('cupy')
    import cupy
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for m in METHODS:
        for kw in ({}, {'density_fit': True, 'auxbasis': 'def2-tzvp-ri'}):
            a = ac0.analyze(water, m, backend='cpu', **kw)['components']
            b = ac0.analyze(water, m, backend='gpu', **kw)['components']
            assert max(abs(a[k] - b[k]) for k in a) < 1e-9
    for kw in ({}, {'density_fit': True, 'auxbasis': 'def2-tzvp-ri'}):
        a, b = (ac0.analyze(ethylene, 'AC0D', root=1, backend=k, **kw)
                for k in ('cpu', 'gpu'))
        assert len(b['transitions']) == 1
        assert abs(a['correlation'] - b['correlation']) < 1e-9
