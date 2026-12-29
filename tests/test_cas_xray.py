"""CAS/RAS core spectra (electrolites.cas_xray, docs/M4_CAS_XRAY.md)."""
import copy
import json

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, mcscf, mrpt, scf
from pyscf.data import nist

from benchmarks import cas_xray as bench
from electrolites import cas_xray, qdpt, rocis_soc, somf
from electrolites.isc.soc import SpinState, soc_matrix

EV = nist.HARTREE2EV


@pytest.fixture(scope='module')
def ph2():
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962', spin=1, basis='6-31g',
                verbose=0)
    return scf.ROHF(mol).run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def nh2():
    mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617', spin=1, basis='6-31g', verbose=0)
    return scf.ROHF(mol).run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def copper():
    """Cu(2+) 2p6 3d9 in the spherical orbitals of Cu(+)."""
    mol = gto.M(atom='Cu', charge=1, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ion = gto.M(atom='Cu', charge=2, spin=1, basis='def2-svp', verbose=0)
    ref = scf.ROHF(ion)
    ref.mo_coeff, ref.mo_occ, ref.converged = mf.mo_coeff, mf.mo_occ, True
    return ref, mf.make_rdm1()


def full_ci(mf, ncore, ncas, ne, mo):
    """All determinants of the active space, their Hamiltonian and strings."""
    mc = mcscf.CASCI(mf, ncas, ne, ncore=ncore)
    h1, e0 = mc.get_h1eff(mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    s = fci.direct_spin1.FCI()
    n = [fci.cistring.num_strings(ncas, x) for x in ne]
    hop = s.absorb_h1e(h1, h2, ncas, ne, .5)
    eye = np.eye(n[0]*n[1])
    h = np.array([s.contract_2e(hop, x.reshape(n), ncas, ne).ravel() for x in eye])
    ss = np.array([fci.spin_op.contract_ss(x.reshape(n), ncas, ne).ravel() for x in eye])
    return h, ss, n, e0


def holes(ncas, ne, bits):
    a, b = ([bin(x & bits).count('1') for x in fci.cistring.make_strings(range(ncas), k)]
            for k in ne)
    return 2*bin(bits).count('1')-np.add.outer(a, b).ravel()


def reference(mf, m, space, s, ne):
    norb = m.norb
    h, ss, n, e0 = full_ci(mf, m.sizes[0], norb, ne, m.mo)
    count = holes(norb, ne, (1 << m.sizes[1])-1)
    out = []
    groups = {'cvs': [[0], [1]], 'ras': [[0, 1]], 'cas': [range(20)]}[space]
    for g in groups:
        idx = np.flatnonzero(np.isin(count, g))
        w, u = np.linalg.eigh(h[np.ix_(idx, idx)]+3.7*ss[np.ix_(idx, idx)])
        full = np.zeros((len(w), len(h)))
        full[:, idx] = u.T
        s2 = np.einsum('ij,ij->i', full, full @ ss)
        keep = abs(s2-s*(s+1)) < 1e-6
        out += [(e-3.7*s*(s+1)+e0, c.reshape(n), c**2 @ count)
                for e, c in zip(w[keep], full[keep])]
    return sorted((x for x in out if x[2] < 1.5), key=lambda x: x[0])


def order(sec):
    return np.argsort(sec['energy'], kind='stable')


def active_dipole(mf, m):
    return m.active.T @ mf.mol.intor('int1e_r', comp=3) @ m.active


def spin_states(m):
    """The roots as SpinState objects in the order of the mixed basis."""
    return [SpinState(s, c, sec['nelec'], m.norb, float(e))
            for s, sec in m.sectors.items() for c, e in zip(sec['ci'], sec['energy'])]


@pytest.mark.parametrize('space', ['cvs', 'ras', 'cas'])
def test_full_ci_with_occupation_filters(ph2, space):
    m = cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: None, 1.5: None}, space=space)
    r = active_dipole(ph2, m)
    for s, ne in ((1.5, (6, 3)), (.5, (5, 4))):
        sec, ref = m.sectors[s], reference(ph2, m, space, s, ne)
        idx = order(sec)
        assert len(ref) == len(idx)
        assert abs(sec['energy'][idx]-[x[0] for x in ref]).max() < 1e-9
        assert abs(sec['holes'][0][idx]-[x[2] for x in ref]).max() < 1e-7
        # line strengths from the lowest state with PySCF transition densities
        res = cas_xray.couple(m, soc_scale=0.)
        if s == .5:
            tdm = [fci.direct_spin1.trans_rdm1(ref[0][1], x[1], m.norb, ne) for x in ref]
            want = [np.sum(np.einsum('xpq,qp->x', r, d)**2) for d in tdm[1:]]
            rows = [i for i, (_, spin, ms) in enumerate(res['labels']) if spin == ms == .5]
            u = res['vectors'][rows]
            d = np.linalg.norm(u @ res['dipoles'] @ u.conj().T, axis=0)**2
            assert abs(d[idx[0], idx[1:]]-want).max() < 1e-7
    if space == 'cas':
        assert max(x['cas_residual'].max() for x in m.sectors.values()) < 1e-10


def test_state_interaction_against_qdpt_and_explicit_spin_components(ph2):
    m = cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: (3, 8), 1.5: (1, 5)}, space='ras')
    r = cas_xray.couple(m, density='all')
    st = spin_states(m)
    ref = qdpt.state_interaction(st, r['z_active'])
    assert abs(r['soc']-ref.soc).max() < 1e-11
    assert abs(r['total_energies']-ref.energies).max() < 1e-10
    ref.mol, ref.active, ref.core = ph2.mol, m.active, m.mo[:, :m.sizes[0]]
    # compare in the common spin-free basis
    v, w = r['vectors'], ref.vectors
    assert abs(v @ r['dipoles'] @ v.conj().T-w @ ref.dipole(r['origin']) @ w.conj().T).max() < 1e-10
    # every M component by explicit lowering
    labels = np.array(r['labels'])[:, 0].astype(int)
    for i, j in ((0, 1), (0, 9), (7, 12)):
        block = r['soc'][np.ix_(labels == i, labels == j)]
        assert abs(block*nist.HARTREE2WAVENUMBER-soc_matrix(st[i], st[j], r['z_active'])).max() < 1e-6
    # the state-averaged density, one block per spin
    dm = 2*ref.core @ ref.core.T
    for spin, n in ((1.5, 6), (.5, 11)):
        for x in (x for x in st if x.s == spin):
            d = fci.direct_spin1.make_rdm1(x.highest, m.norb, x.nelec)
            dm = dm+m.active @ d @ m.active.T/(2*n)
    z = m.active.T @ somf.somf_integrals(ph2.mol, dm) @ m.active
    assert abs(z-r['z_active']).max() < 1e-10


def test_absorption_sum_rule(ph2):
    """The strength to all core-hole states follows from the initial density."""
    m = cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: None, 1.5: None})
    o, nc = active_dipole(ph2, m)[:, :3, 3:], 3
    st = spin_states(m)

    def strengths(r):
        """Strength to core-hole levels and sum_cvw r_cv r_cw (2 delta - gamma)_vw."""
        p, gamma, v = r['populations'], np.zeros((m.norb, m.norb)), r['vectors']
        for a, (i, s, ms) in enumerate(r['labels']):
            for b, (j, t, mt) in enumerate(r['labels']):
                rho = np.sum(p*v[a, :len(p)].conj()*v[b, :len(p)])
                if s == t and ms == mt and abs(rho) > 1e-14:
                    gamma += (rho*fci.direct_spin1.trans_rdm1(
                        st[i].highest, st[j].highest, m.norb, st[i].nelec)).real
        core = r['core_hole'][r['final']] > .5
        got = np.sum((abs(r['dipole'])**2).sum(axis=1)[core]*p[r['initial'][core]])
        return got, np.einsum('xcv,xcw,vw->', o, o, 2*np.eye(m.norb-nc)-gamma[nc:, nc:])

    free = strengths(cas_xray.couple(m, soc_scale=0.))
    assert free[0] > 1e-4 and abs(free[0]-free[1]) < 1e-12
    # Core-valence SOC adds a small admixture of core holes to the initial state.
    mixed = strengths(cas_xray.couple(m, temperature=300.))
    assert 0 < abs(mixed[0]/mixed[1]-1) < 3e-3


def edge(r):
    """Strength-weighted L2 and L3 line strengths |D|^2 per initial level."""
    s = (abs(r['dipole'])**2).sum(axis=1)*r['populations'][r['initial']]
    f = r['final']
    core = r['core_hole'][f] > .5
    return (s*r['l2_hole'][f])[core].sum(), (s*r['l3_hole'][f])[core].sum()


def test_one_hole_ion_analytic_ratios(copper):
    """2p6 3d9 -> 2p5 3d10: S(3/2-1/2) : S(3/2-3/2) : S(5/2-3/2) = 5 : 1 : 9."""
    mf, dm = copper
    m = cas_xray.states(mf, (2, 3, 4), range(9, 14), 9, {.5: None})
    assert m.core_level['levels'] == ('L2', 'L3') and len(m.sectors[.5]['energy']) == 8
    r = cas_xray.couple(m, density=dm, temperature=0.)
    # the j=5/2 hole is lowest and cannot reach 2p1/2
    l2, l3 = edge(r)
    assert len(r['populations']) == 10 and (r['populations'] > 0).sum() == 6
    assert l2 < 1e-12*l3
    r32 = cas_xray.couple(m, density=dm, initial=10, temperature=1e9)
    s = (abs(r32['dipole'])**2).sum(axis=1).reshape(10, -1)
    upper = r32['l2_hole'][10:] > .5
    s32, s52 = s[6:].sum(axis=0), s[:6].sum(axis=0)
    ratio = np.array([s32[upper].sum(), s32[~upper].sum(), s52[~upper].sum()])
    assert abs(ratio/ratio[1]-[5., 1., 9.]).max() < 1e-7
    assert abs((s32[~upper].sum()+s52.sum())/s32[upper].sum()-2) < 1e-7
    # splittings from the one-electron operator, 3/2 zeta(2p) and 5/2 zeta(3d)
    z = m.active.T @ somf.somf_integrals(mf.mol, dm) @ m.active
    for sl, lines, n in ((slice(0, 3), r['energies'][10:], 2), (slice(3, 8), r['energies'][:10], 6)):
        x = z[:, sl, sl]
        spin = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
        w = np.linalg.eigvalsh(sum(np.kron(a, 1j*b) for a, b in zip(spin, x)))
        assert abs((lines[-1]-lines[0])-(w[-1]-w[0])) < 1e-9
    free = cas_xray.couple(m, density=dm, soc_scale=0.)
    l2, l3 = edge(free)
    assert abs(l3/l2-2) < 1e-10
    lines = rocis_soc.group_lines(r, tol_ev=1e-5)
    assert abs(lines['f_length'].sum()-r['f_length'].sum()) < 1e-12


def test_phases_and_degenerate_rotations(copper):
    mf, dm = copper
    m = cas_xray.states(mf, (2, 3, 4), range(9, 14), 9, {.5: None})
    rot = copy.deepcopy(m)
    rng = np.random.default_rng(3)
    sec = rot.sectors[.5]
    for a, b in ((0, 5), (5, 8)):
        assert np.ptp(sec['energy'][a:b]) < 1e-9
        sec['ci'][a:b] = np.linalg.qr(rng.normal(size=(b-a, b-a)))[0] @ sec['ci'][a:b]
    x, y = (cas_xray.couple(k, density=dm, temperature=300.) for k in (m, rot))
    grid = np.linspace(-1., 1., 41)*20+(x['energies'][-1]-x['energies'][0])*EV
    a, b = (cas_xray.spectrum(k, grid) for k in (x, y))
    assert abs(a-b).max() < 1e-9*a.max()
    # the j=5/2 levels are populated, the j=3/2 levels are final states
    x, y = (cas_xray.couple(k, density=dm, temperature=300., initial=6) for k in (m, rot))
    a, b = (cas_xray.rixs(k, grid, np.linspace(-1., 3., 21), fwhm_ev=.3, elastic=True)
            for k in (x, y))
    for key in ('total', 'direct'):
        assert abs(a[key]-b[key]).max() < 1e-8*a['total'].max()
    assert a['core_widths']['level_widths_ev'] == {'L2': 1.04, 'L3': .61}


def test_rixs_uses_the_absorption_states(nh2):
    m = cas_xray.states(nh2, 0, (2, 3, 4, 5), 5, {.5: None, 1.5: None})
    r = cas_xray.couple(m, temperature=0.)
    n = len(r['populations'])
    lines = {}
    for e, f, j in zip(r['energy_ev'], r['f_length'], r['final']):
        if r['core_hole'][j] > .5:
            lines[round(e, 4)] = lines.get(round(e, 4), 0.)+f
    peak = max(lines, key=lines.get)
    fwhm = .2
    loss = np.linspace(-1., 40., 9)
    x = np.array([peak-.05, peak, peak+.05])
    out = cas_xray.rixs(r, x, loss, gamma_ev=.1, fwhm_ev=fwhm, elastic=True)
    v = out['intermediate']
    assert np.array_equal(v, np.flatnonzero(r['core_hole'] > .5))
    assert v[0] >= n
    # explicit sum over paths with the dipoles of the absorption spectrum
    e, d = r['energies'], r['dipoles']
    want = np.zeros((len(x), len(loss)))
    for i in range(n):
        for f in out['final']:
            for k, w in enumerate(x/EV):
                amp = np.einsum('xv,yv,v->xy', d[:, f, v], d[:, v, i], 1/(e[v]-e[i]-w-.05j/EV))
                prof = fwhm/EV/((e[f]-e[i]-loss/EV)**2+(fwhm/2/EV)**2)
                want[k] += (r['populations'][i]*np.sum(abs(amp)**2)*prof
                            * w*np.maximum(w-loss/EV, 0)**3*nist.ALPHA**4*8*np.pi/9)
    assert abs(out['total']-want).max() < 1e-10*want.max()
    assert out['total'][1].max() > out['total'][[0, 2]].max()


def test_emission_from_core_ionized_states(nh2):
    m = cas_xray.states(nh2, 0, (1, 2, 3, 4, 5), 7, {0.: None, 1.: None}, ionized=True)
    assert m.sizes == (0, 1, 0, 5)
    r = cas_xray.couple(m, soc_scale=0., density='scf')
    x = cas_xray.emission(r)
    # PySCF transition densities, weights 2S+1 for each spin-free pair
    o, want, total = active_dipole(nh2, m), {}, 0
    for s, sec in m.sectors.items():
        core, val = (np.flatnonzero(sec['kind'] == k) for k in ('core', 'valence'))
        total += (2*s+1)*len(core)
        shape = [fci.cistring.num_strings(m.norb, k) for k in sec['nelec']]
        for i in core:
            for j in val:
                g = fci.direct_spin1.trans_rdm1(sec['ci'][j].reshape(shape),
                                                sec['ci'][i].reshape(shape), m.norb, sec['nelec'])
                gap = sec['energy'][i]-sec['energy'][j]
                want[i, j, s] = (2*s+1)*2/3*gap*np.sum(np.einsum('xpq,qp->x', o, g)**2)
                assert gap > 0
    assert abs(x['f_length'].sum()-sum(want.values())/total) < 1e-9
    grid = np.linspace(370., 430., 200)
    y = cas_xray.spectrum(x, grid, fwhm_ev=1.)
    ref = np.zeros(len(grid))
    sigma = 1/np.sqrt(8*np.log(2))
    for (i, j, s), f in want.items():
        de = (m.sectors[s]['energy'][i]-m.sectors[s]['energy'][j])*EV
        ref += f/total*np.exp(-.5*((grid-de)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    assert abs(y-ref).max() < 1e-8
    # reversal: emission and absorption strengths of one pair are equal
    hot = cas_xray.emission(r, np.eye(len(x['levels']))[0])
    v = hot['levels'][0]
    low = cas_xray.couple(m, soc_scale=0., density='scf')
    pair = (low['initial'] == 0) & (low['final'] == v)
    assert abs(low['f_unweighted'][pair]-hot['f_unweighted'][
        (hot['initial'] == v) & (hot['final'] == 0)]) < 1e-12
    cold = cas_xray.emission(r, 'thermal', temperature=1.)
    assert cold['populations'][0] > 1/len(cold['populations'])


def test_orientation_and_origin(nh2):
    q = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    q *= np.linalg.det(q)
    mol = nh2.mol.copy()
    mol.set_geom_(nh2.mol.atom_coords() @ q.T, unit='Bohr')
    turned = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-8)
    maps, spectra = [], []
    for mf, origin in ((scf.ROHF(nh2.mol).run(conv_tol=1e-13, conv_tol_grad=1e-8), 'charge'),
                       (turned, (1., 2., 3.))):
        m = cas_xray.states(mf, 0, (2, 3, 4, 5), 5, {.5: None, 1.5: None})
        r = cas_xray.couple(m, temperature=300., origin=origin)
        x = np.linspace(398., 412., 15)
        spectra.append(cas_xray.spectrum(r, x))
        maps.append(cas_xray.rixs(r, x, np.linspace(0, 20, 11), gamma_ev=.2, fwhm_ev=.4)['total'])
    assert spectra[0].max() > 1e-4 and maps[0].max() > 0
    assert abs(spectra[0]-spectra[1]).max() < 1e-6*spectra[0].max()
    assert abs(maps[0]-maps[1]).max() < 1e-6*maps[0].max()


def test_second_core_shell(ph2):
    """1s2p RIXS space: the 1s hole decays to states with a 2p hole."""
    full = cas_xray.states(ph2, 0, (7, 8, 9), 3, {.5: None}, donor=(2, 3, 4), space='ras')
    split = cas_xray.states(ph2, 0, (7, 8, 9), 3, {.5: None}, donor=(2, 3, 4))
    for m in (full, split):
        sec = m.sectors[.5]
        assert set(sec['kind']) == {'valence', 'core', 'donor'}
        assert m.core_level['levels'] == ('K',)
    kinds = [np.sort(m.sectors[.5]['kind']) for m in (full, split)]
    assert np.array_equal(*kinds)
    # the coupling between hole classes left out by 'cvs' is small, not zero
    diff = [m.sectors[.5]['energy'][m.sectors[.5]['kind'] == 'donor'][0] for m in (full, split)]
    assert 1e-9 < abs(diff[0]-diff[1]) < 1e-3
    r = cas_xray.couple(split)
    e = r['energies']
    donor = np.array([k == 'donor' for k in r['kind']])[[i for i, _, _ in r['labels']]]
    hole2p = (abs(r['vectors'])**2)[donor].sum(axis=0)
    np.testing.assert_allclose(r['donor_hole'], hole2p, atol=1e-12)
    out = cas_xray.rixs(r, [(e[r['core_hole'] > .5]-e[0]).min()*EV], [130., 135.], fwhm_ev=1.)
    assert np.any(hole2p[out['final']] > .99) and out['total'].max() > 0
    # the strongest emission of the lowest 1s hole fills it from 2p
    x = cas_xray.emission(r, np.eye(int((r['core_hole'] > .5).sum()))[0])
    assert hole2p[x['final'][x['f_length'].argmax()]] > .9


def test_davidson_and_root_selection(ph2):
    m = cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: None})
    few = cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: (3, 6)}, dense_limit=1)
    a, b = m.sectors[.5], few.sectors[.5]
    for kind, n in (('valence', 3), ('core', 6)):
        assert abs(a['energy'][a['kind'] == kind][:n]-b['energy'][b['kind'] == kind]).max() < 1e-8
    x = cas_xray.couple(few, density='scf')
    y = cas_xray.couple(cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: (3, 6)}),
                        density='scf')
    assert abs(x['energies']-y['energies']).max() < 1e-8
    assert abs(x['f_length'].sum()-y['f_length'].sum()) < 1e-6
    with pytest.raises(ValueError, match='dense_limit'):
        cas_xray.states(ph2, (2, 3, 4), (7, 8, 9), 3, {.5: None}, dense_limit=1)


def common_space_nevpt2(mc, mo, ci, e):
    # The default of PySCF mixes the 1s orbital of occupation 2 with the inactive ones.
    mc.mo_coeff, mc.ci, mc.e_tot = mo, ci, e
    pt = mrpt.NEVPT(mc)
    pt.mo_coeff, pt.ci, pt.mo_energy = mc.canonicalize(mo, ci, cas_natorb=False, verbose=0)
    pt.canonicalized = True
    return pt.kernel()


def test_nevpt2_shifts(nh2):
    m = cas_xray.states(nh2, 0, (2, 3, 4), 5, {.5: (2, 1)}, space='cas', pt2='sc-nevpt2')
    sec = m.sectors[.5]
    assert sec['cas_residual'].max() < 1e-10
    mc = mcscf.CASCI(nh2, 4, (4, 3), ncore=1)
    fci.addons.fix_spin_(mc.fcisolver, ss=.75)
    mc.fcisolver.nroots = 2
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel(m.mo)
    for root in range(2):
        single = mcscf.CASCI(nh2, 4, (4, 3), ncore=1)
        single.fcisolver = fci.direct_spin1.FCI()
        e = common_space_nevpt2(single, m.mo, mc.ci[root], mc.e_tot[root])
        assert abs(mc.e_tot[root]-sec['ci_energy'][root]) < 1e-9
        assert abs(e-sec['shift'][root]) < 1e-7
    assert abs(sec['energy']-sec['ci_energy']-sec['shift']).max() < 1e-12
    r = cas_xray.couple(m, soc_scale=0.)
    assert abs(r['total_energies'][0]-sec['energy'].min()) < 1e-9
    assert np.all(sec['shift'] < 0)


@pytest.mark.parametrize('change,match', [
    (dict(core=(2, 3, 7)), 'overlap'), (dict(core=()), 'core'), (dict(nelec=2), 'inactive'),
    (dict(nelec=6), 'room'), (dict(roots={1.: None}), 'impossible'), (dict(roots={}), 'roots'),
    (dict(space='x'), 'space'), (dict(roots={.5: (1, 500)}), 'exist'),
    (dict(roots={.5: -1}), 'counts'), (dict(pt2='mp2'), 'pt2'), (dict(backend='x'), 'backend')])
def test_invalid_input(ph2, change, match):
    kw = dict(core=(2, 3, 4), valence=(7, 8, 9), nelec=3, roots={.5: None})
    with pytest.raises(ValueError, match=match):
        cas_xray.states(ph2, **{**kw, **change})


def test_split_multiplets_are_rejected(copper):
    with pytest.raises(ValueError, match='use 5'):
        cas_xray.states(copper[0], (2, 3, 4), range(9, 14), 9, {.5: (3, 3)})
    m = cas_xray.states(copper[0], (2, 3, 4), range(9, 14), 9, {.5: None})
    with pytest.raises(ValueError, match='split'):
        cas_xray.couple(m, density='scf', initial=3)
    with pytest.raises(ValueError, match='populations'):
        cas_xray.emission(cas_xray.couple(m, density='scf'), 'hot')


@pytest.fixture(scope='module')
def orca():
    return json.loads(bench.DATA.read_text())


def test_orca_l_edge_and_rixs_paths(orca):
    ref = orca['ti']
    out = bench.compare('ti', dict(ref, xas=dict(ref['xas'])))
    assert out['xas: largest root energy difference / Eh'] < 3e-9
    assert out['xas: largest SOC level difference / cm-1 (exact)'] < .01
    assert out['xas: largest line strength difference'] < 2e-8
    assert out['rixs: strength per path of levels, largest difference / largest '
               '(level_strength)'] < 1e-6
    ours, theirs = out['rixs: imaginary part of the Gram matrices (here, ORCA)']
    assert ours < 1e-10 < .1 < theirs


def test_orca_nevpt2_shifts_of_valence_and_core_hole_states(orca):
    ref = orca['nh2']
    sec = bench.manifold(ref, 'nh2', space='cas', pt2='sc-nevpt2', count=(3, 3)).sectors[.5]
    e, total = np.array(ref['pt2']['states'])[:, 1], np.array(ref['pt2']['pt2'])
    pick = [abs(e-x).argmin() for x in sec['ci_energy']]
    assert abs(e[pick]-sec['ci_energy']).max() < 1e-9
    assert abs((total-e)[pick]-sec['shift']).max() < 1e-7
