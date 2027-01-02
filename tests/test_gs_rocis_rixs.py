"""RIXS from ROCIS on reference CSFs against many-electron operators in Fock space."""
from functools import lru_cache
from itertools import combinations
import json

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.data.nist import ALPHA, HARTREE2EV
from scipy.sparse import csr_matrix

from benchmarks.gs_rocis_rixs import DATA, compare
from electrolites import csf_rohf, gs_rocis, gs_rocis_rixs, rocis_convergence, rocis_rixs, somf

CH2 = 'C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35'
CH = 'C 0 0 0; H 0 .3 1.1'
SIH2 = 'Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05'
ROT = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
ROT *= np.linalg.det(ROT)
POL = np.array([[1., 0., -1j], [0., 1j, 1.]])/np.sqrt(2)
WIDTHS = dict(gamma_ev=.4, fwhm_ev=.3)
MAPS = ('total', 'direct', 'interference')


def peak(x):
    return float(abs(np.asarray(x)).max())


@lru_cache(maxsize=None)
def solve(atom, spin, csf, rotated=False, basis='sto-3g'):
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    if rotated:
        mol = mol.set_geom_(mol.atom_coords() @ ROT.T, unit='Bohr', inplace=False)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not csf:
        return mf, ('', mf.mo_coeff)
    return mf, csf_rohf.scf(mf, csf, conv_tol_grad=1.e-8)


# Reference, RIXS window, S+1 and S-1 requested.
CASES = {'ch2': ((CH2, 2, '+-'), (0, 0, 1, 4, 3, 6), True, False),
         'ch': ((CH, 3, '++-'), (0, 0, 1, 4, 2, 5), True, False),
         'chm': ((CH, 3, '+-+'), (0, 0, 2, 4, 2, 5), True, False),
         'ch2t': ((CH2, 2, '++'), (0, 0, 1, 4, 3, 6), True, True),
         'ch2c': ((CH2, 0, ''), (0, 0, 1, 3, 4, 6), True, False),
         'sih2': ((SIH2, 2, '+-'), (2, 4, 7, 8, 7, 9), True, False)}


class Fock:
    """Operators of all determinants of N electrons in the spin orbitals of a window."""

    def __init__(self, n, electrons):
        self.n = n
        self.dets = [sum(1 << k for k in x) for x in combinations(range(2*n), electrons)]
        self.index = {d: i for i, d in enumerate(self.dets)}

    def hop(self, p, q):
        """a†_p a_q for spin orbitals, alpha first."""
        i, j, x = [], [], []
        for col, d in enumerate(self.dets):
            if d >> q & 1:
                mid = d ^ 1 << q
                if not mid >> p & 1:
                    sign = (d & (1 << q)-1).bit_count()+(mid & (1 << p)-1).bit_count()
                    i.append(self.index[mid | 1 << p])
                    j.append(col)
                    x.append((-1.)**sign)
        return csr_matrix((x, (i, j)), shape=(len(self.dets),)*2)

    def one(self, op):
        return sum(x*self.hop(p, q) for (p, q), x in np.ndenumerate(op) if abs(x) > 1.e-14)


def operators(mf, ref, active):
    """H, SOC per unit scale, S_-, S^2, dipoles and core spinors of the window."""
    csf, c = ref if isinstance(ref, tuple) else (ref['csf'], ref['mo_coeff'])
    mol = mf.mol
    nc = (mol.nelectron-len(csf))//2
    frozen = c[:, [k for k in range(nc) if k not in active]]
    dm = 2*frozen @ frozen.T
    a = c[:, active]
    n = len(active)
    h = a.T @ (mf.get_hcore()+mf.get_veff(mol, np.array([dm, dm])*.5)[0]) @ a
    eri = mol.intor('int2e')
    eri = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, a, a, a, a, optimize=True)
    fock = Fock(n, mol.nelectron-2*frozen.shape[1])
    one = np.eye(2)
    e = [[fock.one(np.kron(one, np.outer(x, y))) for y in np.eye(n)] for x in np.eye(n)]
    ham = sum((h[p, q]-.5*np.trace(eri[p, :, :, q]))*e[p][q] for p in range(n) for q in range(n))
    for p in range(n):
        for q in range(n):
            ham = ham+.5*e[p][q] @ sum(eri[p, q, r, s]*e[r][s] for r in range(n) for s in range(n))
    open_ = c[:, nc:nc+len(csf)]
    z = a.T @ somf.somf_integrals(mol, 2*c[:, :nc] @ c[:, :nc].T+open_ @ open_.T, 'exact') @ a
    sigma = .5*np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    soc = fock.one(sum(np.kron(s, 1j*x) for s, x in zip(sigma, z)))
    down = fock.one(np.kron([[0, 0], [1, 0]], np.eye(n)))
    sz = fock.one(np.kron(sigma[2].real, np.eye(n)))
    s2 = down @ down.T+sz @ sz+sz
    dip = [-fock.one(np.kron(one, a.T @ x @ a)) for x in mol.intor_symmetric('int1e_r', comp=3)]
    return fock, ham, soc, down, sz, s2, dip, z


def spaces(fock, down, sz, mf, ref, win, kind, changes):
    """Orthonormal states of every M from the published CSFs and explicit spin lowering."""
    out = []
    for change in changes:
        m = gs_rocis.matrices(mf, ref, orbwin=win, space=kind, spin_change=change)
        x = np.zeros((len(fock.dets), m['dimension']))
        x[[fock.index[d] for d in m['determinants']]] = m['transform']
        s = (m['multiplicity']-1)/2
        assert peak(sz @ x-s*x) < 1.e-12
        for k in range(m['multiplicity']):
            out.append(x)
            x = down @ x/np.sqrt(max((s+s-k)*(k+1), 1))
    return np.hstack(out)


def complete(fock, s2, active, occ, win, spins):
    """All determinants with at most one hole and one external electron, filtered by spin."""
    n = fock.n
    closed = [k for k in range(n) if occ[active[k]] == 2]
    virtual = [k for k in range(n) if occ[active[k]] == 0]

    def count(d, k):
        return (d >> k & 1)+(d >> (k+n) & 1)
    keep = [i for i, d in enumerate(fock.dets)
            if sum(count(d, k) for k in closed) >= 2*len(closed)-1
            and sum(count(d, k) for k in virtual) <= 1]
    w, u = np.linalg.eigh(s2[keep][:, keep].toarray())
    pick = np.any([abs(w-s*(s+1)) < 1.e-8 for s in spins], axis=0)
    x = np.zeros((len(fock.dets), pick.sum()))
    x[keep] = u[:, pick]
    return x


def scatter(e, d, core, n, temperature, x, y, pol, elastic, gamma, width):
    """Sum over every path, one initial, final and intermediate level at a time."""
    kt = nist.BOLTZMANN*temperature/nist.HARTREE2J
    p = np.exp(-(e[:n]-e[0])/kt)
    p /= p.sum()
    mid = np.flatnonzero(core > .5)
    gamma = np.broadcast_to(gamma, len(mid))
    out = np.zeros((len(x), len(y)))
    for i in range(n):
        for f in range(0 if elastic else n, len(e)):
            if core[f] > .5:
                continue
            tensor = sum((np.outer(d[:, f, v], d[:, v, i])[None]
                          / (e[v]-e[i]-x/HARTREE2EV-.5j*g/HARTREE2EV)[:, None, None])
                         for v, g in zip(mid, gamma))
            if pol is not None:
                tensor = (pol[1].conj() @ tensor @ pol[0])[:, None, None]
            line = (width/HARTREE2EV)/((e[f]-e[i]-y/HARTREE2EV)**2+(.5*width/HARTREE2EV)**2)
            out += p[i]*np.outer((abs(tensor)**2).sum(axis=(1, 2)), line)
    scale = ALPHA**4/HARTREE2EV**4*x[:, None]*np.maximum(x[:, None]-y, 0.)**3
    return out*scale*(8*np.pi/9 if pol is None else 1.)


@lru_cache(maxsize=None)
def fock_space(name):
    args, win, *_ = CASES[name]
    mf, ref = solve(*args)
    active = gs_rocis.matrices(mf, ref, orbwin=win)['active']
    return (mf, ref, win, active, *operators(mf, ref, active))


def grids(r):
    """Resonances, points between them, and losses over the whole valence range."""
    v = np.unique(np.round((r['energies'][r['intermediate']]-r['energies'][0])*HARTREE2EV, 2))
    f = (r['energies'][r['inelastic']]-r['energies'][0])*HARTREE2EV
    x = v[np.linspace(0, len(v)-1, 6).astype(int)]
    return np.sort(np.r_[x, x[0]+.3]), np.linspace(-.5, f.max()+1., 40)


@pytest.mark.parametrize('name,kind,scale', [
    ('ch2', 'published', 0.), ('ch2', 'published', 20.), ('ch2', 'complete', 20.),
    ('ch', 'published', 0.), ('ch', 'published', 20.), ('ch', 'complete', 0.),
    ('ch', 'complete', 20.), ('chm', 'couplings', 20.), ('ch2t', 'published', 20.),
    ('ch2c', 'published', 20.), ('sih2', 'published', 1.), ('sih2', 'complete', 1.)])
def test_fock_space(name, kind, scale):
    """Spectrum from H+SOC and dipoles of determinants, without any ROCIS matrix element."""
    mf, ref, win, active, fock, ham, soc, down, sz, s2, dip, z = fock_space(name)
    _, _, higher, lower = CASES[name]
    changes = (0, *(1,)*higher, *(-1,)*lower)
    count = {k: gs_rocis.matrices(mf, ref, orbwin=win, space=kind, spin_change=k)['dimension']
             for k in changes}
    r = gs_rocis_rixs.analyze(mf, ref, win, higher=count[1], lower=count.get(-1, 0), space=kind,
                              soc_scale=scale, temperature=300., complete_multiplets=True)
    csf = ref[0] if isinstance(ref, tuple) else ref['csf']
    spin = .5*(csf.count('+')-csf.count('-'))
    if kind == 'complete':
        b = complete(fock, s2, active, r['mo_occ'], win, [spin+k for k in changes])
    else:
        b = spaces(fock, down, sz, mf, ref, win, kind, changes)
    assert b.shape[1] == len(r['energies']) and peak(b.T @ b-np.eye(b.shape[1])) < 1.e-11
    e, u = np.linalg.eigh(b.T @ (ham+scale*soc) @ b)
    assert peak(e-e[0]-r['energies']+r['energies'][0]) < 1.e-9
    u = b @ u
    d = np.array([u.conj().T @ (x @ u) for x in dip])
    ncore = win[1]-win[0]+1
    n = len(active)
    number = np.zeros((2*n, 2*n), dtype=complex)
    for k in (*range(ncore), *range(n, n+ncore)):
        number[k, k] = 1.
    core = 2*ncore-np.einsum('ij,ij->j', u.conj(), fock.one(number) @ u).real
    assert peak(core-r['core_hole']) < 1.e-7
    x, y = grids(r)
    m = len(r['populations'])
    for pol, elastic in ((None, False), (None, True), (POL, True)):
        got = gs_rocis_rixs.spectrum(r, x, y, polarization=pol, elastic=elastic, **WIDTHS)
        want = scatter(e, d, core, m, 300., x, y, pol, elastic, .4, .3)
        assert want.max() > 1.e-9
        assert peak(got['total']-want) < 1.e-7*want.max()
    if name == 'sih2':
        # The j=1/2 holes from the lower spinors of the one-electron core operator.
        sigma = .5*np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
        w, q = np.linalg.eigh(sum(np.kron(s, 1j*t[:3, :3]) for s, t in zip(sigma, z)))
        rows = np.r_[:3, n:n+3]
        number[:] = 0.
        number[np.ix_(rows, rows)] = q[:, :2] @ q[:, :2].conj().T
        holes = 2-np.einsum('ij,ij->j', u.conj(), fock.one(number) @ u).real
        mid = np.flatnonzero(core > .5)
        gamma = .9*holes[mid]+.3*(core-holes)[mid]
        groups = np.r_[0, 1+np.flatnonzero(np.diff(e[mid]) > 1.e-9)]
        size = np.diff(np.r_[groups, len(mid)])
        gamma = np.repeat(np.add.reduceat(gamma, groups)/size, size)
        levels = {'L2': .9, 'L3': .3}
        assert peak(gs_rocis_rixs.core_widths(r, levels)['gamma_ev']-gamma) < 1.e-6
        got = gs_rocis_rixs.spectrum(r, x, y, gamma_ev=levels, fwhm_ev=.3)
        want = scatter(e, d, core, m, 300., x, y, None, False, gamma, .3)
        assert peak(got['total']-want) < 1.e-6*want.max()


@pytest.mark.parametrize('args,win', [
    ((CH2, 2, '++'), (0, 0, 1, 4, 3, 6)), ((SIH2, 2, '++'), (2, 4, 5, 8, 7, 10))])
@pytest.mark.parametrize('soc', [0., 1.])
def test_high_spin_limit(args, win, soc):
    mf, ref = solve(*args)
    kw = dict(higher=6, lower=6, soc_scale=soc, complete_multiplets=True)
    if win[0]:
        kw.update(initial=4, temperature=1.e4)      # a singlet is close to the triplet
    old = rocis_rixs.analyze(mf, win, **kw)
    new = gs_rocis_rixs.analyze(mf, ref, win, **kw)
    assert set(old)-set(new) <= {'mo_energy', 'orbital_residual'}
    for key in ('energies', 'core_hole', 'level_holes', 'populations'):
        assert peak(old[key]-new[key]) < 1.e-7
    for key in ('intermediate', 'inelastic', 'mo_occ'):
        np.testing.assert_array_equal(old[key], new[key])
    assert old['core_level'] == new['core_level']
    x, y = grids(old)
    opts = dict(fwhm_ev=.3, elastic=True, gamma_ev=.4 if win[0] == 0 else {'L2': .9, 'L3': .3})
    for more in (dict(), dict(polarization=POL), *([dict(mix_widths=True)] if win[0] else [])):
        a, b = (gs_rocis_rixs.spectrum(r, x, y, **opts, **more) for r in (old, new))
        for key in MAPS:
            assert peak(a[key]-b[key]) < 1.e-5*a['total'].max()


@pytest.mark.parametrize('name,kind', [('ch2', 'published'), ('ch', 'published'),
                                       ('ch', 'complete')])
def test_rotation_signs_and_degenerate_levels(name, kind):
    args, win, *_ = CASES[name]
    mf, ref = solve(*args)
    kw = dict(higher=8, soc_scale=20., complete_multiplets=True, space=kind)
    a = gs_rocis_rixs.analyze(mf, ref, win, **kw)
    x, y = grids(a)
    opts = dict(elastic=True, **WIDTHS)
    want = gs_rocis_rixs.spectrum(a, x, y, **opts)
    turned = gs_rocis_rixs.analyze(*solve(*args, rotated=True), win, **kw)
    got = gs_rocis_rixs.spectrum(turned, x, y, **opts)
    assert peak(got['total']-want['total']) < 1.e-5*want['total'].max()
    # A fixed geometry turns with the molecule, and the average over
    # the nine Cartesian pairs is the orientation average.
    p = [gs_rocis_rixs.spectrum(r, x, y, polarization=q, **opts)['total']
         for r, q in ((a, POL), (turned, POL @ ROT.T))]
    # The published space of linear CH is not symmetric about the axis. Its
    # tensor then turns with the arbitrary choice of the two pi orbitals.
    if (name, kind) != ('ch', 'published'):
        assert peak(p[0]-p[1]) < 1.e-5*p[0].max()
    pairs = sum(gs_rocis_rixs.spectrum(a, x, y, polarization=(i, j), **opts)['total']
                for i in np.eye(3) for j in np.eye(3))
    assert peak(8*np.pi/9*pairs-want['total']) < 1.e-12*want['total'].max()
    rng = np.random.default_rng(1)
    signs = rng.choice([-1., 1.], ref['mo_coeff'].shape[1])
    b = gs_rocis_rixs.analyze(mf, (ref['csf'], ref['mo_coeff']*signs), win, **kw)
    # Random unitary in every degenerate group and random phases elsewhere.
    e, u = a['energies'], np.zeros((len(a['energies']),)*2, dtype=complex)
    edges = np.r_[0, 1+np.flatnonzero(np.diff(e) > 1.e-9), len(e)]
    assert name == 'ch2' or max(np.diff(edges)) > 1
    for i, j in zip(edges[:-1], edges[1:]):
        u[i:j, i:j] = np.linalg.qr(rng.normal(size=(j-i, j-i, 2)) @ [1, 1j])[0]
    c = dict(a, dipoles=u.conj().T @ a['dipoles'] @ u, vectors=a['vectors'] @ u)
    for r in (b, c):
        got = gs_rocis_rixs.spectrum(r, x, y, **opts)
        for key in MAPS:
            assert peak(got[key]-want[key]) < 1.e-8*want['total'].max()


def test_zero_coupling_and_spin_forbidden():
    """Without SOC the S+1 roots are dark. With SOC they appear quadratically."""
    args, win, *_ = CASES['ch2']
    mf, ref = solve(*args)
    alone = gs_rocis_rixs.analyze(mf, ref, win)
    x, y = grids(alone)
    base = gs_rocis_rixs.spectrum(alone, x, y, elastic=True, **WIDTHS)['total']
    runs = [gs_rocis_rixs.analyze(mf, ref, win, higher=28, soc_scale=s, complete_multiplets=True)
            for s in (0., 1.e-4, 1., 2.)]
    for r in runs[:2]:
        got = gs_rocis_rixs.spectrum(r, x, y, elastic=True, **WIDTHS)['total']
        assert peak(got-base) < 1.e-6*base.max()
    area = []
    for r in runs:
        spin = np.array([s for _, s, _ in r['labels']])
        triplet = (abs(r['vectors'][spin == 1])**2).sum(axis=0) > .5
        assert triplet[r['intermediate']].any() and triplet[r['inelastic']].any()
        f = r['inelastic'][triplet[r['inelastic']]]
        part = dict(r, inelastic=f)
        area.append(gs_rocis_rixs.spectrum(part, x, y, **WIDTHS)['total'].sum())
    assert area[0] < 1.e-25 < area[2]
    assert area[3]/area[2] == pytest.approx(4., rel=2.e-2)


def test_populations():
    """A thermal set of two spins is the weighted sum of separate initial states."""
    mf, ref = solve(CH2, 2, '+-')
    win = (0, 0, 1, 4, 3, 6)
    kw = dict(space='complete', higher=12, complete_multiplets=True, soc_scale=1.)
    r = gs_rocis_rixs.analyze(mf, ref, win, **kw)
    assert r['root_energy'].min() < 0 and len(r['populations']) == 3     # triplet below
    r = gs_rocis_rixs.analyze(mf, ref, win, initial=4, temperature=4.e4, **kw)
    assert 0 < r['populations'][3] < r['populations'][0]
    x, y = grids(r)
    total = gs_rocis_rixs.spectrum(r, x, y, elastic=True, **WIDTHS)['total']
    parts = sum(q*gs_rocis_rixs.spectrum(dict(r, populations=np.eye(4)[i]), x, y, elastic=True,
                                         **WIDTHS)['total']
                for i, q in enumerate(r['populations']))
    assert peak(total-parts) < 1.e-12*total.max()


def test_joint_space():
    """The joint CSFs are the union of the two windows, with the same matrix elements."""
    mf, ref = solve(CH, 3, '++-')
    joint = gs_rocis.matrices(mf, ref, orbwin=(0, 0, 1, 4, 2, 5))
    core = gs_rocis.matrices(mf, ref, orbwin=(0, 0, 2, 5))
    valence = gs_rocis.matrices(mf, ref, orbwin=(1, 4, 2, 5))
    assert joint['dimension'] == core['dimension']+valence['dimension']-1
    hole = np.array([0 in k[1::2] for k in joint['labels']])
    for pick, part in ((hole, core), (~hole, valence)):
        own = np.array([pick is not hole or 0 in k[1::2] for k in part['labels']])
        assert peak(joint['hamiltonian'][np.ix_(pick, pick)]
                    - part['hamiltonian'][np.ix_(own, own)]) < 1.e-10
    assert peak(joint['hamiltonian'][np.ix_(hole, ~hole)]) > 1.e-3
    # A contiguous pair of windows is one window.
    one = gs_rocis.matrices(mf, ref, orbwin=(0, 4, 2, 5))
    assert peak(joint['hamiltonian']-one['hamiltonian']) < 1.e-12
    # Open-to-open transfers of spin S are final states of the complete space only.
    full = gs_rocis.matrices(mf, ref, orbwin=(0, 0, 1, 4, 2, 5), space='complete')
    assert 'ss' in {k[0] for k in full['labels']} and 'ss' not in {k[0] for k in joint['labels']}


@pytest.mark.parametrize('name,ratio', [('ch2', 4.3), ('ch', 22.), ('sih2', 24.)])
def test_omitted_final_states(name, ratio):
    """Emission of the lowest bright core state into open-to-open transfers, which the
    published space does not contain, over the emission into its inelastic states."""
    mf, ref, win, _, fock, *_, dip, _ = fock_space(name)
    r = gs_rocis_rixs.analyze(mf, ref, win)
    m = len(r['populations'])
    full = gs_rocis.matrices(mf, ref, orbwin=win, space='complete')
    rows = [fock.index[d] for d in full['determinants']]
    small = gs_rocis.matrices(mf, ref, orbwin=win)
    states = np.zeros((len(fock.dets), small['dimension']))
    states[[fock.index[d] for d in small['determinants']]] = (
        small['transform'] @ r['sectors'][0]['coeff'].T)
    valence = np.zeros((len(fock.dets), full['dimension']))
    valence[rows] = full['transform']
    valence = valence[:, [not set(range(win[0], win[1]+1)) & set(k[1::2])
                          for k in full['labels']]]
    u, s, _ = np.linalg.svd(valence-states @ (states.T @ valence), full_matrices=False)
    outside = u[:, s > .5]
    assert outside.shape[1] == (16 if name == 'ch' else 2)
    middle, final = (states[:, np.unique(r[k]//m)] for k in ('intermediate', 'inelastic'))
    absorb = sum((states[:, 0] @ (x @ middle))**2 for x in dip)
    v = middle[:, np.flatnonzero(absorb > .5*absorb.max())[0]]
    kept, lost = (sum(((a.T @ (x @ v))**2).sum() for x in dip) for a in (final, outside))
    assert lost/kept == pytest.approx(ratio, rel=.02)


def test_root_scan():
    args, win, *_ = CASES['ch']
    mf, ref = solve(*args)
    kw = dict(soc_scale=20., complete_multiplets=True)
    r = gs_rocis_rixs.analyze(mf, ref, win, higher=12, **kw)
    n = r['sectors'][0]['retained_roots']
    x, y = grids(r)
    scan = rocis_convergence.rixs(r, [(n-4, 6, 0)], x, y, **WIDTHS)['points'][0]
    sep = gs_rocis_rixs.analyze(mf, ref, win, scan['retained'][0], higher=scan['retained'][1], **kw)
    want = gs_rocis_rixs.spectrum(sep, x, y, **WIDTHS)['total']
    assert peak(scan['total']-want) < 1.e-8*want.max()
    with pytest.raises(ValueError, match='parent'):
        rocis_convergence.rixs_windows(r, [win], x, y, **WIDTHS)


STORED = json.loads(DATA.read_text())


@pytest.mark.parametrize('name', ['ch2_isia', 'ch2_hi', 'si_hi', 'si_isia'])
def test_orca(name):
    """Levels agree after the offset of the S+1 block. Dipoles of this driver differ."""
    row = compare(name, STORED)
    last = row.get('shifted', row['ours'])
    assert row['roots'] < 1.e-8 and row['same_partition'] and row['free_file_peak'] == 0.
    assert last['levels'] < (3.e-5 if name == 'si_hi' else 2.e-8)
    assert row['free'] < .016 and last['direct'] < .023
    if name == 'si_hi':
        assert row['offset'] > .04 and row['ours']['direct'] > 1.


def test_orca_high_spin_driver():
    """All products agree with the original driver except for a phase of each level V."""
    row = compare('sit_hs', STORED)
    assert row['ours']['direct_soc_effect'] > .3
    assert row['ours']['levels'] < 1.e-8 and row['ours']['direct'] < 1.e-6
    assert row['products']['norm'] < 1.e-5 and row['products']['direction'] < 1.e-9
    assert row['products']['phase_over_v'] > 1. and row['products']['after_division'] < 1.e-5
    assert row['ours']['total'] > .02


def test_invalid():
    mf, ref = solve(CH2, 2, '+-')
    win = (0, 0, 1, 4, 3, 6)
    for bad in (None, (0, 0, 3, 6), (0, 1, 1, 4, 3, 6), (3, 3, 4, 4, 3, 6), (0, 0, 1, 5, 3, 6)):
        with pytest.raises(ValueError):
            gs_rocis_rixs.analyze(mf, ref, bad)
    for kw in (dict(resolve_core=True), dict(core_shell=(1, 0)), dict(nroots=2), dict(lower=1)):
        with pytest.raises(ValueError):
            gs_rocis_rixs.analyze(mf, ref, win, **kw)
    with pytest.raises(ValueError, match='SOMOs'):
        gs_rocis_rixs.analyze(mf, ref, (0, 0, 1, 2, 3, 6), space='complete')
    with pytest.raises(ValueError, match='width'):
        r = gs_rocis_rixs.analyze(mf, ref, win)
        gs_rocis_rixs.spectrum(r, [280.], [1.], fwhm_ev=.3)          # C K has no tabulated width
