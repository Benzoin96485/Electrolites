"""Contracted S-1 ROCIS with open-shell donors: spin projection, FCI, SOC and RIXS."""
from functools import lru_cache
import json

import numpy as np
import pytest
from pyscf import ao2mo, dft, fci, gto, mcscf, scf

from benchmarks.rocis_lower_open import ORCA, ROKS, orca_compare, roks_compare, roks_mf
from benchmarks.rocis_orca import DATA
from electrolites import rocis, rocis_convergence, rocis_rixs, rocis_soc
from electrolites._rocis_space import space

LOWER = dict(spin_change=-1, lower_space='contracted')
CH2 = 'C 0 0 0; H 0 .96 .56; H .1 -.96 .56'
H = ['H 0 0 0', 'H .1 0 1.1', 'H 0 1.3 .2', 'H 1.2 .1 0', 'H -.8 -.9 .4', 'H .3 -.2 -1.2',
     'H -1.1 1. -.9']


@lru_cache(None)
def _mf(atom, spin, basis='sto-3g', charge=0):
    mol = gto.M(atom=atom, spin=spin, charge=charge, basis=basis, verbose=0)
    return scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=300)


def _chain(d, s, v):
    """Hydrogens with arbitrary orthonormal orbitals: no SCF is needed for matrices."""
    n = d+s+v
    mol = gto.M(atom='; '.join(H[:n]), spin=s, charge=n-(2*d+s), basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol)
    q = np.linalg.qr(np.random.default_rng(7*n+s).normal(size=(n, n)))[0]
    w, u = np.linalg.eigh(mol.intor('int1e_ovlp'))
    mf.mo_coeff = (u/np.sqrt(w)) @ u.T @ q
    mf.mo_occ = np.r_[[2.]*d, [1.]*s, [0.]*v]
    mf.converged = True
    return mf


def _fci(mf):
    """Spin-projected flips a+_{p beta} a_{q alpha} |ref> and H on them."""
    n = len(mf.mo_occ)
    d, s = int((mf.mo_occ == 2).sum()), int((mf.mo_occ == 1).sum())
    c = mf.mo_coeff
    h = c.T @ mf.get_hcore() @ c
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
    ne = d+s-1, d+1
    ref = np.zeros((fci.cistring.num_strings(n, d+s), fci.cistring.num_strings(n, d)))
    ref[0, 0] = 1.
    vecs, labels = [], []
    for q in range(d+s):
        hole = fci.addons.des_a(ref, n, (d+s, d), q)
        for p in range(d, n):
            v = fci.addons.cre_b(hole, n, (d+s-1, d), p)
            for spin in (s/2, s/2+1):
                v = fci.spin_op.contract_ss(v, n, ne)-spin*(spin+1)*v
            vecs.append(v.ravel())
            labels.append((q, p))
    dm = np.array([np.diag((mf.mo_occ > 0)*1.), np.diag((mf.mo_occ == 2)*1.)])
    total = dm.sum(axis=0)
    e0 = np.sum(h*total)+.5*(np.einsum('pqrs,pq,rs', g, total, total)
                             - np.einsum('pqrs,xps,xrq', g, dm, dm))
    eff = fci.direct_spin1.absorb_h1e(h, g, n, ne, .5)
    shape = fci.cistring.num_strings(n, ne[0]), fci.cistring.num_strings(n, ne[1])

    def apply(v):
        return fci.direct_spin1.contract_2e(eff, v.reshape(shape), n, ne).ravel()-e0*v

    return np.array(vecs).T, labels, apply, shape


@pytest.mark.parametrize('d,s,v', [(0, 2, 1), (1, 2, 2), (2, 2, 1), (0, 3, 2), (1, 3, 2),
                                   (2, 3, 1), (1, 4, 1), (1, 5, 1), (0, 4, 0), (2, 4, 0)])
def test_projected_fci(d, s, v):
    mf = _chain(d, s, v)
    n = d+s+v
    vecs, _, apply, shape = _fci(mf)
    u, w, _ = np.linalg.svd(vecs, full_matrices=False)
    assert (w > 1.e-8*w[0]).sum() == (d+s)*(s+v)-1  # the total spin lowering drops out
    r = rocis.matrices(mf, orbwin=(0, n-v-1, d, n-1), stationarity_tol=1.e6, **LOWER)
    assert r['dimension'] == (d+s)*(s+v)-1 and r['multiplicity'] == s-1
    rows = [shape[1]*fci.cistring.str2addr(n, d+s-1, m % (1 << n))
            + fci.cistring.str2addr(n, d+1, m >> n) for m in r['determinants']]
    q = np.zeros((len(vecs), r['dimension']))
    q[rows] = r['transform']
    np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1.e-12)
    u = u[:, w > 1.e-8*w[0]]
    np.testing.assert_allclose(np.linalg.svd(u.T @ q)[1], 1., atol=1.e-11)  # one span
    exact = q.T @ np.array([apply(x) for x in q.T]).T
    np.testing.assert_allclose(r['hamiltonian'], exact, atol=1.e-11)


@pytest.mark.parametrize('name', ['b', 'be', 'beh', 'ch2', 'lih', 'n', 'nh'])
def test_open_window(name):
    """Open donors and acceptors alone give every S-1 state of CAS(s, s)."""
    import re
    rows = json.loads(DATA.read_text())
    row = rows[f'limitsset/{name}-open-gs']
    charge, mult, atom = re.search(r'\* xyz (-?\d+) (\d+)\n(.*?)\n\*', row['input'], re.S).groups()
    window = tuple(map(int, re.search(r'OrbWin = (\S+)', row['input'])[1].split(',')))
    mf = _mf(atom, int(mult)-1, charge=int(charge))
    s = int(mult)-1
    e = np.linalg.eigvalsh(rocis.matrices(mf, orbwin=window, **LOWER)['hamiltonian'])
    assert len(e) == s*s-1
    cas = mcscf.CASCI(mf, s, (s-1, 1))
    h1, core = cas.get_h1eff()
    full = fci.direct_spin1.pspace(h1, cas.get_h2eff(), s, (s-1, 1), np=1000)[1]
    exact = np.linalg.eigvalsh(full)+core-mf.e_tot
    # M=S-1 also holds one component of the reference multiplet at zero.
    np.testing.assert_allclose(np.sort(np.r_[e, 0.]), exact, atol=1.e-9)
    orca = [x for m, x in row['roots'] if m == s-1]
    np.testing.assert_allclose(e[:len(orca)], orca, atol=1.e-7)
    # ORCA's high-spin driver prints gaps scaled by s/(4(s-1)), plus the zero component.
    hs = np.array([x for m, x in rows[f'limitsset/{name}-open-hs']['roots'] if m == s-1])
    scaled = np.r_[s/(4*(s-1))*e, 0.]
    assert abs(hs[:, None]-scaled).min(axis=1).max() < 1.e-7


def test_rotation_invariance():
    """Rotating the open shell leaves the contracted energies, but not the 'singles' ones."""
    mf = _mf(CH2, 2)
    window = (0, 4, 3, 6)
    rot = mf.copy()
    c, a = mf.mo_coeff.copy(), .7
    c[:, 3:5] = c[:, 3:5] @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    rot.mo_coeff = c

    def energies(ref, kind):
        return np.linalg.eigvalsh(rocis.matrices(ref, orbwin=window, spin_change=-1,
                                                 lower_space=kind)['hamiltonian'])

    a, b = (energies(ref, 'contracted') for ref in (mf, rot))
    assert len(a) == 5*4-1
    np.testing.assert_allclose(a, b, atol=1.e-10)
    singles = energies(mf, 'singles')
    assert abs(singles-energies(rot, 'singles')).max() > 1.e-6
    complete = energies(mf, 'complete')
    # Nested spaces, so each root can only fall.
    assert np.all(singles[:len(a)] <= a+1.e-10)
    assert np.all(complete[:len(singles)] <= singles+1.e-10)


def test_partial_donors():
    # A subset of open donors keeps all couplings of the reference occupation.
    occ = np.r_[2, 2, 1, 1, 1, 0, 0]
    spec = space(occ, (0, 0, 4, 4, 0, 6), None, -1, np.inf, 'contracted')
    kinds = [k for k, *_ in spec['records']]
    assert spec['ncsf'] == 1*5+(3-1)+2+2
    assert (kinds.count('is'), kinds.count('ia'), kinds.count('ss'), kinds.count('sa')) == (3, 2, 3, 2)
    # Closed donors alone are unchanged.
    closed = space(occ, (0, 1, 2, 6), None, -1, np.inf, 'contracted')
    assert closed['ncsf'] == 2*5 and {k for k, *_ in closed['records']} == {'is', 'ia'}


def test_soc_and_rixs():
    mf = _mf(CH2, 2, 'def2-svp')
    # 1s core, all valence donors with both open orbitals.
    window = (0, 0, 1, 4, 0, 7)
    n = {k: space(mf.mo_occ, window, None, k, np.inf, 'contracted')['ncsf'] for k in (1, -1)}
    assert n[-1] == 5*5-1
    opts = dict(higher=n[1], lower=n[-1], lower_space='contracted', soc_scale=1.,
                complete_multiplets=True)
    parent = rocis_rixs.analyze(mf, window, **opts)
    sector = parent['sectors'][-1]
    assert len(sector['coeff']) == n[-1]
    # K holes: one closed 1s donor and five acceptors per spin block.
    assert set(np.round(parent['core_hole'], 2)) <= {0., 1.}
    x, y = np.linspace(270., 300., 41), np.linspace(-1., 25., 37)
    grid = dict(gamma_ev=.4, fwhm_ev=.4)
    maps = rocis_rixs.spectrum(parent, x, y, **grid)
    free = rocis.analyze(mf, orbwin=window, lower=n[-1], higher=n[1], lower_space='contracted')
    np.testing.assert_allclose(np.sort(parent['root_energy']),
                               np.sort(np.r_[0., free['energy'], free['lower']['energy'],
                                             free['higher']['energy']]), atol=1.e-10)
    windows = [(0, 0, 1, 4, 0, 5), (0, 0, 3, 4, 0, 7), (0, 0, 4, 4, 0, 6), (0, 0, 1, 2, 0, 6)]
    scan = rocis_convergence.rixs_windows(parent, [window, *windows], x, y, **grid)
    assert scan['points'][0]['relative_l1']['total'] < 1.e-11
    for w, point in zip(windows, scan['points'][1:]):
        count = {k: space(mf.mo_occ, w, None, k, np.inf, 'contracted')['ncsf'] for k in (1, -1)}
        ref = rocis_rixs.analyze(mf, w, **dict(opts, higher=count[1], lower=count[-1]))
        other = rocis_rixs.spectrum(ref, x, y, **grid)
        np.testing.assert_allclose(point['energies']-point['ground_shift'], ref['energies'],
                                   atol=2.e-12)
        for key in ('total', 'direct', 'interference'):
            assert abs(point[key]-other[key]).max() < 5.e-11*maps['total'].max()
    # Without SOC no dipole reaches the other spin.
    off = rocis_rixs.spectrum(rocis_rixs.analyze(mf, window, **dict(opts, soc_scale=0.)), x, y,
                              **grid)
    none = rocis_rixs.spectrum(rocis_rixs.analyze(mf, window), x, y, **grid)
    assert abs(off['total']-none['total']).max() < 1.e-11*none['total'].max()


def test_guards():
    mf = _mf(CH2, 2)
    with pytest.raises(ValueError, match='all SOMOs'):
        rocis.matrices(mf, orbwin=(0, 4, 4, 6), **LOWER)
    with pytest.raises(ValueError, match='core lower spin'):
        rocis.matrices(mf, orbwin=(0, 4, 3, 6), spin_change=-1, lower_space='core')
    with pytest.raises(ValueError, match='only 19 roots'):
        rocis.analyze(mf, 2, lower=20, orbwin=(0, 4, 3, 6), lower_space='contracted')
    ks = dft.ROKS(mf.mol, xc='B3LYP5')
    ks.grids.level = 0
    ks.run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
    for call in (rocis.analyze, rocis_soc.analyze):
        with pytest.raises(NotImplementedError, match='contracted_external'):
            call(ks, 2, lower=2, orbwin=(0, 4, 3, 6), lower_space='contracted', dftcis='default')
        assert call(ks, 2, lower=2, orbwin=(0, 4, 3, 6), lower_space='contracted_external',
                    dftcis='default')


@pytest.mark.parametrize('window', ['ch2-2-4-3-4', 'ch2-0-4-3-4', 'n-1-4-2-4', 'n-0-4-2-4',
                                    'c-1-4-1-4'])
def test_orca_closed_and_open_donors(window):
    """The general-spin driver uses the 'singles' space, of which ours is a subspace."""
    rows = json.loads(ORCA.read_text())
    r = orca_compare(rows[window+'-gs'])
    assert r['dimension'] == r['roots'] == r['singles']['dimension']
    assert r['contracted']['dimension'] <= r['dimension'] and r['singles']['error'] < 1.e-7
    # The high-spin driver has the contracted pairs plus the total spin lowering.
    assert orca_compare(rows[window+'-hs'])['dimension'] == r['contracted']['dimension']+1


def test_external_is_a_subspace():
    """The published classes are the contracted ones without open-to-open flips."""
    mf, window = _mf(CH2, 2), (0, 4, 3, 6)
    full, part = (rocis.matrices(mf, orbwin=window, spin_change=-1, lower_space=kind)
                  for kind in ('contracted', 'contracted_external'))
    keep = [j for j, k in enumerate(full['labels']) if k[0] != 'ss']
    assert [full['labels'][j] for j in keep] == part['labels'] and part['dimension'] == 3*4+2*2
    np.testing.assert_allclose(full['hamiltonian'][np.ix_(keep, keep)], part['hamiltonian'],
                               atol=1.e-12)


@lru_cache(None)
def _roks(name):
    return roks_mf(json.loads(ROKS.read_text())[name])


@pytest.mark.parametrize('cluster', ['h4', 'h5', 'h6'])
@pytest.mark.parametrize('case', ['v-b3-0_0_0', 'v-b3-1_0_0', 'v-b3-0_1_0', 'v-b3-0_0_1',
                                  'v-b3-.18_.20_.40', 'k-b3-0_0_0', 'k-b3-0_1_0',
                                  'v-bl-0_0_0', 'v-bh-0_0_0'])
def test_roks_orca(cluster, case):
    """The published t to a diagonal and its couplings, for 2 to 4 open orbitals."""
    row = json.loads(ROKS.read_text())[f'{cluster}-{case}']
    xc = case.split('-')[1]
    out = roks_compare(_roks(f'{cluster}-v-{xc}-0_0_0'), row)
    assert abs(out['scf']) < 1.e-6 and out['error'] < 6.e-6
    s = int(cluster[1])-2
    assert out['dimension'] == (s if case[0] == 'v' else 2*s+1)


def test_roks_scaling_and_pno():
    from electrolites.rocis import CorePNO
    mf = _roks('h5-v-b3-0_0_0')
    window = (0, 3, 1, 7)
    kw = dict(orbwin=window, spin_change=-1, lower_space='contracted_external')
    hf = scf.ROHF(mf.mol)
    hf.mo_coeff, hf.mo_occ, hf.converged = mf.mo_coeff, mf.mo_occ, True
    bare = rocis.matrices(hf, stationarity_tol=1.e3, **kw)['hamiltonian']
    h = rocis.matrices(mf, dftcis=(.2, .3, .35), **kw)['hamiltonian']
    off = ~np.eye(len(h), dtype=bool)
    np.testing.assert_allclose(h[off], .35*bare[off], atol=1.e-11)
    # A complete rotation of the virtual space must not change the projected model.
    six = dict(orbwin=(0, 0, 1, 3, 1, 9), dftcis=(.2, .3, .35), lower=22, higher=0,
               lower_space='contracted_external', soc_scale=1.)
    a = rocis_rixs.analyze(mf, **six)
    b = rocis_rixs.analyze(mf, pno=CorePNO(core=(0,), project_dft=True, cutoff=0.), **six)
    assert abs(b['pno']['rotation']-np.eye(len(b['pno']['rotation']))).max() > .1
    np.testing.assert_allclose(a['root_energy'], b['root_energy'], atol=1.e-10)
    np.testing.assert_allclose(a['energies'], b['energies'], atol=1.e-10)
    x, y = np.linspace(1., 25., 31), np.linspace(-1., 20., 29)
    ma, mb = (rocis_rixs.spectrum(q, x, y, gamma_ev=.4, fwhm_ev=.4) for q in (a, b))
    assert abs(ma['total']-mb['total']).max() < 1.e-7*ma['total'].max()


@pytest.mark.parametrize('atom, spin', [(CH2, 2), ('N 0 0 0', 3)])
def test_diagonal_hf_limit(atom, spin):
    """With all coefficients one the is and sa diagonals are the projected HF ones.

    The ia diagonal, published and in ORCA, has one spin coupling term
    with the opposite sign. Reversing it recovers HF.
    """
    from electrolites import _rocis_dft
    mf, s = _mf(atom, spin, '6-31g'), spin
    d = (mf.mol.nelectron-s)//2
    n = d+s+2
    c = mf.mo_coeff[:, :n]
    fock = mf.get_fock()
    alpha, beta = ((c.T @ f @ c).diagonal() for f in (fock.focka, fock.fockb))
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
    exchange = np.einsum('ptpt->p', g[:, d:d+s, :, d:d+s])
    h = rocis.matrices(mf, orbwin=(0, d+s-1, d, n-1), spin_change=-1,
                       lower_space='contracted_external')
    spec = dict(spin=s-2, dftcis=(1., 1., 1.), hybrid=1.)
    seen = set()
    for value, (kind, i, a) in zip(h['hamiltonian'].diagonal(), h['labels']):
        model = _rocis_dft._lower(spec, kind, i, a, (alpha+beta)/2, alpha, exchange,
                                  lambda p, q, r, t: g[p, q, r, t])
        if kind == 'ia':
            assert abs(model-value) > 1.e-3
            model += 8*(s-1)/(s**2*(s+1))*(exchange[i]+exchange[a])
        assert abs(model-value) < 1.e-10
        seen.add(kind)
    assert seen == {'is', 'ia', 'sa'}
