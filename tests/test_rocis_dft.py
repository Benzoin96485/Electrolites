"""Analytic CSF checks, ORCA 7 controls and ROKS guardrails."""
from functools import lru_cache
import json

import numpy as np
import pytest
from pyscf import ao2mo, dft, gto, scf

from benchmarks.rocis_dft_orca import DATA, compare, coupling, options, reference, roks
from benchmarks.rocis_dft_replay import align
from electrolites import rocis, rocis_rixs, rocis_soc, rohf_cis

CASES = json.loads(DATA.read_text())
CH2 = 'large/ch2-b3-d'
NH2 = 'bands/nh2-pbe0-outer-d'
H5 = 'large/h5-b3-j'


@lru_cache(maxsize=8)
def _solve(key):
    return roks(key)


def _mf(name):
    return _solve(reference(CASES[name]['input']))


@pytest.mark.parametrize('name', [k for k in CASES if k.startswith((
    'large/ch2-b3-', 'large/h5-b3-', 'large/h6-pbe-', 'space/ch2-b3-',
    'pairsset/nh2-pbe-', 'bands/nh2-pbe0-', 'bands/ch2-b3-', 'bands/ph2-b3-'))])
def test_orca(name):
    row = CASES[name]
    r = compare(_mf(name), row)
    assert r['dimension'] == row['dimensions'][0]
    assert abs(r['scf']) < 5.e-5
    assert max(r['energy'], r.get('higher', 0.)) < 1.e-5
    assert r['intensity'] < 1.e-4
    if name == H5:
        assert r['bands'] < r['roots'] and r['weight'] < 1.e-10


@pytest.mark.parametrize('key', ['scalar/h3c-pbe-a-', 'scalar/bh2-b3-i-'])
def test_scalar_control(key):
    mf = _mf(key+'o')
    row = CASES[key+'o']
    ref = coupling(mf, CASES[key+'z'], row)
    assert abs(ref['hf']-ref['inferred']) < 1.e-6
    assert abs(ref['ks']-ref['inferred']) > 2.e-4
    h = rocis.matrices(mf, **options(row['input'], len(mf.mo_occ)))['hamiltonian']
    assert abs(abs(h[1, 2])-ref['hf']) < 1.e-10


def test_drivers():
    for mol in ('nh2', 'ch2', 'h3c'):
        def tables(driver):
            return {tuple(e for _, e in CASES[f'micro/{mol}-{driver}-pbe-{k}']['roots'])
                    for k in ('d', 'j', 'k', 'o', 'u', 'x', 'z', 'ab')}
        assert len(tables(1)) == 1 and len(tables(0)) >= 7


@pytest.mark.parametrize('name', [NH2, CH2, H5, 'large/h6-pbe-d'])
def test_nonorthogonal_spin_flips(name):
    """Construct each spin lowering explicitly. No QR metric or HF block subtraction."""
    mf = _mf(name)
    c = mf.mo_coeff
    s = mf.mol.spin
    t = np.flatnonzero(mf.mo_occ == 1)
    i, a = t[0]-1, t[-1]+1
    win = (int(i), int(t[-1]), int(t[0]), int(a))
    c1, c2, c3 = .32, .73, .51
    r = rocis.matrices(mf, orbwin=win, dftcis=(c1, c2, c3))
    idx = [j for j, label in enumerate(r['labels']) if label[0] == 'isa']
    n = len(r['active'])
    # In this window each recoupling has exactly one beta electron.
    # Lower one spin in an all-alpha determinant and include the Fermi sign.
    b = np.zeros((len(r['determinants']), s))
    for p in range(n):
        mask = ((1 << n)-1) ^ (1 << p) ^ (1 << (n+p))
        row = r['determinants'].index(mask)
        if p in (0, n-1):
            b[row] = -.5*(-1)**p
        else:
            b[row, p-1] = (-1)**p
    b *= np.sqrt(2./3)
    w = r['transform'][:, idx].T @ b
    eye = np.eye(s)
    metric = (2*eye+1)/3
    np.testing.assert_allclose(w.T @ w, metric, atol=1.e-12)
    f = c.T @ (mf.get_hcore()+mf.get_veff()) @ c
    fc = f.mean(axis=0).diagonal()
    er = ao2mo.kernel(mf.mol, c, compact=False).reshape((len(mf.mo_occ),)*4)
    k = np.einsum('ijji->ij', er)
    exchange = k[:, t].sum(axis=1)
    q = k[np.ix_(t, t)]
    np.fill_diagonal(q, 0.)
    p = k[i, t]+k[a, t]
    kr = (p[None]+p[:, None]-2*q+2*np.diag(p+q.sum(axis=1)))/3
    shift = (5./3-2*r['hybrid'])*exchange[i]+(2./3)*(f[0, a, a]-fc[a])
    expected = (fc[a]-fc[i]-c1*er[i, i, a, a])*metric+shift*eye+c2*kr
    h = r['hamiltonian']
    np.testing.assert_allclose(w.T @ h[np.ix_(idx, idx)] @ w, expected, rtol=0, atol=1.e-10)
    scalar = r['labels'].index(('ia', i, a))
    assert abs(h[scalar, scalar]-(fc[a]-fc[i]-c1*er[i, i, a, a]+2*c2*k[i, a])) < 1.e-10
    alpha = f[0].diagonal()
    beta = alpha+r['hybrid']*exchange
    j = np.einsum('iijj->ij', er)
    for u in t:
        donor = beta[u]-fc[i]-.5*r['hybrid']*exchange[i]-c1*j[i, u]+c2*k[i, u]
        col = r['labels'].index(('is', i, u))
        assert abs(h[col, col]-donor) < 1.e-10
        for v in t:
            acceptor = alpha[a]-alpha[v]-c1*j[v, a]+c2*k[v, a]
            col = r['labels'].index(('sa', v, a))
            assert abs(h[col, col]-acceptor) < 1.e-10
            if u != v:
                both = donor+acceptor+c1*(j[i, v]+j[u, a]-j[i, a]-j[u, v])
                col = r['labels'].index(('ista', i, u, v, a))
                assert abs(h[col, col]-both) < 1.e-10
    hi = rocis.matrices(mf, spin_change=1, orbwin=win, dftcis=(c1, c2, c3))
    target = f[0, a, a]-fc[i]-.5*r['hybrid']*exchange[i]-c1*er[i, i, a, a]
    assert abs(hi['hamiltonian'][0, 0]-target) < 1.e-10


def test_change_of_csf_basis(monkeypatch):
    mf = _mf(H5)
    opts = dict(orbwin=(0, 3, 1, 5), dftcis='default')
    normal = rocis.matrices(mf, **opts)
    original = rocis.basis

    def rotated(spec):
        dets, u, labels = original(spec)
        for pair in set(label for label in labels if label[0] == 'isa'):
            p = [i for i, label in enumerate(labels) if label == pair]
            q = np.linalg.qr(np.random.default_rng(9).normal(size=(len(p), len(p))))[0]
            u[:, p] = u[:, p] @ q
        return dets, u, labels

    monkeypatch.setattr(rocis, 'basis', rotated)
    changed = rocis.matrices(mf, **opts)

    def project(r):
        return r['transform'] @ r['hamiltonian'] @ r['transform'].T
    np.testing.assert_allclose(project(normal), project(changed), rtol=0, atol=1.e-12)


def test_rixs_and_soc():
    mf = _mf(NH2)
    win = (0, 0, 1, 3, 0, 6)
    opts = dict(orbwin=win, dftcis='default', higher=8)
    free = rocis.analyze(mf, **opts)
    joint = rocis_rixs.analyze(mf, **opts)
    np.testing.assert_allclose(joint['root_energy'],
                               np.r_[0., free['energy'], free['higher']['energy']], atol=1.e-12)
    assert abs(joint['reference_weight']-free['reference_weight']) < 1.e-12
    assert joint['intermediate'].size and joint['inelastic'].size
    soc = rocis_soc.analyze(mf, **opts)
    assert soc['hybrid'] == .25 and max(soc['root_residual']) < 1.e-9
    assert max(abs(soc['energies']-np.sort(joint['energies']))) > 1.e-7


@pytest.mark.parametrize('name', ['spinset/nh2-pbe0', 'spinset/ph2-b3'])
def test_soc_controls(name):
    row = CASES[name]
    r = compare(_mf(name), row)
    assert r['levels'] == len(row['levels'])
    assert r['soc_energy'] < 1.e-6 and r['soc_total'] < 1.e-5
    if name.startswith('spinset/ph2'):
        assert r['closure'] < 1.e-10


def test_orientation():
    mf = _mf(CH2)
    c = mf.mo_coeff
    target = c.copy()
    # Rotate two SOMOs and two core orbitals, preserving the spin density.
    for start in (0, 3):
        target[:, start:start+2] = c[:, start:start+2] @ np.array([[.8, .6], [-.6, .8]])
    new = align(c, mf.mo_occ, target, mf.get_ovlp())
    np.testing.assert_allclose(new, target, atol=1.e-11)
    np.testing.assert_allclose(mf.make_rdm1(new, mf.mo_occ), mf.make_rdm1(), atol=1.e-11)


def test_degenerate_initial_state():
    row = CASES['large/nh-pbe-d']
    report = compare(_mf('large/nh-pbe-d'), row)
    assert report['energy'] < 1.e-6 and 'intensity' not in report


def test_symmetry_adapted_roks():
    mol = gto.M(atom='C 0 0 0; H 0 .96 .56; H 0 -.96 .56', spin=2,
                basis='sto-3g', symmetry=True, verbose=0)
    mf = dft.ROKS(mol, xc='PBE0').run(conv_tol=1.e-12)
    m = rocis.matrices(mf, dftcis='default')
    assert m['hybrid'] == .25 and m['orbital_residual'] < 1.e-6


@pytest.mark.parametrize('value', [True, 'AUTO', False, (), (1, 0), (0., -.1, 0.), (1, 0, 2),
                                   (0., np.nan, 0.), (.1, True, .4), (1j, 0., 0.)])
def test_bad_parameters(value):
    with pytest.raises(ValueError, match='dftcis'):
        rocis.matrices(_mf(CH2), dftcis=value)


def test_guards():
    mf = _mf(CH2)
    for fn in (rocis.analyze, rocis.matrices, rohf_cis.matrices, rocis_soc.analyze):
        with pytest.raises(NotImplementedError, match='ROHF'):
            fn(mf)
    for bad in (scf.ROHF(mf.mol), dft.UKS(mf.mol)):
        bad.converged = True
        with pytest.raises(NotImplementedError, match='ROKS'):
            rocis.matrices(bad, dftcis='default')
    for xc in ('CAM-B3LYP', 'B97M-V'):
        other = mf.copy()
        other.xc = xc
        with pytest.raises(NotImplementedError, match='global hybrid'):
            rocis.matrices(other, dftcis='default')
    with pytest.raises(NotImplementedError, match=r'S\+1'):
        rocis.analyze(mf, lower=1, dftcis='default')
    with pytest.raises(MemoryError):
        rocis.matrices(mf, max_memory=.001, dftcis='default')
