"""Independent S^2 projection, Slater Hamiltonian and lower-spin controls."""
from functools import lru_cache
import json

import numpy as np
import pytest
from pyscf import ao2mo, fci, scf

from benchmarks.rocis_dft_orca import reference, roks
from benchmarks.rocis_lower import DATA, compare
from electrolites import rocis, rocis_rixs, rocis_soc

ROWS = json.loads(DATA.read_text())
LOWER = dict(spin_change=-1, lower_space='contracted')
CH2 = 'edges/ch2a-b3-K-d'


@lru_cache(maxsize=8)
def _solve(key):
    return roks(key)


def _mf(name):
    return _solve(reference(ROWS[name]['input']))


def _projected(n, s, particle):
    """Apply the exact spin projector as a polynomial in the FCI S^2."""
    vec = np.zeros((fci.cistring.num_strings(n, s), fci.cistring.num_strings(n, 2)))
    # Remove alpha 0. The new beta is inserted after all s remaining
    # alpha orbitals and beta 0 in ascending spin-orbital order.
    alpha = fci.cistring.str2addr(n, s, (1 << (s+1))-2)
    beta = fci.cistring.str2addr(n, 2, 1+(1 << particle))
    vec[alpha, beta] = (-1)**(s+1)
    for spin in (s/2, s/2+1):
        vec = fci.spin_op.contract_ss(vec, n, (s, 2))-spin*(spin+1)*vec
    return (vec/np.linalg.norm(vec)).ravel()


@pytest.mark.parametrize('s', [2, 3, 4, 5])
def test_projected_hamiltonian(s):
    mf = _mf(f'isol/h{s+2}-b3-0-0-d')
    # One closed orbital, all open orbitals and two external slots.
    n = s+3
    c = mf.mo_coeff[:, :n]
    h = c.T @ mf.get_hcore() @ c
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
    effective = fci.direct_spin1.absorb_h1e(h, g, n, (s, 2), .5)
    na, nb = (fci.cistring.num_strings(n, k) for k in (s, 2))
    q = np.column_stack([_projected(n, s, p) for p in range(1, n)])
    hq = np.column_stack([fci.direct_spin1.contract_2e(
        effective, v.reshape(na, nb), n, (s, 2)).ravel() for v in q.T])
    dm = np.array([np.diag([1.]*(s+1)+[0., 0.]), np.diag([1.]+[0.]*(n-1))])
    total = dm.sum(axis=0)
    e0 = np.sum(h*total)+.5*(np.einsum('pqrs,pq,rs', g, total, total)
                                - np.einsum('pqrs,xps,xrq', g, dm, dm))
    expected = q.T @ hq-e0*np.eye(n-1)
    # Test the HF operator on these very same orbitals, without a second SCF.
    hf = scf.ROHF(mf.mol)
    hf.mo_coeff, hf.mo_occ, hf.converged = mf.mo_coeff, mf.mo_occ, True
    opts = dict(orbwin=(0, 0, 1, n-1), **LOWER)
    result = rocis.matrices(hf, stationarity_tol=1., **opts)
    assert result['dimension'] == s+2 and result['multiplicity'] == s-1
    assert result['labels'] == [('is' if p <= s else 'ia', 0, p) for p in range(1, n)]
    address = [nb*fci.cistring.str2addr(n, s, mask % (1 << n))
               + fci.cistring.str2addr(n, 2, mask >> n) for mask in result['determinants']]
    np.testing.assert_allclose(result['transform'], q[address], atol=2.e-14)
    np.testing.assert_allclose(result['hamiltonian'], expected, atol=3.e-13, rtol=0)
    scaled = rocis.matrices(mf, **opts, dftcis=(.23, .71, .37))['hamiltonian']
    off = ~np.eye(len(scaled), dtype=bool)
    np.testing.assert_allclose(scaled[off], .37*expected[off], atol=3.e-13, rtol=0)


@pytest.mark.parametrize('name', [f'isol/h{s+2}-b3-0-0-{code}' for s in range(2, 9)
                                  for code in 'zjk'] + [
    f'more/h{s+2}-{xc}-0-0-{code}' for s in range(4, 9)
    for xc in ['b3', 'pbe0'] for code in 'zkm'])
def test_diagonal_controls(name):
    r = compare(_mf(name), ROWS[name])
    assert r['dimension'] == r['roots'] and r['residual'] == 0.
    assert r['lower'] < 8.e-6


@pytest.mark.parametrize('name', ['full/ch2a-b3-K-d', 'full/n-b3-K-d', 'full/nhp-b3-K-x'])
def test_spin_orbit(name):
    row = ROWS[name]
    r = compare(_mf(name), row)
    assert r['levels'] == len(row['levels'])
    assert max(r['reference'], r['lower'], r['soc_energy'], r['soc_total']) < 3.e-6


@pytest.mark.parametrize('name', ['edges/n-b3-K-d', 'edges/nhp-b3-K-x'])
def test_incomplete_multiplet(name):
    r = compare(_mf(name), ROWS[name])
    assert 'degenerate multiplet' in r['soc_excluded'] and 'levels' not in r


def test_l_edge():
    mf = _mf('edges/p-b3-L-d')
    result = rocis_soc.l_edge(mf, (2, 4), lower=9, acceptor_stop=8,
                              lower_space='contracted', dftcis='default')
    assert len(result['energies']) == 58
    assert result['sectors'][-1]['lower_space'] == 'contracted'
    np.testing.assert_allclose(result['core_hole'], result['l2_hole']+result['l3_hole'],
                               atol=1.e-12)
    with pytest.raises(ValueError, match='lower_space'):
        rocis_soc.l_edge(mf, (2, 4), lower=9, lower_space='singles')


def test_two_closed_donor_windows():
    mf = _mf(CH2)
    opts = dict(orbwin=(0, 0, 1, 1, 3, 6), lower=8, lower_space='contracted',
                dftcis='default')
    free = rocis.analyze(mf, **opts)
    joint = rocis_rixs.analyze(mf, **opts)
    np.testing.assert_allclose(joint['root_energy'],
                               np.r_[0., free['energy'], free['lower']['energy']], atol=1.e-12)
    assert joint['intermediate'].size and joint['inelastic'].size


def test_root_origin_and_guards():
    mf = _mf(CH2)
    opts = dict(orbwin=(0, 1, 3, 6), lower_space='contracted', dftcis='default')
    result = rocis.analyze(mf, 3, higher=2, lower=8, **opts)
    expected = np.linalg.eigvalsh(rocis.matrices(mf, spin_change=-1, **opts)['hamiltonian'])
    assert abs(result['ground_shift']) > 1.e-8
    np.testing.assert_allclose(result['lower']['energy'], expected-result['ground_shift'],
                               atol=1.e-12, rtol=0)
    with pytest.raises(ValueError, match='only 8 roots'):
        rocis.analyze(mf, 2, lower=9, **opts)
    with pytest.raises(NotImplementedError, match='contracted'):
        rocis.matrices(mf, spin_change=-1, lower_space='core', dftcis='default')
    with pytest.raises(NotImplementedError, match='closed donors'):
        rocis.matrices(mf, orbwin=(0, 3, 3, 5), dftcis='default', **LOWER)
    for win in [(0, 0, 4, 6), (0, 0, 3, 3)]:
        with pytest.raises(ValueError, match='all SOMOs'):
            rocis.matrices(mf, orbwin=win, dftcis='default', **LOWER)
    with pytest.raises(MemoryError):
        rocis.matrices(mf, spin_change=-1, max_memory=.01, **opts)
