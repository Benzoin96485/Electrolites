"""The S-1 closed-to-virtual exchange weight, and the ORCA 7.0.0 matrix."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks.rocis_lower_open import roks_mf
from benchmarks.rocis_lower_virtual import DATA, compare, model, ritz
from electrolites import rocis, rocis_rixs, rocis_soc

ROWS = json.loads(DATA.read_text())
CONVERGED = [k for k, r in ROWS.items() if r['residuals'][-1] < 1.e-8]


@lru_cache(None)
def _mf(name):
    return roks_mf(ROWS[name])


@pytest.mark.parametrize('name', CONVERGED)
def test_symmetric_windows(name):
    """Pairs of virtuals or donors: one reversed sign accounts for the difference."""
    out = compare(_mf(name), ROWS[name])
    assert out['energy_error'] < 1.5e-6 < 1.e-4 < out['ours']


@pytest.mark.parametrize('name', ['B3LYP-0_0_1-m50', 's3-B3LYP-o', 'a2-BLYP', 'a3-B3LYP',
                                  'b4-BLYP', 'd-v5-B3LYP', 'e-w3-B3LYP', 'e-x2-BLYP',
                                  'd-x3-B3LYP', 'e-y4-B3LYP'])
def test_iterations(name):
    """Energies and residuals of ORCA without fitted parameters, for 2 to 5 open orbitals."""
    out = compare(_mf(name), ROWS[name])
    assert out['residual'] > 1.e-5 and out['ours'] > 1.e-4
    assert out['energy_error'] < 6.e-6 and out['residual_error'] < 2.e-6


def test_iteration_map():
    """A symmetric matrix is solved at once, a nonsymmetric one never.

    Complex eigenvalues keep the energies moving. If all are real the
    energies settle on them, with a finite residual.
    """
    row = ROWS['s4-BLYP-o']
    ours, orca, _ = model(_mf('s4-BLYP-o'), row)
    exact = np.sort(np.linalg.eigvals(orca))
    assert np.isrealobj(exact)
    gaps = np.diff(row['energies'][-1])
    np.testing.assert_allclose(np.diff(exact), gaps, atol=5.e-6)
    assert abs(np.diff(np.linalg.eigvalsh(ours))-gaps).max() > 1.e-3
    ours, orca, start = model(_mf('B3LYP-0_0_1-m50'), ROWS['B3LYP-0_0_1-m50'])
    np.testing.assert_allclose(orca+orca.T, 2*ours, atol=1.e-12)
    assert abs(np.linalg.eigvals(orca).imag).min() > .01
    q = np.linalg.qr(np.random.default_rng(2).normal(size=ours.shape))[0]
    good = ritz(ours, q, 5)
    np.testing.assert_allclose(good[:, :-1], np.tile(np.linalg.eigvalsh(ours), (5, 1)),
                               atol=1.e-12)
    assert good[:, -1].max() < 1.e-20
    bad = ritz(orca, q, 200)
    assert np.ptp(bad[100:, 0]) > 1.e-3 and bad[:, -1].min() > 1.e-5


@pytest.mark.parametrize('s', [2, 3, 4, 5])
def test_spin_function(s):
    """The published closed-to-virtual spin function is no spin eigenfunction.

    Eq. (2) of Roemelt et al. (2013) adds sum_tu S-_tt S-_uu S+_ai with a
    positive coefficient. Only the negative one is annihilated by S+.
    """
    from pyscf import fci
    n, i, a, opened = s+2, 0, s+1, range(1, s+1)

    def apply(state, *ops):
        """Creators and annihilators (create, spin orbital), rightmost first."""
        for create, p in reversed(ops):
            out = {}
            for det, x in state.items():
                if bool(det >> p & 1) != create:
                    out[det ^ (1 << p)] = x*(-1)**(det & ((1 << p)-1)).bit_count()
            state = out
        return state

    def flip(state, p, q, up):
        """S+_pq or S-_pq."""
        return apply(state, (True, p if up else n+p), (False, n+q if up else q))

    def total(*terms):
        out = {}
        for x, state in terms:
            for det, y in state.items():
                out[det] = out.get(det, 0.)+x*y
        return out

    def vector(state):
        v = np.zeros([fci.cistring.num_strings(n, k) for k in (s, 2)])
        for det, x in state.items():
            v[fci.cistring.str2addr(n, s, det % (1 << n)), fci.cistring.str2addr(n, 2, det >> n)] = x
        return v

    ref = {(1 << (s+1))-1 | 1 << n: 1.}
    triplet = total((1., apply(ref, (True, a), (False, i))),
                    (-1., apply(ref, (True, n+a), (False, n+i))))
    parts = [flip(ref, a, i, False), total(*[(1., flip(triplet, t, t, False)) for t in opened]),
             total(*[(1., flip(flip(flip(ref, a, i, True), u, u, False), t, t, False))
                     for t in opened for u in opened if t != u])]
    # Magnitudes in the paper with 2S' = s-2.
    size = [((s-1)/(s+1))**.5, ((s-1)/(s**2*(s+1)))**.5, (s**2*(s+1)*(s-1))**-.5]
    spin = (s-2)/2*s/2
    for sign, exact in ((1, False), (-1, True)):
        v = vector(total((size[0], parts[0]), (-size[1], parts[1]), (sign*size[2], parts[2])))
        assert abs(np.linalg.norm(v)-1) < 1.e-12
        error = np.linalg.norm(fci.spin_op.contract_ss(v, n, (s, 2))-spin*v)
        assert error < 1.e-12 if exact else error > .1


def _window(name, extra=2):
    mf = _mf(name)
    s = mf.mol.spin
    d = (mf.mol.nelectron-s)//2
    return mf, s, d, dict(orbwin=(0, d-1, d, d+s+extra-1), dftcis=(.2, .3, .35))


@pytest.mark.parametrize('name', ['s2-B3LYP-d', 's3-B3LYP-o', 's4-BLYP-o'])
def test_corrected_weight(name):
    """The default differs from the published weight only on closed-to-virtual diagonals."""
    from pyscf import ao2mo
    mf, s, d, kw = _window(name)
    a, b = (rocis.matrices(mf, spin_change=-1, lower_space='contracted', lower_exchange=k, **kw)
            for k in ('published', 'hf'))
    n = d+s+2
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff[:, :n]), n)
    x = np.einsum('ptpt->p', g[:, d:d+s, :, d:d+s])
    shift = [.3*8*(s-1)/(s**2*(s+1))*(x[i]+x[p]) if k == 'ia' else 0. for k, i, p in a['labels']]
    np.testing.assert_allclose(b['hamiltonian']-a['hamiltonian'], np.diag(shift), atol=1.e-10)
    assert max(shift) > 1.e-3 and b['lower_exchange'] == 'hf'


def test_drivers_and_pno():
    from electrolites.rocis import CorePNO
    mf, s, d, kw = _window('s3-B3LYP-o', 4)
    kw.update(lower_space='contracted', lower_exchange='hf')
    h = rocis.matrices(mf, spin_change=-1, **kw)
    ground = np.linalg.eigvalsh(rocis.matrices(mf, orbwin=kw['orbwin'],
                                               dftcis=kw['dftcis'])['hamiltonian'])[0]
    gaps = np.linalg.eigvalsh(h['hamiltonian'])-ground
    r = rocis_soc.analyze(mf, lower=h['dimension'], soc_scale=0., **kw)
    low = r['root_energy'][-h['dimension']:]
    np.testing.assert_allclose(np.sort(low), gaps, atol=1.e-9)
    r = rocis.analyze(mf, lower=h['dimension'], **kw)
    np.testing.assert_allclose(r['lower']['energy'], gaps, atol=1.e-9)
    six = dict(kw, orbwin=(0, 0, 1, 1, d, d+s+3), lower=2*(s+4))
    a = rocis_rixs.analyze(mf, **six)
    b = rocis_rixs.analyze(mf, pno=CorePNO(core=(0,), project_dft=True, cutoff=0.), **six)
    c = rocis_rixs.analyze(mf, **dict(six, lower_exchange='published'))
    np.testing.assert_allclose(a['root_energy'], b['root_energy'], atol=1.e-10)
    assert abs(a['root_energy']-c['root_energy']).max() > 1.e-3


def test_guards():
    mf, _, _, kw = _window('s3-B3LYP-o')
    low = dict(kw, spin_change=-1, lower_space='contracted')
    with pytest.raises(ValueError, match='lower_exchange must'):
        rocis.matrices(mf, lower_exchange='orca', **low)
    with pytest.raises(ValueError, match='only to DFT/ROCIS'):
        rocis.matrices(mf, lower_exchange='published', **kw)
    with pytest.raises(ValueError, match='only to DFT/ROCIS'):
        rocis.matrices(mf, lower_exchange='published', **dict(low, dftcis=None))
    assert rocis.matrices(mf, **low)['lower_exchange'] == 'hf'
