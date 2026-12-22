"""The S-1 closed-to-virtual exchange weight, and a model of the ORCA 7.0.0 matrix."""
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
    assert out['model'] < 1.5e-6 < 1.e-4 < out['ours']


@pytest.mark.parametrize('name', ['B3LYP-0_0_1-m50', 's2-B3LYP-d', 's3-B3LYP-o', 's4-BLYP-o'])
def test_nonsymmetric_windows(name):
    """Open acceptors only: the model gives the energies and residuals of the iterations."""
    out = compare(_mf(name), ROWS[name])
    assert min(ROWS[name]['residuals']) > 1.e-4
    assert out['model'] < 1.e-5 and out['residual'] < 5.e-6


def test_iteration_map():
    """A symmetric matrix is solved at once, a nonsymmetric one never.

    Complex eigenvalues keep the energies moving. If all are real the
    energies settle on them, with a finite residual.
    """
    row = ROWS['s4-BLYP-o']
    h, _, skew = model(_mf('s4-BLYP-o'), row)
    exact = np.sort(np.linalg.eigvals(h+skew))
    assert np.isrealobj(exact)
    gaps = np.diff(row['energies'][-1])
    np.testing.assert_allclose(np.diff(exact), gaps, atol=5.e-6)
    assert abs(np.diff(np.linalg.eigvalsh(h))-gaps).max() > 1.e-3
    h, _, skew = model(_mf('B3LYP-0_0_1-m50'), ROWS['B3LYP-0_0_1-m50'])
    assert abs(np.linalg.eigvals(h+skew).imag).min() > .01
    np.testing.assert_allclose(skew, -skew.T, atol=1.e-14)
    q = np.linalg.qr(np.random.default_rng(2).normal(size=h.shape))[0]
    good = ritz(h, q, 5)
    np.testing.assert_allclose(good[:, :-1], np.tile(np.linalg.eigvalsh(h), (5, 1)), atol=1.e-12)
    assert good[:, -1].max() < 1.e-20
    bad = ritz(h+skew, q, 200)
    assert np.ptp(bad[100:, 0]) > 1.e-3 and bad[:, -1].min() > 1.e-5


def _window(name, extra=2):
    mf = _mf(name)
    s = mf.mol.spin
    d = (mf.mol.nelectron-s)//2
    return mf, s, d, dict(orbwin=(0, d-1, d, d+s+extra-1), dftcis=(.2, .3, .35))


@pytest.mark.parametrize('name', ['s2-B3LYP-d', 's3-B3LYP-o', 's4-BLYP-o'])
def test_corrected_weight(name):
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
        rocis.matrices(mf, lower_exchange='hf', **kw)
    with pytest.raises(ValueError, match='only to DFT/ROCIS'):
        rocis.matrices(mf, lower_exchange='hf', **dict(low, dftcis=None))
