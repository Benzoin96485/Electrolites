"""Full quasi-canonical (T) after the UHF pair-space CC projection."""
import json

import numpy as np
import pytest
from pyscf import lib
from pyscf.cc.addons import spatial2spin
from scipy.linalg import block_diag

from benchmarks.ucim_dlpno_orca import DATA
from electrolites._ucim_cc import triples
from electrolites._ucim_dlpno import _mp2
from electrolites._ucim_pno_cc import _Projected
from electrolites.ucim import UCIM, _integrals
from test_ucim_cc import _literal_triples
from test_ucim_pno_cc import (AUX, CHAIN, CUT, FULL, QUARTET, RADICAL, _closure,
                               _gpus, _independent, _mf, _model, _reference, _tight)


def _literal(job, cc, t1, t2):
    """Build all antisymmetrized integrals and the six-index spin contraction
    independently from PySCF's AO RI factors."""
    na, nb, va, vb = t2[1].shape
    a, b = job.c
    c = np.hstack([a[:, :na], b[:, :nb], a[:, na:], b[:, nb:]])
    ea, eb = job.eps
    eps = np.r_[ea[:na], eb[:nb], ea[na:], eb[nb:]]
    spin = np.repeat([0, 1, 0, 1], [na, nb, va, vb])
    fac = np.concatenate([c.T @ lib.unpack_tril(x) @ c for x in cc.with_df.loop()])
    fac[:, spin[:, None] != spin] = 0.
    g = np.einsum('Xpr,Xqs->pqrs', fac, fac)
    g -= g.swapaxes(2, 3).copy()
    return _literal_triples(spatial2spin(t1, spin), spatial2spin(t2, spin),
                            g, eps, spin, block_diag(*job.rotation))


def test_projected_quasicanonical_triples():
    mf = _mf()
    x, job, mp, e, t1, t2, _, _, cc, eris = _independent(mf)
    literal = _literal(job, cc, t1, t2)
    assert min(np.abs(literal).sum(axis=0)) > 1.e-10
    expected = cc.ccsd_t(t1, t2, eris)
    assert abs(expected-literal.sum()) < 1.e-11
    z = _model(mf, 'pno-uccsd(t)', threshold=0., c_lmo=[o.lmo for o in x.orb])
    r = z.kernel()
    _closure(r)
    np.testing.assert_allclose(literal, r.triples, atol=1.e-11, rtol=0.)
    assert abs(e+mp.e['pno_trunc']+expected-r.e_corr) < 1.e-10
    assert abs(r.parts['t']-expected) < 1.e-11
    assert abs(r.parts['t']-sum(r.t_by_spin.values())) < 1.e-13
    flipped = mf.copy()
    flipped.nelec = mf.nelec[::-1]
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(flipped, key, getattr(mf, key)[::-1].copy())
    loc = [o.lmo[:, ::-1].copy() for o in x.orb[::-1]]
    loc[1][:, ::2] *= -1.
    rev = _model(flipped, 'pno-uccsd(t)', threshold=0., c_lmo=loc).kernel()
    np.testing.assert_allclose(rev.triples, r.triples[::-1, ::-1], rtol=0., atol=1.e-11)
    cc.kernel()
    assert cc.converged and abs(r.parts['t']-cc.ccsd_t()) > 1.e-7


@pytest.mark.parametrize('atom,spin', [(RADICAL, 1), (QUARTET, 3)])
def test_full_spin_triples(atom, spin):
    mf = _mf(atom, spin)
    r = _model(mf, 'pno-uccsd(t)', opts=FULL, threshold=0.).kernel()
    ref = _tight(UCIM(mf, 'uccsd(t)', threshold=0., auxbasis=AUX)).kernel()
    np.testing.assert_allclose(r.triples, ref.triples, rtol=0., atol=1.e-11)
    assert abs(r.e_corr-ref.e_corr) < 1.e-9
    if spin == 1:
        cc = _reference(mf, 1)
        cc.kernel()
        assert cc.converged and abs(r.parts['t']-cc.ccsd_t()) < 1.e-9
    else:
        assert abs(r.t_by_spin['aaa']) > 1.e-10
        np.testing.assert_array_equal(r.triples[:, 1:], 0.)


def test_first_order_equations_in_the_same_projectors():
    # Keep the selected pair spaces fixed and scale the RI fluctuation
    # potential by lambda. With T1=0 and T2=lambda*T2(MP2), R/lambda is a
    # quadratic polynomial. Its constant coefficient must vanish.
    job, = _model(_mf(), 'pno-uccsd(t)', threshold=0., opts=dict(CUT, T_CUT_DO=.02)).jobs()
    mp = _mp2(job)
    _, b = _integrals(job, np)
    ratios, terms = [], []
    for strength in (1., .5, .25):
        scaled = [np.sqrt(strength)*a for a in b]
        cc = _Projected(job, np, scaled, mp)
        t1 = cc.factors.zero_singles()
        q = {p: strength*d for p, d in cc.start().items()}
        ratios.append(cc.eng.pack(*cc.residual(t1, q))/strength)
        assert abs(cc.energy(t1, q)/strength**2-mp.e['pairs']) < 1.e-11
        terms.append(triples(job, np, scaled, t1, cc.expand(q))/strength**4)
    intercept = (ratios[0]-6*ratios[1]+8*ratios[2])/3
    assert np.max(abs(intercept)) < 1.e-9
    assert np.linalg.norm(ratios[0]) > 1.e-3
    assert abs(terms[0].sum()) > 1.e-6
    for value in terms[1:]:
        np.testing.assert_allclose(value, terms[0], rtol=1.e-11, atol=1.e-16)


def test_multicluster_central_projection():
    mf = _mf(CHAIN)
    x = _model(mf, 'pno-uccsd(t)', distance=1.95)
    r = x.kernel()
    _closure(r)
    assert r.outside_pairs and abs(r.parts['t']) > 1.e-10
    y = _model(mf, distance=1.95, c_lmo=[o.lmo for o in x.orb])
    s = y.kernel()
    assert s.outside_pairs.keys() == r.outside_pairs.keys()
    np.testing.assert_allclose(s.pairs, r.pairs, atol=1.e-12, rtol=0.)
    assert abs(r.parts['t']+s.e_corr-r.e_corr) < 1.e-12
    unmerged = _model(mf, 'pno-uccsd(t)', domains=x.near, c_lmo=[o.lmo for o in x.orb],
                      merge=False, distant='average').kernel()
    np.testing.assert_allclose(unmerged.triples, r.triples, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(unmerged.e_occ, r.e_occ, atol=1.e-12, rtol=0.)


def test_small_spin_and_no_retained_pairs():
    mf = _mf(QUARTET, 3)
    r = _model(mf, 'pno-uccsd(t)', opts=dict(CUT, T_CUT_DO_IJ=1.e3, T_CUT_PRE=1.e3)).kernel()
    assert r.parts['t'] == 0. and r.pair_components['inner_dipole'].sum() < 0.
    for atom, spin in [('H 0 0 0', 1), ('H 0 0 0; H .1 .2 .8', 0)]:
        r = _model(_mf(atom, spin), 'pno-uccsd(t)').kernel()
        _closure(r)
        np.testing.assert_array_equal(r.triples, 0.)
        assert r.parts['t'] == 0.


def test_native_cc_reference_energies():
    # Check the native controls independently of the molecular UHF results.
    rows = [row for row in json.loads(DATA.read_text()) if row['method'] == 'DLPNO-CCSD(T)']
    assert len(rows) == 6
    for row in rows:
        if row['cim']:
            if row['name'] == 'h2o':
                assert row['normal'] and row['subsystems'] == 1
                assert abs(row['final']-row['scf']-row['corr']) < 1.e-10
            else:
                assert not row['normal'] and row['diagnostic'] and 'corr' not in row
            continue
        assert row['normal'] and not row['returncode']
        assert abs(row['final']-row['cc_reference']-row['corr']) < 2.e-9
        assert abs(row['final']-row['scf']-row['delta_scf']) < 1.e-10
        assert abs(row['ccsd']+row['t']-row['corr']) < 2.e-9
        assert row['qro'] == (row['reference'] == 'UHF')
        if row['qro']:
            assert row['cc_reference']-row['scf'] > .004


@pytest.mark.skipif(not _gpus(), reason='needs a GPU')
def test_gpu_projected_triples():
    mf = _mf()
    x = _model(mf, 'pno-uccsd(t)', threshold=0.)
    r = x.kernel()
    opts = dict(c_lmo=[o.lmo for o in x.orb], threshold=0.)
    y = _model(mf.to_gpu(), 'pno-uccsd(t)', **opts)
    for q in (y.kernel(), y.kernel(workers=[0])):
        _closure(q)
        np.testing.assert_allclose(q.triples, r.triples, rtol=0., atol=1.e-10)
        np.testing.assert_allclose(q.pairs, r.pairs, rtol=0., atol=1.e-10)
        assert abs(q.e_corr-r.e_corr) < 1.e-9
