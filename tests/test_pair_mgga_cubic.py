"""Independent checks at the two-electron kinetic-energy boundary."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import pair_mgga_cubic as bench
from electrolites import multipole, scf_raman
from electrolites._paired_raman import _pullback
from electrolites._paired_tau import virtual_jump


def test_pullback():
    """Check all three orders using a scalar cubic along straight density paths."""
    rng = np.random.default_rng(522)
    x, a, d = rng.normal(size=(3, 5, 18))
    x[0] = np.abs(x[0])+1.
    x[4] = (x[1:4]**2).sum(axis=0)/(8*x[0])
    dot = (a*x).sum(axis=0)
    e = dot**3
    v = 3*dot**2*a
    f = 6*dot*np.einsum('ig,jg->ijg', a, a)
    k = 6*np.einsum('ig,jg,kg->ijkg', a, a, a)
    _, v, f, k = _pullback(x, (e, v, f, k), 3, np)
    # Independent series for g(t)² / n(t), then cube the linear functional.
    q = np.zeros((4, len(dot)))
    for i in range(3):
        q[i] = sum((r[1:4]*s[1:4]).sum(axis=0) for j, r in enumerate([x, d])
                   for l, s in enumerate([x, d]) if j+l == i)
    for i in range(4):
        q[i] = (q[i]/8-(d[0]*q[i-1] if i else 0.))/x[0]
    terms = a[4]*q
    terms[0] += (a[:4]*x[:4]).sum(axis=0)
    terms[1] += (a[:4]*d[:4]).sum(axis=0)
    p, r, s, t = terms
    assert_allclose((v*d).sum(axis=0), 3*p**2*r, atol=1.e-11)
    assert_allclose(np.einsum('ijg,ig,jg->g', f, d, d), 6*(p**2*s+p*r**2), atol=1.e-11)
    assert_allclose(np.einsum('ijkg,ig,jg,kg->g', k, d, d, d),
                    6*(3*p**2*t+6*p*r*s+r**3), atol=1.e-10)
    assert not v[4].any() and not f[4].any() and not k[4].any()


@pytest.mark.parametrize('name', ['na', 'h3', 'j', 'jk', 'vacuum', 'exchange', 'correlation', 'scan'])
def test_displaced_response(name):
    row = bench.check(name)
    assert row['derivative'] < 5.e-7
    assert row['translation'] < 1.e-8 and row['beta_symmetry'] < 1.e-8
    assert row['polarizability'] < 5.e-7
    assert row['beta'] < 5.e-4 and row['beta_finite'] < 5.e-4


def test_mixed_dipole_displacements():
    row = bench.check('na', h=.002, field=.00018)
    assert row['derivative'] < 2.e-5


def test_multipoles_and_immutability():
    mf = bench.pair.solve('j')
    ni, fit = mf._numint, mf.with_df
    original = [x.copy() for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.make_rdm1())]
    summary = dict(mf.scf_summary)
    data = scf_raman.raman_response(mf)
    mp = multipole.polarizability(mf, tau='dobson')
    beta = multipole.hyperpolarizability(mf, block_size=539)
    assert_allclose(data['polarizability'], mp['dipole_dipole'], atol=1.e-8, rtol=0.)
    assert_allclose(data['hyperpolarizability'], beta, atol=1.e-8, rtol=0.)
    assert_allclose(mp['velocity'], multipole.velocity_polarizability(mf, tau='dobson')['velocity'],
                    atol=1.e-8, rtol=0.)
    for x, y in zip((mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.make_rdm1()), original):
        np.testing.assert_array_equal(x, y)
    assert mf._numint is ni and mf.with_df is fit and mf.scf_summary == summary


def test_uks_guard():
    pair = bench.unrestricted('pair')
    assert virtual_jump(pair) > 1.e-5
    for fun in (multipole.polarizability, multipole.hyperpolarizability,
                multipole.velocity_polarizability, scf_raman.raman_response):
        with pytest.raises(NotImplementedError, match='tau_W'):
            fun(pair)
    smooth = bench.unrestricted('pair', 'r2scan')
    assert virtual_jump(smooth) < 1.e-8
    assert np.isfinite(multipole.hyperpolarizability(smooth)).all()


@pytest.mark.parametrize('name', ['h3', 'nh2'])
def test_unrestricted_open_shell(name):
    row = bench.open_shell(name, .001)
    assert row['polarizability'] < 1.e-7 and row['beta'] < 1.e-7
    assert row['beta_finite'] < 1.e-4


def test_reduced_gap_is_private():
    from electrolites import _vcd
    from tests.test_two_electron_tpss import reference

    levels = [.2, -.3001, .3, .8]
    f = np.diag([.2, -.3, .3, .8])
    obj = reference(f, levels)
    orig_c, orig_e = obj.mo_coeff, obj.mo_energy
    assert _vcd._pair_virtuals(obj, 'MGGA', np, None) == 0.
    assert obj.mo_coeff is orig_c and obj.mo_energy is orig_e
    assert _vcd._pair_virtuals(obj, 'MGGA', np, None, align_occupied=True) == 0.
    np.testing.assert_array_equal(obj.mo_energy, f.diagonal())
    np.testing.assert_array_equal(orig_e, levels)
    assert obj.mo_coeff is orig_c
