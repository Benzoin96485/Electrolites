"""Class A operator, direct FCI and ORCA 7.0.0 permutation controls."""
import itertools
import json

import numpy as np
import pytest
from pyscf import fci

from benchmarks import caspt2k_ituv as model
from benchmarks import caspt2k_order as order
from benchmarks import caspt2k_reference as fixed
from electrolites import mrpt2_ref as det
from electrolites.caspt2k import CASPT2K


def checkpoint(key):
    record = json.loads(fixed.ARCHIVE.read_text())[key]
    _, _, case, states = next(x for x in fixed.cases() if x[0] == key)
    return fixed.reference(case, record['columns']), states[0]


def test_direct_operators():
    """Apply the whole one-body operator to explicit determinants first."""
    mc, native = checkpoint('ch2_sto')
    pt = model.solve(mc)
    n, nc = mc.ncas, mc.ncore
    mo = pt.mo_coeff.copy()
    mo[:, nc:nc+n] = mc.mo_coeff[:, nc:nc+n]
    # The mixed control copies a triangle in the original active basis.
    ci = fci.addons.transform_ci_for_orbital_rotation(pt.ci, n, mc.nelecas, pt.fit_rotation)
    ref = det.Reference(mc.mol, mo, ci, nc, n, mc.nelecas)
    sp = det.FullSpace(n, mc.nelecas)
    fp, fm = ref.koopmans_fock()
    s, b, v = ref.build('caspt2k')
    kw = dict(thresh=1.e-6, scaled=False)

    def direct():
        w = det.orthonormal_basis(s['A'], **kw)
        minimum = np.linalg.eigvalsh(w.T @ b['A', 'A'] @ w).min()
        a = det.solve(s, b, v, coupled=False, **kw)[1]['A']
        corr = det.solve(s, b, v, **kw)[0]
        return np.array([minimum, a, corr])

    np.testing.assert_allclose(direct(), model.summary(pt), rtol=0., atol=1.e-9)
    assert pt.class_a_lower_bound > 1.
    assert pt.min_denominator['A'] >= pt.class_a_lower_bound-1.e-9

    def pairs(x):
        return np.array([sp.apply(u, v, x) for u, v in itertools.product(range(n), repeat=2)])

    # Three spin-free excitations, evaluated on explicit alpha/beta strings
    # in the input frame, without any transition RDM or six-index rotation.
    lhs = pairs(ci).reshape(n*n, -1)
    rhs = pairs(sp.apply_1e(fp-fm, ci))
    delta = np.empty((n, n*n, n, n*n))
    for i, j in itertools.product(range(n), repeat=2):
        delta[i, :, j, :] = lhs @ sp.apply(j, i, rhs).reshape(n*n, -1).T
    delta = delta.reshape(n**3, n**3)
    assert np.max(abs(delta-delta.T)) > .08
    ranks = np.array([u*n*n+t*n+v for t, u, v in itertools.product(range(n), repeat=3)])
    copied = np.where(ranks[:, None] >= ranks, delta, delta.T)
    b['A', 'A'] += np.kron(np.eye(nc), copied)
    mixed = model.solve(mc, method='lower')
    np.testing.assert_allclose(direct(), model.summary(mixed), rtol=0., atol=1.e-9)
    target = [native['min_den_a'], native['class_d']['V1_i'], native['e2']]
    np.testing.assert_allclose(direct(), target, rtol=0., atol=1.e-8)
    for which in ('average', 'upper'):
        control = model.solve(mc, method=which)
        assert abs(control.min_denominator['A']-target[0]) > .001
        assert abs(control.e_corr-target[2]) > 3.e-5


@pytest.mark.parametrize('key', ['ch2_22', 'ch2_22dz'])
def test_high_spin_trace(key):
    """One active alpha electron per orbital collapses the extra term to a trace."""
    mc, native = checkpoint(key)
    p = model.solve(mc)
    shift = np.trace(p.fock_plus-p.fock_minus)
    assert shift > 1.
    assert abs(p.min_denominator['A']+shift-native['min_den_a']) < 1.e-8
    assert abs(p.e_class_d['A']) < 1.e-12


def test_bound_lifetime():
    mc, _ = checkpoint('ch2_sto')
    p = CASPT2K(mc)
    p.backend, p.verbose = 'cpu', 0
    assert p.class_a_lower_bound is None
    p.kernel()
    unshifted = p.class_a_lower_bound
    p.shift = .2
    p.kernel()
    assert abs(p.class_a_lower_bound-unshifted) < 1.e-10
    p.treg = -1.
    with pytest.raises(ValueError, match='treg'):
        p.kernel()
    assert p.class_a_lower_bound is None
    p.treg, p.nfrozen = .01, mc.ncore
    p.kernel()
    assert 'A' not in p.min_denominator and p.class_a_lower_bound is None


def test_twelve_states():
    rows = list(model.replay())
    assert len(rows) == 12
    assert all(r['physical'][0] >= r['bound']-1.e-6 for r in rows)
    assert sum(r['mixed'][0] < r['bound']-1.e-4 for r in rows) == 10
    errors = np.abs([r['mixed']-r['target'] for r in rows])
    assert np.all(errors.max(axis=0) < [2.e-3, 1.e-7, 1.e-7])
    warnings = np.concatenate([r['warnings'] for r in rows])
    assert len(warnings) == 20
    assert np.max(abs(warnings)) < 2.e-3


def test_algorithm_and_regularization():
    records = json.loads(order.ARCHIVE.read_text())
    rows = list(order.controls(records))
    assert len(rows) == 10
    assert all(np.max(abs(error[1:])) < 1.e-8 for _, _, _, error in rows)
    for option in ('TReg 0.10', 'TReg 0.001', 'TReg 1e-6'):
        values = [t[2] for _, key, t, _ in rows if key == option]
        assert len(values) == 2 and np.ptp(values) > 1.e-3


@pytest.mark.parametrize('name', order.CASES)
def test_signed_permutations(name):
    records = json.loads(order.ARCHIVE.read_text())
    item = records[name]['results']
    for method in order.METHODS:
        cases = [item[order.label(method, p, '')] for p in order.ORDERS]
        assert np.ptp([x['e_ref'] for x in cases]) < 1.e-10
        for cls in 'BCDEFGH':
            assert np.ptp([x['diagonal'][cls] for x in cases]) < 1.e-9
        width = np.ptp([x['e2'] for x in cases])
        if method.endswith('K'):
            assert width > (.007 if name == 'ch2' else 8.e-5)
        else:
            assert width < 1.e-10
    rows = list(order.replay(records, name, orders=('0123', '3210')))
    for key in ('plain', 'physical', 'mixed'):
        result, target = map(np.array, zip(*[(x, y) for _, k, x, y in rows if k == key]))
        if key != 'physical':
            np.testing.assert_allclose(result, target, rtol=0., atol=3.e-8)
        if key != 'mixed':
            np.testing.assert_allclose(result[0], result[1], rtol=0., atol=1.e-10)
