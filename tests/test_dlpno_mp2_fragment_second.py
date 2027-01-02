"""Coupled RHF fragment MP2 derivatives through second order."""
from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import dlpno_fragment_gradient as grad
from benchmarks import dlpno_mp2_second as bench
from benchmarks.dlpno_mp2_fragment_second import check, direction, fld
from electrolites import dlpno_field, mp2_hessian, mp2_polar, mp2_vcd


def assert_ledger(h):
    for arrays, aggregate in [(h.pair_gradients, h.gradients), (h.pair_components, h.components)]:
        assert set(arrays) == {'sc_lmp2', 'lmp2_iter', 'pno_trunc', 'dipole'}
        for name, x in arrays.items():
            assert not x[np.tril_indices(len(x), -1)].any()
            assert_allclose(x.sum(axis=(0, 1)), aggregate[name], rtol=0., atol=2.e-10)
    assert_allclose(h.pair(1, 0).total, h.pair(0, 1).total)
    assert_allclose(h.pair(1, 0).gradient, h.pair(0, 1).gradient)
    with pytest.raises(ValueError, match='index'):
        h.pair(0, -1)


def test_canonical_ir():
    mf = bench.system(basis='sto-3g', fitted='J')
    parent = bench.solve(mf, dict(bench.FULL, fragments=[[0, 1], [2]]))
    z = dlpno_field.infrared(parent, resolve_pairs=True)
    assert_ledger(z['response'])
    # Cross the shared directional driver with and without per-pair outputs.
    d = np.zeros((2, mf.mol.natm, 3))
    d[0, 1, 2] = 1.
    f = np.array([[0., 0., 0.], [0., 1., 0.]])
    spin = mp2_hessian.directional(mf, d, fields=f, frozen=1, auxbasis=bench.AUX)
    assert_allclose(spin['hessian'][0, 1], -z['apt'][1, 2, 1], atol=1.e-9, rtol=0.)
    ref = mp2_vcd.kernel(mf, frozen=1, auxbasis=bench.AUX)
    pol = mp2_polar.polarizability(mf, frozen=1, auxbasis=bench.AUX)
    for k in ('hessian', 'gradient', 'apt', 'dipole'):
        assert_allclose(z[k], ref[k], atol=1.e-8, rtol=0.)
    for k in ('frequency', 'ir_intensity'):
        assert_allclose(z[k], ref['length'][k], atol=2.e-6, rtol=0.)
    assert_allclose(z['polarizability'], pol['polarizability'], atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('case', ['trimer', 'helium'])
def test_displaced(case):
    result = check(case)
    assert np.max(result['delta'][0]) < 1.e-7
    assert np.max(result['delta'][1]) < 2.e-8
    assert result['stationary_error'] < 2.e-9
    assert result['second_residual'] < 1.e-8


@pytest.mark.parametrize('gpu', [False, True], ids=['host', 'gpu'])
def test_partial_spaces(gpu):
    if gpu:
        from test_dlpno_mp2_second import _device
        _device()
    m, opts = grad.problem('trimer')
    parent = grad.solve(m, opts, driver='gpu' if gpu else 'cpu')
    s = fld.solver(parent)
    plan = s.fragment_plan
    before = deepcopy(plan.pair_terms)
    op, _, _ = fld.perturbation(m, 'ao')
    backend = 'cupy' if gpu else 'numpy'
    h = dlpno_field.hessian(parent, [op, s.mf.get_ovlp()], resolve_pairs=True, backend=backend)
    assert_ledger(h)
    assert np.max(abs(h.total[:, 1])) < 2.e-9
    for name, key in [('sc_lmp2', (1, 2)), ('dipole', (0, 2)), ('lmp2_iter', (0, 1)),
                      ('pno_trunc', (0, 0))]:
        assert abs(h.pair_components[name][key][0, 0]) > 1.e-12
        slope = dlpno_field.kernel(parent, pair=key, term=name).contract(op)
        assert_allclose(h.pair(*key).gradients[name][0], slope, atol=1.e-9)
        assert_allclose(before[name], plan.pair_terms[name], atol=0., rtol=0.)
    assert not h.pair(2, 2).total.any()
    assert 'second_residual' in h.diagnostics[0]['mp2']
    fast = dlpno_field.hessian(parent, op)
    assert 'second_residual' not in fast.diagnostics[0]['mp2']
    assert_allclose(fast.total[0, 0], h.total[0, 0], atol=1.e-9, rtol=0.)
    with pytest.raises(ValueError, match='resolve_pairs'):
        fast.pair(1, 1)
    dr = direction(m)
    x = dlpno_field.nuclear_hessian(parent, dr, backend=backend, resolve_pairs=True)
    assert_ledger(x)
    ref = dlpno_field.nuclear_hessian(parent, dr)
    assert_allclose(ref.total, x.total, atol=1.e-9, rtol=0.)


def test_all_hf():
    m, opts = grad.problem('trimer')
    opts['pair_levels'] = {(a, b): 'hf' for a in range(3) for b in range(a, 3)}
    parent = grad.solve(m, opts)
    h = dlpno_field.hessian(parent, m.intor('int1e_r', comp=3)[0], resolve_pairs=True)
    assert_ledger(h)
    assert_allclose(h.components['reference'], h.total)
    assert all(not x.any() for x in h.pair_components.values())


def test_bad_ledger_and_no_partition():
    mf = bench.system(basis='sto-3g')
    op = mf.get_ovlp()
    d = bench.solve(mf, bench.TRUNC)
    with pytest.raises(ValueError, match='fragment parent'):
        dlpno_field.hessian(d, op, resolve_pairs=True)
    with pytest.raises(ValueError, match='boolean'):
        dlpno_field.hessian(d, op, resolve_pairs='false')
    m, opts = grad.problem('trimer')
    d = grad.solve(m, opts)
    terms = d.fragment_plan.pair_terms['dipole']
    terms[0, 0] += .01
    terms[0, 2] -= .01
    with pytest.raises(RuntimeError, match='fragment energies'):
        dlpno_field.hessian(d, d.mf.get_ovlp())
    loc = grad.solve(m, opts, driver='local_cpu')
    with pytest.raises(NotImplementedError, match='dense'):
        dlpno_field.hessian(loc)
