"""Independent determinant, field, derivative and residue checks."""
import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, lib, scf

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('projected triples need numba', allow_module_level=True)

from benchmarks import projected_response as bench
from electrolites import _projected_derivatives as pd
from electrolites import projected_response as pr
from electrolites.projected_triples import ProjectedTriples


FREQ = [0., .04, .2j, .1+.025j, -.1+.025j, .1-.025j, -.1-.025j]


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.fixture(scope='module')
def small():
    return bench.solve(*bench.system('h4'), 'ccsdt')


@pytest.mark.parametrize('method,case,fit', [
    ('cisdt', 'nh2_rohf', None), ('cisdt', 'ch2', 'def2-svp-ri'),
    ('ccsdt', 'h3', None), ('ccsdtq', 'h4', 'def2-svp-ri'),
    ('ccsdtq', 'water', None),
])
def test_complete_spectrum(method, case, fit):
    mf, nf = bench.system(case)
    q = pr.Response(bench.solve(mf, nf, method, fit))
    ref = bench.Full(mf, nf, fit)
    rank = 3 if method == 'cisdt' else None
    energy, dipole, a = ref.spectral(FREQ, rank)
    assert abs(q.e_tot-energy) < 1.e-10
    assert_allclose(q.dipole, dipole, atol=2.e-10, rtol=0)
    r = q.polarizability(FREQ)
    assert r['residual'] < 1.e-10
    assert_allclose(r['alpha'], a, atol=1.e-8, rtol=0)
    assert_allclose(r['isotropic'], a.trace(axis1=1, axis2=2)/3, atol=1.e-8, rtol=0)
    # Both the positions and the absolute intensities must agree.
    p = q.poles()
    _, _, w, d = ref.spectrum(rank)
    assert_allclose(np.repeat(p['energy'], p['multiplicity']), w, atol=1.e-8, rtol=0)
    start = np.cumsum(p['multiplicity'])-p['multiplicity']
    dyads = np.einsum('an,bn->nab', d, d)
    assert_allclose(p['residue'], np.add.reduceat(dyads, start), atol=2.e-8, rtol=0)
    f = np.add.reduceat((2./3)*w*(d*d).sum(axis=0), start)
    assert_allclose(p['oscillator_strength'], f, atol=2.e-8, rtol=0)


@pytest.mark.parametrize('case', ['h6', 'h6_plus', 'nh2_rohf', 'ch2'])
@pytest.mark.parametrize('method', ['cisdt', 'ccsdt', 'ccsdtq'])
def test_finite(case, method):
    fit = 'def2-svp-ri' if case == 'nh2_rohf' else None
    bench.check(case, method, fit=fit, finite=True, poles=case == 'h6')


@pytest.mark.parametrize('case', ['h6', 'h6_plus'])
@pytest.mark.parametrize('method', ['ccsdt', 'ccsdtq'])
def test_double_commutator(case, method):
    calc = bench.solve(*bench.system(case), method)
    op = calc._prepare()
    h, alg = pd.assemble(calc, op, calc.mf.mol.intor('int1e_r'))
    plan = pr.estimate(calc)
    assert plan['splits'] == len(alg.data[0])
    assert op.layout.size > op.layout.rows
    rng = np.random.default_rng(9)
    t, x, y, left = rng.normal(scale=.07, size=(4, op.layout.rows))
    t[0] = x[0] = y[0] = 0.
    z = rng.normal(size=op.layout.size)
    with op.workers():
        assert_allclose(op.hamiltonian(z), h[0] @ z, atol=2.e-12, rtol=0)
        c, f = op.evaluate(t)
        u = op.derivative(c, f, x)
        v, b = alg.transformed(t, h[0])
        j = alg.jacobian(b)
        k = alg.hessian(t, v, b, left)
        assert_allclose(f, b[:, 0], atol=2.e-12, rtol=0)
        assert_allclose(u, j @ x, atol=2.e-12, rtol=0)
        assert_allclose(k, k.T, atol=2.e-12, rtol=0)

        def slope(t):
            return left @ op.derivative(*op.evaluate(t), x)

        step = 1.e-4
        finite = (slope(t+step*y)-slope(t-step*y))/(2*step)
        assert abs(x @ k @ y-finite) < 2.e-9


def test_degenerate():
    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    q = pr.Response(bench.solve(mf, 0, 'ccsdt'))
    s = q.poles()
    assert s['multiplicity'].sum() == len(q.j)
    assert max(s['multiplicity']) >= 3
    i = s['oscillator_strength'].argmax()
    assert s['multiplicity'][i] == 3
    m = s['residue'][i]
    assert_allclose(m, np.eye(3)*m.trace()/3, atol=1.e-10, rtol=0)
    for z in FREQ:
        a = q.polarizability(z)['alpha']
        assert_allclose(a, bench.reconstruct(s, z), atol=2.e-10, rtol=0)
        assert_allclose(a, np.eye(3)*a.trace()/3, atol=1.e-10, rtol=0)


def test_fields_and_c6(small):
    q = pr.Response(small)
    with small.mf.mol.with_common_orig((2., .1, -1.)):
        assert_allclose(pr.Response(small).dipole, q.dipole, atol=1.e-11)
    assert np.isrealobj(pr.polarizability(small, [0., .1, .2j])['alpha'])
    data = q.polarizability(FREQ)
    assert data['backend'] == 'cpu' and data['method'] == 'ccsdt'
    np.testing.assert_array_equal(data['frequency'], FREQ)
    a = data['alpha']
    assert_allclose(a[3], a[6])
    assert_allclose(a[4], a[5])
    assert_allclose(a[3].conj(), a[4])
    p = q.poles()
    w = p['energy']
    f = p['oscillator_strength']
    # Exact integral of the product of the pole expansions.
    exact = 1.5*np.sum(np.outer(f/w, f/w)/(w[:, None]+w))
    assert abs(pr.c6(q, npoints=36)-exact) < 2.e-10
    x = pr.Response(bench.solve(*bench.system('h4'), 'cisdt'))
    assert abs(pr.c6(q, x)-pr.c6(x, q)) < 1.e-11


def test_input_and_storage_checks(small):
    with pytest.raises(TypeError):
        pr.estimate(None)
    with pytest.raises(ValueError, match='converge'):
        pr.Response(ProjectedTriples(small.mf, 'cisdt'))
    with pytest.raises(ValueError, match='supported'):
        pr.estimate(ProjectedTriples(small.mf, 'cc3'))
    for kw in (dict(tol=0.), dict(ground_tol=np.nan), dict(max_memory=np.inf),
               dict(max_memory=True)):
        with pytest.raises(ValueError):
            pr.Response(small, **kw)
    with pytest.raises(MemoryError):
        pr.Response(small, max_memory=1.e-6)
    bad = copy.copy(small)
    bad.amplitudes = small.amplitudes+.001
    with pytest.raises(ValueError, match='ground-state'):
        pr.Response(bad)
    bad = copy.copy(small)
    bad.coupling *= .5
    with pytest.raises(ValueError, match='changed'):
        pr.Response(bad)
    q = pr.Response(small)
    for badfreq in (None, True, [], np.nan, np.inf, '1', [[.1]]):
        with pytest.raises(ValueError, match='frequenc'):
            q.polarizability(badfreq)
    for kw in (dict(group_tol=-.2), dict(imag_tol=np.inf), dict(max_condition=False)):
        with pytest.raises(ValueError):
            q.poles(**kw)
    with pytest.raises(ValueError, match='ill-conditioned'):
        q.poles(max_condition=1.)
    q.j = np.eye(len(q.j))
    q.j[:2, :2] = [[1., .001], [-.001, 1.]]
    with pytest.raises(ValueError, match='complex'):
        q.poles()
    q.j[0, 0] = -1.
    with pytest.raises(ValueError, match='nonpositive'):
        q.poles()
    q.j[:] = 0.
    with pytest.raises(RuntimeError, match='singular'):
        q.polarizability()


@pytest.mark.parametrize('case', ['h6', 'nh2', 'ch2_rohf'])
@pytest.mark.parametrize('method', ['cisdt', 'ccsdt', 'ccsdtq'])
def test_device(case, method):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf, nf = bench.system(case)
    fit = 'def2-svp-ri' if case == 'ch2_rohf' else None
    a = pr.Response(bench.solve(mf, nf, method, fit))
    b = pr.Response(bench.solve(mf, nf, method, fit, 'cuda'))
    assert b.backend == 'cuda' and b.estimate['device_mb'] > 0.
    for name in ('lam', 'j', 'k', 'xi', 'eta'):
        v = getattr(b, name)
        assert isinstance(v, cp.ndarray)
        assert_allclose(getattr(a, name), v.get(), atol=2.e-9, rtol=0)
    assert_allclose(b.dipole, a.dipole, atol=2.e-9, rtol=0)
    assert_allclose(b.polarizability(FREQ)['alpha'], a.polarizability(FREQ)['alpha'],
                    atol=1.e-8, rtol=0)
    if case == 'nh2':
        gpu_ref = pr.Response(bench.solve(mf.to_gpu(), nf, method, fit, 'cuda'))
        assert_allclose(gpu_ref.dipole, a.dipole, atol=2.e-9, rtol=0)
        assert_allclose(gpu_ref.polarizability(.2j)['alpha'],
                        a.polarizability(.2j)['alpha'], atol=2.e-8, rtol=0)
    if case == 'h6':
        assert_allclose(b.poles()['residue'], a.poles()['residue'], atol=2.e-8, rtol=0)


@pytest.mark.parametrize('case', ['h4', 'h6', 'h6_plus', 'nh2', 'ch2', 'water'])
@pytest.mark.parametrize('method', ['ccsdt', 'cisdt'])
def test_native(case, method):
    import json
    from hashlib import sha256
    from benchmarks import projected_properties_orca as native

    rows = json.loads(native.DATA.read_text())['runs']
    jobs = [j for j in native.jobs() if j[:2] == (case, method)]
    assert jobs
    for j in jobs:
        row = rows[native.key(*j)]
        assert row['input_sha256'] == sha256(native.deck(*j).encode()).hexdigest()
        if 'unavailable' in row:
            assert row['unavailable'] == '1rdm' and method == 'cisdt' and j[2] == 'RHF'
            assert 'energy' not in row
            continue
        de, dmu = native.compare(row, 'cpu')
        assert de < 5.e-9 and dmu < 5.e-8


def test_archive_scope():
    import json
    from collections import Counter
    from benchmarks import projected_properties_orca as native

    rows = json.loads(native.DATA.read_text())['runs']
    assert set(rows) == {native.key(*j) for j in native.jobs()}
    assert Counter(row.get('unavailable') for row in rows.values()) == {
        None: 18, 'gradient': 18, '1rdm': 3, 'lambda': 9,
    }
    assert all(('unavailable' in row) != ('gradient' in row) for row in rows.values())
