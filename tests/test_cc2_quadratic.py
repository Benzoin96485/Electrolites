"""Fixed-orbital CC2 electric quadratic response and analytic frequency derivatives."""
import itertools

import numpy as np
import pytest
from pyscf import dft, lib

from benchmarks import cc2_quadratic as bench
from electrolites import cc2_quadratic as qr
from electrolites.cc2_quadratic import hyperpolarizability as beta
from electrolites.cc2_quadratic import polarizability_derivative as slope
from electrolites.cc2_response import CC2
from electrolites.cc_triples import IterativeCC


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.fixture(scope='module')
def tiny():
    return bench.dense('h4')[:2]


@pytest.mark.parametrize('name,fit', [('h4', None), ('water', 'def2-svp-ri'),
                                       ('nh2', None), ('ch2', 'def2-svp-ri')])
def test_independent_determinants(name, fit):
    q, d, _ = bench.dense(name, fit)
    result = beta(q, bench.PAIRS)
    target = np.stack([d.beta(*p) for p in bench.PAIRS])
    assert abs(result['beta']-target).max() < 2.e-7
    assert abs(q.e_tot-d.e_tot) < 2.e-10
    term = bench.third_terms(q, d)
    assert abs(term['singles']-term['commutator_singles']) < 1.e-9
    assert abs(term['doubles']-term['commutator_doubles']) < 1.e-9
    if name == 'h4':
        assert term['singles'] < -4.e-4
    assert result['solver'] == 'direct' and result['backend'] == 'cpu'
    assert max(result[k] for k in ('residual', 'adjoint_residual', 'amplitude_residual')) < 1.e-9


@pytest.mark.parametrize('name,fit', [('h4', None), ('nh2', 'def2-svp-ri')])
def test_finite_field(name, fit):
    q, d, _ = bench.dense(name, fit)
    r = bench.fields(q, d, full=name == 'h4')
    errors = np.array(r['alpha_error'])
    assert np.all(errors[1] < .28*errors[0])
    assert errors[-1].max() < 5.e-6
    assert r['energy_error'][-1] < 2.e-5


def test_one_electron_sum_over_states():
    mf = bench.atom_pair()
    old = mf.mo_coeff.copy()
    q = CC2(mf)
    assert q.cc.direct.b.shape[1] == 0
    points = [*bench.PAIRS, (.11, -.11), (-.12+.02j, .07-.012j)]
    b = beta(q, points, derivatives=True)
    a = slope(q, [u for u, _ in points])
    assert abs(a['alpha']-q.polarizability([u for u, _ in points])['alpha']).max() < 2.e-11
    tensors = b['beta'], b['dbeta_du'], b['dbeta_dv'], a['alpha'], a['dalpha_dz']
    for i, pair in enumerate(points):
        for observed, target in zip(tensors, bench.one_electron(mf, *pair)):
            assert abs(observed[i]-target).max() < 2.e-9
    assert np.array_equal(old, mf.mo_coeff)


def test_independent_frequency_differences(tiny):
    q, d = tiny
    r = bench.slopes(q, d)
    for values in r['errors'].values():
        e = np.asarray(values)
        assert np.all(e[:, 1] < .28*e[:, 0])
        assert e[:, 2].max() < 2.e-8


def test_permutation_chain_rule_and_signed_axes(tiny):
    q, _ = tiny
    u, v = .125+.03125j, .0625+.015625j
    z = np.array([-u-v, u, v])
    orders = list(itertools.permutations(range(3)))
    pairs = [z[list(p)][1:] for p in orders]
    b = beta(q, [*pairs, -pairs[0], pairs[0].conj(), -pairs[0].conj()], derivatives=True)
    assert b['unique_triples'] == 1
    assert np.allclose(b['output_frequency'], b['frequency'].sum(axis=1))
    for i, p in enumerate(pairs):
        c = beta(q, p, derivatives=True)
        for key in ('beta', 'dbeta_du', 'dbeta_dv'):
            assert abs(b[key][i]-c[key]).max() < 1.e-10
    for key in ('beta', 'dbeta_du', 'dbeta_dv'):
        t = b[key]
        sign = 1 if key == 'beta' else -1
        assert np.array_equal(t[-3], sign*t[0])
        assert np.array_equal(t[-2], t[0].conj())
        assert np.array_equal(t[-1], sign*t[0].conj())
    c = beta(q, [(.12j, .07j), (.04, .04)], derivatives=True)
    assert np.isrealobj(c['beta'])
    assert abs(c['dbeta_du'][0].real).max() < 1.e-14
    assert abs(c['dbeta_du'][0].imag).max() > .01
    assert abs(c['dbeta_du'][1]-c['dbeta_dv'][1].swapaxes(1, 2)).max() < 1.e-11
    assert abs(c['beta'][1]-c['beta'][1].swapaxes(0, 1)).max() > 1.e-5
    assert abs(c['beta'][1]-c['beta'][1].swapaxes(1, 2)).max() < 1.e-11
    a = slope(q, [0., u, -u, u.conjugate(), -u.conjugate(), .1j, -.1j])['dalpha_dz']
    assert abs(a[0]).max() < 1.e-12
    assert abs(a[1]+a[2]).max() == 0.
    assert abs(a[1]-a[3].conj()).max() == 0.
    assert abs(a[1]+a[4].conj()).max() == 0.
    assert abs(a[-1]+a[-2]).max() < 1.e-11


@pytest.mark.parametrize('name', ['h4', 'nh2'])
def test_left_source_and_curvature(name):
    mf = bench.reference(name)
    q = CC2(mf, frozen=bench.CASES[name][3])
    c, d = q.cc, q.cc.direct
    rng = np.random.default_rng(839)

    def perturb():
        n, m = len(d.a), len(d.c)
        return d._unpack(rng.normal(size=n)+1j*rng.normal(size=n),
                         rng.normal(size=m)+1j*rng.normal(size=m))

    x, y = perturb(), perturb()
    tx, ty = c.tangent(x), c.tangent(y)
    k = c.second(tx, ty)
    a = qr._Direction(c, x, None)
    b = qr._Direction(c, y, None)
    r = qr._pair(c, a, b)[0]
    assert abs(qr._dot(tx[3], y[0])+qr._inner(r, (c.l1, c.l2))-k) < 2.e-12
    for v in [None, *q.ops]:
        source = qr._Direction(c, x, v).source(c)
        expected = k+(0. if v is None else c.eta(v, y))
        assert abs(qr._inner(source, y)-expected) < 2.e-12


def test_direct_krylov_and_closed_shell_limit():
    mf = bench.reference('water')
    points = [(0., 0.), (.075+.025j, .05+.012j)]
    a = beta(mf, points, frozen=1, derivatives=True)
    b = beta(mf.to_uhf(), points, frozen=1, solver='krylov', derivatives=True)
    for key in ('beta', 'dbeta_du', 'dbeta_dv'):
        assert abs(a[key]-b[key]).max() < 2.e-7
    assert b['solver'] == 'krylov'
    assert b['residual'] < 1.e-9


def test_poles_and_bare_doubles():
    mf = bench.reference('h4')
    q = CC2(mf)
    root = IterativeCC(mf, 'cc2').run().excitation_energies(1, conv_tol=1.e-11)[0][0]
    for pair in ((root, 0.), (root/2, root/2)):
        with pytest.raises(RuntimeError, match='pole|singular'):
            beta(q, pair)
    p = beta(q, ((root+.005j)/2,)*2, derivatives=True)
    assert abs(p['beta']).max() > 100 and abs(p['dbeta_du']).max() > 1.e4
    # A nondegenerate bare doubles gap is handled by the bordered solve.
    g = q.cc.direct.gap
    b = beta(q, (g.min(), .014), derivatives=True)
    assert not b['unfolded_shifts'] and b['residual'] < 1.e-9
    # The sixfold bare block has an undriven null space. Test its limiting
    # derivative against two independent displacements of a dense reference.
    w = g[0]
    assert (abs(g-w) < 1.e-10).sum() == 6
    b = beta(q, (w, .014), derivatives=True)
    assert w in b['unfolded_shifts'] and q.cc.direct is not None
    ref = bench.Quadratic(mf)
    diff = [(ref.beta(w+h, .014)-ref.beta(w-h, .014))/(2*h) for h in (2.e-7, 1.e-7)]
    estimate = (4*diff[1]-diff[0])/3
    assert abs(b['dbeta_du']-estimate).max()/abs(estimate).max() < 2.e-6


def test_single_pair_and_guards(tiny):
    q, _ = tiny
    b = beta(q)
    assert b['beta'].shape == (3,)*3 and np.isrealobj(b['beta'])
    assert 'dbeta_du' not in b
    a = beta(q, [(0., 0.)], derivatives=True)
    assert a['beta'].shape == (1, 3, 3, 3)
    assert not np.any(a['dbeta_du']) and not np.any(a['dbeta_dv'])
    assert np.isrealobj(slope(q, .05)['dalpha_dz'])
    for bad in (False, 1., [], [1.], [[1.]], ['a', 'b'], [0., np.inf], [1.e308, 1.e308]):
        with pytest.raises(ValueError, match='frequencies'):
            beta(q, bad)
    with pytest.raises(ValueError, match='frequency'):
        slope(q, np.inf)
    with pytest.raises(ValueError, match='derivatives'):
        beta(q, derivatives='.1')
    with pytest.raises(ValueError, match='constructing'):
        beta(q, solver='direct')
    with pytest.raises(MemoryError):
        beta(bench.reference('h4'), max_memory=.00001)
    with pytest.raises(ValueError, match='Hartree'):
        beta(dft.RKS(bench.reference('h4').mol))


def test_charged_rotation_and_translation():
    from benchmarks._ccsd_quadratic_determinants import hydrogen
    mf, rot = hydrogen(spin=1)
    shifted, _ = hydrogen(spin=1, displaced=True)
    pair = (.056+.023j, .031+.019j)
    a, b = [beta(x, pair, derivatives=True) for x in (mf, shifted)]
    for k in ('beta', 'dbeta_du', 'dbeta_dv'):
        t = np.einsum('ia,jb,kc,abc->ijk', rot, rot, rot, a[k])
        assert abs(t-b[k]).max()/abs(t).max() < 2.e-7
