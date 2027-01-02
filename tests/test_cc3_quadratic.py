"""CC3 quadratic response against full CI, commutators and field derivatives."""
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf

sys.path.insert(0, str(Path(__file__).parent))
from test_cc_triples import CHAIN, WATER, _run                    # noqa: E402
from test_cc3_response import FIVE, Reference                     # noqa: E402

from electrolites.cc3_quadratic import _Quadratic, hyperpolarizability   # noqa: E402
from electrolites.cc3_response import CC3                         # noqa: E402

FOUR = '; '.join(CHAIN.split('; ')[:4])
PAIRS = [(0., 0.), (.05, .08), (.1, -.1), (.1j, .05j), (.04+.02j, .07)]
UNIT = np.array([[1., 2., -2.], [2., 1., 2.], [-2., 2., 1.]])/3


class InField(Reference):
    """The determinant-space equations with a static field of zeroth order."""
    base = None

    def lagrangian(self, t, field=None):
        if self.base is not None:
            field = self.base if field is None else self.base+field
        return super().lagrangian(t, field)

    def alphas(self, base, freqs):
        self.base = base
        self.prepare()
        zero = self.lagrangian(self.t)[1]
        self.xi = [x-zero for x in self.xi]
        return np.array([self.alpha(w) for w in freqs])


def mixed(ref, *legs, h=.05):
    """Mixed derivative of (E, R) along (field, amplitudes) of each leg.

    One complex step. The others are differences, exact through fourth order.
    """
    out = 0.
    (f0, x0), rest = legs[0], legs[1:]
    for c in product(((1, 2/3), (-1, -2/3), (2, -1/12), (-2, 1/12)), repeat=len(rest)):
        t, f, w = ref.t+1e-30j*x0, 1e-30j*f0, 1.
        for (n, a), (g, y) in zip(c, rest):
            t, f, w = t+n*h*y, f+n*h*g, w*a/h
        e, r = ref.lagrangian(t, f)
        out = out+w*np.r_[e, r].imag*1e30
    return out


def second_order_beta(ref, units, u, v):
    """Beta along three unit vectors with second-order amplitudes, explicit T3.

    This uses other response equations than the module: no multiplier response.
    """
    left, one = np.r_[1., ref.lam], np.eye(len(ref.t))
    fields = [np.tensordot(a, ref.fields, 1) for a in units]
    xi = [np.tensordot(a, ref.xi, 1) for a in units]
    total = 0.
    for sign in (1, -1):
        w = sign*np.array([-u-v, u, v])
        legs = [(f, -np.linalg.solve(ref.jac-z*one, x)) for f, x, z in zip(fields, xi, w)]
        total += left @ mixed(ref, *legs)
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            r = mixed(ref, legs[b], legs[c])[1:]
            x = -np.linalg.solve(ref.jac-(w[b]+w[c])*one, r)
            total += left @ mixed(ref, legs[a], (0*ref.H, x))
    return -.5*total


def full_ci(ref, u, v):
    """Sum over all states for the ground state."""
    e, c = np.linalg.eigh(ref.ham)
    w = e-e[0]
    d = [-(c.T @ x @ c) for x in ref.fields]
    d = [x-x[0, 0]*np.eye(len(x)) for x in d]
    z, out = (-u-v, u, v), np.zeros((3, 3, 3), complex)
    for p in permutations(range(3)):
        for index in product(range(3), repeat=3):
            a, b, c = (d[index[n]] for n in p)
            out[index] += (a[0, 1:]/(w[1:]+z[p[0]])) @ b[1:, 1:] @ (c[1:, 0]/(w[1:]-z[p[2]]))
    return out


@pytest.fixture(scope='module')
def four():
    return CC3(_run(FOUR), tol=1e-10)


@pytest.fixture(scope='module')
def five():
    return CC3(_run(FIVE, kind='uhf', spin=1), tol=1e-10)


@pytest.fixture(scope='module')
def six():
    return CC3(_run(CHAIN), tol=1e-10)


def test_two_electrons():
    calc = CC3(_run('H 0 0 0; H 0 .3 .8; H .5 -.4 .9', basis='6-31g', charge=1), tol=1e-10)
    ref, got = Reference(calc), hyperpolarizability(calc, PAIRS)
    assert got['residual'] < 1e-9
    for (u, v), b in zip(PAIRS, got['beta']):
        assert_allclose(b, full_ci(ref, u, v), atol=1e-8)


def test_field_derivatives(five):
    """A radical: polarizabilities and energies re-solved in a static field."""
    freqs = [0., .07]
    beta = hyperpolarizability(five, [(w, 0.) for w in freqs])['beta']
    ref, axis, slopes = InField(five), 2, []
    x, energies = ref.fields[axis], []
    for h in (2e-3, 4e-3):
        a = []
        for s in (1, -1):
            a.append(ref.alphas(s*h*x, freqs))
            energies.append(ref.e)
        slopes.append((a[0]-a[1])/(2*h))
    assert_allclose((4*slopes[0]-slopes[1])/3, beta[..., axis], atol=2e-7)
    ref.base = None
    third = []
    for h in (4e-3, 8e-3):
        e = [ref.ground(n*h*x, ref.t)[0] for n in (2, 1, -1, -2)]
        third.append(-(e[0]-2*e[1]+2*e[2]-e[3])/(2*h**3))
    assert abs((4*third[0]-third[1])/3-beta[0, axis, axis, axis]) < 1e-5


@pytest.mark.parametrize('name, u, v', [('five', .08, -.03), ('six', .06, .06)])
def test_second_order_amplitudes(name, u, v, request):
    """Three different operators and frequencies, all triples explicit."""
    calc = request.getfixturevalue(name)
    ref = Reference(calc).prepare()
    b = hyperpolarizability(calc, (u, v))['beta']
    got = np.einsum('ijk,i,j,k', b, *UNIT)
    assert abs(got-second_order_beta(ref, UNIT, u, v)) < 1e-7


def test_gradient_is_second_derivative(five):
    """The program transposed along a perturbation, with triples and field."""
    eq, s, left = five.eq, five.space, five.solve_lambda()
    rng, w = np.random.default_rng(1), .13
    x, y = (s.clean(rng.normal(size=s.diag.size)) for _ in range(2))
    leg = eq.leg(w, s.unpack(x), five.fields[1])
    got = s.pack(eq.gradient(left, leg)) @ y
    assert abs(got-eq.second(left, leg, [eq.leg(-w, s.unpack(y))])[0]) < 1e-10


def test_ccsd():
    """Without triples: the CCSD module, frozen core."""
    from electrolites.ccsd_quadratic import hyperpolarizability as reference
    mf = _run(WATER)
    mycc = cc.CCSD(mf, frozen=1).run(conv_tol=1e-13, conv_tol_normt=1e-9, max_cycle=200)
    mycc.solve_lambda()
    calc = CC3(mf, 'ccsd', frozen=1, tol=1e-9)
    points = [(.06, .05), (.03+.01j, .05)]
    a, b = hyperpolarizability(calc, points), reference(mycc, points, tol=1e-9)
    assert_allclose(a['beta'], b['beta'], atol=2e-6)
    for k in ('frequency', 'output_frequency'):
        assert_allclose(a[k], b[k])


def test_closed_shell_and_symmetry(four):
    """UHF, permutation of the pairs, Kleinman symmetry, single pair layout."""
    pair = (.05, .08)
    b = hyperpolarizability(four, pair)['beta']
    u = hyperpolarizability(_run(FOUR, kind='uhf'), pair, tol=1e-10)['beta']
    assert_allclose(u, b, atol=5e-8)
    # New objects, so that the relation is not applied by the cache.
    for swapped, axes in (((.08, .05), (0, 2, 1)), ((-.13, .08), (1, 0, 2))):
        c = hyperpolarizability(four, swapped)
        assert c['beta'].shape == (3, 3, 3)
        assert_allclose(c['beta'].transpose(axes), b, atol=1e-8)
    # The static tensor is symmetric by construction. At small frequencies
    # the asymmetry and the distance to it must vanish quadratically.
    static, *low = hyperpolarizability(four, [(0., 0.), (.01, .02), (.02, .04)])['beta']
    for f in (lambda x: x-x.transpose(1, 0, 2), lambda x: x-x.transpose(0, 2, 1),
              lambda x: x-static):
        small, large = (np.linalg.norm(f(x)) for x in low)
        assert 1e-6 < small < .05 and abs(large/small-4) < .1


def test_rotation(four):
    turn = np.linalg.det(UNIT)*UNIT
    atom = [(x.split()[0], turn @ np.array(x.split()[1:], float)) for x in FOUR.split('; ')]
    a, b = (hyperpolarizability(c, (.05, .03))['beta']
            for c in (four, CC3(_run(atom), tol=1e-10)))
    assert_allclose(b, np.einsum('ijk,ai,bj,ck', a, turn, turn, turn), atol=1e-7)


def test_separated_systems():
    b = 'He 0 0 9000; H 0 .2 9000.8'
    both, one, two = (hyperpolarizability(_run(x, charge=q), (.03, .04), tol=1e-9)['beta']
                      for x, q in ((FOUR+'; '+b, 1), (FOUR, 0), (b, 1)))
    assert min(abs(one).max(), abs(two).max()) > .1
    assert_allclose(both, one+two, atol=2e-5)


def test_poles_and_errors(six):
    w = six.singlets(1, strengths=False, tol=1e-9)['energy'][0]
    for pair in ((w+2e-5, 0.), (w/2, w/2), (.1, w-.1)):
        with pytest.raises((ValueError, RuntimeError), match='excitation energ'):
            hyperpolarizability(six, pair)
    assert np.isfinite(hyperpolarizability(six, (w-.005, 0.))['beta']).all()
    with pytest.raises(ValueError, match='two input'):
        hyperpolarizability(six, .1)
    with pytest.raises(ValueError, match='belong to'):
        hyperpolarizability(six, tol=1e-6)
    with pytest.raises(ValueError, match='RHF or UHF'):
        hyperpolarizability(scf.ROHF(gto.M(atom='Li 0 0 0', spin=1, verbose=0)).run())


def test_reuse_and_batches(six):
    """Responses are kept by frequency, small batches give the same tensor."""
    work = _Quadratic(six)
    beta = work.beta((-.1, .05, .05))
    assert set(work.right) == {.1, -.1, .05, -.05}
    small = CC3(six.mf, tol=1e-10, batch=3e4)
    assert_allclose(hyperpolarizability(small, (.05, .05))['beta'], beta, atol=1e-8)


def test_gpu(five, six):
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip('no GPU')
    for c, pair in ((five, (.04+.02j, .07)), (six, (.05, .05))):
        g = hyperpolarizability(c.mf, pair, device='gpu', tol=1e-10)
        assert g['backend'] == 'gpu'
        assert_allclose(g['beta'], hyperpolarizability(c, pair)['beta'], atol=2e-7)
