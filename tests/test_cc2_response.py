"""Independent constrained CC2 derivatives, solver symmetry and device checks."""
import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, lib, scf

from benchmarks import cc2_response as bench
from benchmarks.cc2_response_dense import Dense
from benchmarks.ccsdtq_orca import CASES, reference
from electrolites import cc2_response as cr
from electrolites.cc_triples import IterativeCC


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.fixture(scope='module')
def small():
    return cr.CC2(reference('h4'), tol=1.e-10)


@pytest.mark.parametrize('case', ['h4', 'nh2', 'ch2', 'water', 'h6_plus'])
@pytest.mark.parametrize('fit', [None, 'def2-svp-ri'])
def test_independent_determinants(case, fit):
    mf = bench.radical() if case == 'h6_plus' else reference(case)
    nf = CASES[case][3]
    model = cr.CC2(mf, frozen=nf, auxbasis=fit, tol=1.e-10)
    exact = Dense(mf, nf, auxbasis=fit)
    assert abs(model.e_tot-exact.e_tot) < 5.e-10
    assert_allclose(model.dipole, exact.dipole, atol=8.e-9, rtol=0.)
    result = model.polarizability(bench.FREQ)
    assert result['alpha'].shape == (4, 3, 3)
    assert result['solver'] == 'direct'
    assert max(result[k] for k in ('adjoint_residual', 'amplitude_residual', 'residual')) < 1.e-10
    expected = np.array([exact.response(z) for z in bench.FREQ])
    assert_allclose(result['alpha'], expected, atol=1.e-8, rtol=1.e-10)
    if case in ('h4', 'nh2'):
        mu, alpha = bench.finite(model, exact)
        assert abs(mu) < 1.e-8
        assert abs(alpha) < 8.e-8


@pytest.mark.parametrize('case', ['h4', 'nh2', 'ch2'])
def test_iterative_and_direct(case):
    nf, mf = CASES[case][3], reference(case)
    x = cr.CC2(mf, frozen=nf, solver='krylov', tol=1.e-10)
    y = cr.CC2(mf, frozen=nf, solver='direct', tol=1.e-10)
    assert x.cc.direct is None
    assert_allclose(x.dipole, y.dipole, atol=1.e-9, rtol=0)
    assert_allclose(x.polarizability(bench.FREQ)['alpha'],
                    y.polarizability(bench.FREQ)['alpha'], atol=3.e-9, rtol=0)


@pytest.mark.parametrize('case', ['h4', 'nh2', 'ch2'])
def test_actions(case):
    q = cr.CC2(reference(case), frozen=CASES[case][3], tol=1.e-10)
    c, m = q.cc, q.cc.direct
    n, p = m.b.shape
    rng = np.random.default_rng(31)
    x, y = [m._unpack(rng.normal(size=n), rng.normal(size=p)) for _ in range(2)]

    def dot(a, b):
        return cr._dot(a[0], b[0])+.25*cr._dot(a[1], b[1])

    assert abs(dot(x, c.right(y))-dot(c.transpose(x), y)) < 1.e-12
    a, b = c.tangent(x), c.tangent(y)
    assert abs(c.second(a, b)-c.second(b, a)) < 1.e-12
    u, v = x[0][m.s], x[1][m.d]
    j, k = c.right(x)
    assert_allclose(m.a @ u+m.b @ v, j[m.s], atol=2.e-13, rtol=0)
    assert_allclose(m.c @ u+m.gap*v, k[m.d], atol=2.e-13, rtol=0)
    l1, l2 = c.transpose((c.l1, c.l2))
    assert abs(l1 + c.h[:c.no, c.no:]).max() < 1.e-10
    assert abs(l2 + c.bare).max() < 1.e-10


def test_signed_shifts(small):
    z = .17+.03j
    f = small.polarizability([z, -z, z.conjugate(), -z.conjugate(), z, .1j, -.1j])
    a = f['alpha']
    assert_allclose(a, a.swapaxes(1, 2), atol=1.e-14, rtol=0)
    for i in (1, 4):
        assert_allclose(a[i], a[0])
    for i in (2, 3):
        assert_allclose(a[i], a[0].conj())
    assert_allclose(a[5], a[6])
    assert np.isrealobj(small.polarizability([0., .1j])['alpha'])
    assert np.isrealobj(small.polarizability(z.imag*1j)['alpha'])
    assert small.polarizability([0.])['alpha'].shape == (1, 3, 3)
    assert small.polarizability()['alpha'].shape == (3, 3)
    assert f['isotropic'][0].imag > 0.


def test_unfolded_intruder_and_pole(small):
    # At a bare double excitation the eliminated equations are singular.
    # The coupled response is finite, provided the resonant row is retained.
    mf, w = reference('h4'), small.cc.direct.gap[0]
    exact = Dense(mf)
    assert_allclose(small.polarizability(w)['alpha'], exact.response(w), atol=3.e-8)
    root = IterativeCC(mf, 'cc2').run().excitation_energies(1, conv_tol=1.e-11)[0][0]
    step = 1.e-5
    a, b = small.polarizability([root-step, root+step])['isotropic']
    assert a > 0. > b
    assert abs(step*(a+b)/(a-b)) < 3.e-9


def test_one_electron():
    mol = gto.M(atom='H 0 0 0', basis='cc-pvdz', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-13)
    old_mo, old_e = mf.mo_coeff.copy(), mf.mo_energy.copy()
    model = cr.CC2(mf)
    assert model.cc.direct.b.shape[1] == 0
    assert abs(model.e_tot-mf.e_tot) < 1.e-13
    dip = old_mo[0, :, 0] @ mol.intor('int1e_r') @ old_mo[0, :, 1:]
    gap = old_e[0, 1:]-old_e[0, 0]
    for z in bench.FREQ:
        exact = (dip*(2*gap/(gap**2-z**2))) @ dip.T
        assert_allclose(model.polarizability(z)['alpha'], exact, atol=1.e-10, rtol=0)
    assert_allclose(mf.mo_coeff, old_mo, atol=0., rtol=0.)
    assert_allclose(mf.mo_energy, old_e, atol=0., rtol=0.)


def test_closed_unrestricted_limit():
    mf = reference('water')
    a = cr.polarizability(mf, bench.FREQ, frozen=1, auxbasis='auto')
    b = cr.polarizability(mf.to_uhf(), bench.FREQ, frozen=1, auxbasis='auto')
    assert_allclose(a['alpha'], b['alpha'], atol=2.e-10, rtol=0.)


def test_c6(small):
    from scipy.integrate import quad
    d = Dense(reference('h4'))

    def f(x):
        return (d.response(1j*x).trace().real/3)**2

    ref = (3/np.pi)*quad(f, 0., np.inf, epsabs=2.e-9)[0]
    assert abs(cr.c6(small, npoints=28)-ref) < 1.e-8
    b = cr.CC2(reference('nh2'), frozen=1)
    ab, ba = cr.c6(small, b, npoints=18), cr.c6(b, small, npoints=18)
    assert ab > 0 and abs(ab-ba) < 1.e-10
    for bad in (1, -2, 3.5, True):
        with pytest.raises(ValueError):
            cr.c6(small, npoints=bad)
    for bad in (0., np.inf, .1j, True):
        with pytest.raises(ValueError):
            cr.c6(small, scale=bad)


def test_input_checks(small):
    for bad in ([], np.nan, [np.inf*1j], ['1'], [[.1]], False, None):
        with pytest.raises(ValueError, match='frequenc'):
            small.polarizability(bad)
    mf = reference('h4')
    for kw in (dict(tol=1.), dict(tol=-.03), dict(frozen=1.2), dict(frozen=-1),
               dict(device='cuda'), dict(max_cycle=0), dict(max_space=10),
               dict(solver='rpa'), dict(max_memory=0.)):
        with pytest.raises(ValueError):
            cr.CC2(mf, **kw)
    with pytest.raises(ValueError, match='Hartree'):
        cr.CC2(dft.RKS(mf.mol))
    with pytest.raises(MemoryError):
        cr.CC2(mf, max_memory=.000001)
    with pytest.raises(RuntimeError, match='converge'):
        cr.CC2(mf, max_cycle=1)
    bad = copy.copy(mf)
    bad.mo_energy = mf.mo_energy+1.
    with pytest.raises(ValueError, match='canonical'):
        cr.CC2(bad)


@pytest.mark.parametrize('case', ['h4', 'nh2', 'ch2'])
@pytest.mark.parametrize('solver', ['direct', 'krylov'])
def test_device(case, solver):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf, nf = reference(case), CASES[case][3]
    fit = 'def2-svp-ri' if case == 'ch2' else None
    a = cr.CC2(mf, frozen=nf, auxbasis=fit)
    b = cr.CC2(mf, frozen=nf, auxbasis=fit, device='gpu', solver=solver)
    assert b.cc.xp is cp and b.backend == 'gpu'
    assert_allclose(a.polarizability(bench.FREQ)['alpha'],
                    b.polarizability(bench.FREQ)['alpha'], atol=3.e-8, rtol=0)
    assert_allclose(a.dipole, b.dipole, atol=1.e-8, rtol=0)
    if solver == 'direct':
        gpu = cr.CC2(mf.to_gpu(), frozen=nf, auxbasis=fit)
        assert gpu.backend == 'gpu'
        assert_allclose(gpu.polarizability(.1j)['alpha'],
                        a.polarizability(.1j)['alpha'], atol=3.e-8, rtol=0)
