"""Independent determinant tests with all spin sectors and nonzero F_ov."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, lib, scf
from pyscf.fci import direct_uhf

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('projected triples need numba', allow_module_level=True)

from benchmarks import ccsdtq_orca as oracle
from benchmarks.ccsdtq_reference import Reference
from electrolites.cc_triples import IterativeCC
from electrolites.projected_triples import ProjectedTriples


METHODS = ['cisdt', 'cc3', 'ccsdt-1a', 'ccsdt-1b', 'ccsdt-2', 'ccsdt-3', 'ccsdt-4', 'ccsdt']


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    with lib.with_omp_threads(1):
        yield


def _run(mf, method, **kw):
    calc = ProjectedTriples(mf, method, **kw)
    calc.conv_tol, calc.conv_tol_residual = 2.e-12, 1.e-10
    calc.run()
    assert calc.converged
    e, r = calc.residual()
    assert abs(e-calc.e_corr) < 1.e-13
    assert abs(np.linalg.norm(r)-calc.residual_norm) < 1.e-14
    return calc


def _dense(ref, t, method):
    """Full-space CI products or exponentials followed by a final projection."""
    take = ref.indices[:len(t)+1]
    ket = np.zeros_like(ref.ref)
    ket[take[1:]] = t
    if method == 'cisdt':
        hc = ref.action(ref.ref+ket)-ref.energy*(ref.ref+ket)
        return (hc-hc[0]*ket)[take]
    full = ref.project(ket[ref.indices[1:]])[0][:len(t)+1]
    if method == 'ccsdt':
        return full
    triples = ref.rank == 3
    high = ket*triples
    low = ref.project((ket-high)[ref.indices[1:]])[0][:len(t)+1]
    doubles = ket*(ref.rank == 2)
    c2 = ref.cluster(doubles[ref.indices[1:]])
    e = sum(np.trace(x[:n, :n]) for x, n in zip(ref.fock, ref.nelec))

    def fock(x):
        return direct_uhf.contract_1e(ref.fock, x, ref.n, ref.nelec).ravel()-e*x

    def hamiltonian(x):
        return ref.action(x)-ref.energy*x

    def v(x):
        return hamiltonian(x)-fock(x)

    if method == 'ccsdt-1a':
        full = low+hamiltonian(high)[take]
    if method == 'ccsdt-4':
        rhs = low+hamiltonian(high)[take]
    elif method == 'ccsdt-3':
        rhs = low+fock(high)[take]
    else:
        if method == 'cc3':
            singles = ket*(ref.rank == 1)
            t1 = ref.cluster(singles[ref.indices[1:]])

            def op(x):
                return ref._exp(-t1, hamiltonian(ref._exp(t1, x)))
        else:
            op = v
        # Direct commutators in a full spin sector, independent of
        # extracting the odd part of the dressed residual.
        x = op(doubles)-c2 @ op(ref.ref)
        if method == 'ccsdt-2':
            x += .5*(v(c2 @ doubles)-c2 @ v(doubles)-c2 @ x)
        rhs = (x+fock(high))[take]
    return np.where(triples[take], rhs, full)


@pytest.mark.parametrize('name,rohf', [('h6', False), ('h6_plus', False),
                                       ('nh2', False), ('h6_plus', True)])
def test_arbitrary_vectors(name, rohf):
    mf = oracle.reference(name)
    if rohf:
        mf = scf.ROHF(mf.mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    nf = oracle.CASES[name][3]
    ref = Reference(mf, nf)
    if rohf:
        assert abs(ref.fock[0][:ref.nelec[0], ref.nelec[0]:]).max() > 1.e-2
    rng = np.random.default_rng(129)
    residuals = []
    for key in METHODS:
        calc = ProjectedTriples(mf, key, frozen=nf)
        plan = calc.estimate()
        assert len(plan.by_rank) == 6
        if not residuals:
            t, x = rng.normal(scale=.017, size=(2, plan.amplitudes))
        assert sum(plan.by_rank[:4]) == len(t)+1
        e, r = calc.residual(t)
        residuals.append(np.r_[e, r])
        assert_allclose(residuals[-1], _dense(ref, t, key), atol=4.e-13, rtol=0)
        de, dr = calc.jacobian_action(x, amplitudes=t)
        h = .0001
        left, right = calc.residual(t-h*x), calc.residual(t+h*x)
        diff = (np.r_[right[0], right[1]]-np.r_[left[0], left[1]])/(2*h)
        assert_allclose(np.r_[de, dr], diff, atol=2.e-10, rtol=0)
    n = sum(plan.by_rank[:3])
    for method, a in zip(METHODS[1:-1], residuals[1:-1]):
        end = sum(plan.by_rank[:2]) if method == 'ccsdt-1a' else n
        assert_allclose(a[:end], residuals[-1][:end], rtol=0, atol=2.e-14)
        assert np.max(abs(a[n:]-residuals[-1][n:])) > 1.e-7
    assert_allclose(residuals[2][n:], residuals[3][n:], rtol=0, atol=2.e-14)
    assert np.max(abs(residuals[2][:n]-residuals[3][:n])) > 1.e-7


@pytest.mark.parametrize('name,aux', [('h6', None), ('nh2', None), ('ch2', 'def2-svp-ri')])
@pytest.mark.parametrize('method', METHODS)
def test_tensor_solver(name, aux, method):
    mf, nf = oracle.reference(name), oracle.CASES[name][3]
    a = _run(mf, method, frozen=nf, auxbasis=aux)
    b = IterativeCC(mf, method, frozen=nf, auxbasis=aux)
    b.conv_tol, b.conv_tol_normt = 2.e-12, 1.e-9
    b.run()
    assert b.converged
    assert abs(a.e_tot-b.e_tot) < 2.e-9
    check = _dense(Reference(mf, nf, auxbasis=aux), a.amplitudes, method)
    assert np.linalg.norm(check[1:]) < 1.1e-10
    assert abs(check[0]-a.e_corr) < 1.e-12


@pytest.mark.parametrize('method', METHODS)
def test_newton_and_masks(method):
    mf = oracle.reference('h6')
    a = _run(mf, method)
    assert a.block(2, 1).shape == (len(a.strings(0, 2)), len(a.strings(1, 1)))
    with pytest.raises(ValueError):
        a.block(2, 2)
    with pytest.raises(ValueError):
        a.strings(0, 4)
    b = ProjectedTriples(mf, method.upper())
    b.newton_after = 0
    b.run()
    assert b.converged and b.history[0].update == 'newton'
    assert abs(a.e_tot-b.e_tot) < 1.e-9
    assert np.linalg.norm(a.amplitudes-b.amplitudes) < 1.e-7
    b.max_memory = .001
    with pytest.raises(MemoryError):
        b.residual()


def test_linear_variational_limit():
    mf = oracle.reference('h6')
    ref = Reference(mf)
    calc = _run(mf, 'cisdt')
    idx = ref.indices[:len(calc.amplitudes)+1]
    unit = np.eye(len(ref.ref))[idx]
    h = np.stack([ref.action(x)[idx] for x in unit])
    values, vectors = np.linalg.eigh(h)
    assert abs(calc.e_tot-ref.ecore-values[0]) < 1.e-10
    assert_allclose(calc.amplitudes, vectors[1:, 0]/vectors[0, 0], atol=1.e-9)
    assert calc.e_tot > ref.fci()+1.e-8
    with pytest.raises(ValueError, match='method'):
        ProjectedTriples(mf, 'ccsdt-5')


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('name,rohf', [('h6', False), ('nh2', False), ('h6_plus', True)])
def test_device(method, name, rohf):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf = oracle.reference(name)
    if rohf:
        mf = scf.ROHF(mf.mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    nf = oracle.CASES[name][3]
    host = _run(mf, method, frozen=nf)
    gpu = _run(mf, method, frozen=nf, device='cuda')
    assert gpu._op.xp is cp
    assert abs(gpu.e_tot-host.e_tot) < 2.e-11
    assert_allclose(gpu.amplitudes, host.amplitudes, atol=3.e-9, rtol=0)
    t, x = np.random.default_rng(3).normal(scale=.01, size=(2, len(gpu.amplitudes)))
    for fn, args in [('residual', (t,)), ('jacobian_action', (x, t))]:
        a, b = (getattr(calc, fn)(*args) for calc in [host, gpu])
        assert abs(a[0]-b[0]) < 1.e-12
        assert_allclose(a[1], b[1], atol=2.e-12, rtol=0)


@pytest.mark.parametrize('method', METHODS)
def test_empty_triples(method):
    mol = gto.M(atom='H 0 0 0; H 0 0 .81', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    calc = _run(mf, method)
    assert calc.estimate().by_rank[3] == 0
    assert abs(calc.e_tot-Reference(mf).fci()) < 2.e-10
