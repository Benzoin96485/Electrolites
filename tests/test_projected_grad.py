"""Stationary spin densities and analytic derivatives of projected models."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, lib, scf
from pyscf.data import nist

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('projected triples need numba', allow_module_level=True)

from benchmarks import projected_grad as bench
from benchmarks import projected_response as fixed
from electrolites import projected_grad as grad


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


def contractions(d, p):
    a, b = d
    aa, ab, bb = p
    for x in (a, b):
        assert_allclose(x, x.T, atol=1.e-12, rtol=0)
    for y in p:
        assert_allclose(y, y.transpose(1, 0, 3, 2), atol=1.e-12, rtol=0)
    for x, y in [(a, aa), (b, bb)]:
        assert_allclose(y, -y.transpose(2, 1, 0, 3), atol=1.e-11, rtol=0)
        assert_allclose(np.einsum('ijkk->ij', y), (x.trace()-1.)*x, atol=1.e-11, rtol=0)
    assert_allclose(np.einsum('ijkk->ij', ab), b.trace()*a, atol=1.e-11, rtol=0)
    assert_allclose(np.einsum('iikl->kl', ab), a.trace()*b, atol=1.e-11, rtol=0)


@pytest.mark.parametrize('method', bench.METHODS)
@pytest.mark.parametrize('name,fit', [('water', None), ('nh2_rohf', bench.fd.AUX),
                                      ('h6', None), ('h6_plus', bench.fd.AUX)])
def test_independent_wavefunctions(name, method, fit):
    mf, nf = fixed.system(name)
    calc = fixed.solve(mf, nf, method, fit)
    assert max(bench.check_density(calc)) < 2.e-10
    d, p = grad.make_rdm12s(calc)
    assert_allclose([x.trace() for x in d], mf.mol.nelec, atol=1.e-11, rtol=0)
    contractions(d, p)
    if fit is None:
        # The ordinary densities include the frozen electrons. Reconstruct
        # the total energy directly from the molecular one- and two-body terms.
        c = mf.mo_coeff
        ca, cb = c if c.ndim == 3 else (c, c)
        dm = ca @ d[0] @ ca.T + cb @ d[1] @ cb.T
        e = mf.energy_nuc()+np.sum(mf.get_hcore()*dm)
        eri = mf.mol.intor('int2e')
        for coef, x, y, z in ((.5, ca, ca, p[0]), (1., ca, cb, p[1]), (.5, cb, cb, p[2])):
            e += coef*np.einsum('pqrs,pi,qj,rk,sl,ijkl', eri, x, x, y, y, z, optimize=True)
        assert abs(e-calc.e_tot) < 2.e-10


@pytest.mark.parametrize('name,method,fit,jfit', [
    ('h6', 'ccsdtq', False, False), ('h6_plus', 'cisdt', False, False),
    ('nh2', 'ccsdt', True, False), ('water', 'cisdt', False, True),
    ('ch2_rohf', 'ccsdtq', True, True), ('nh2_rohf', 'ccsdt', False, False),
])
def test_finite(name, method, fit, jfit):
    bench.check(name, (method,), fit=fit, jfit=jfit, differences=True)


def test_spin_dependent_excluded_indices():
    mf, _ = fixed.system('nh2')
    calc = fixed.solve(mf, ([0, 6], [0]), 'ccsdt')
    d, p = grad.make_rdm12s(calc)
    contractions(d, p)
    assert_allclose(d[0][0], np.eye(len(d[0]))[0], atol=1.e-14, rtol=0)
    assert_allclose(d[0][6], 0., atol=1.e-14)
    a, b = grad.make_rdm12s(calc, with_frozen=False)
    assert a[0].shape == (5, 5) and a[1].shape == (6, 6)
    contractions(a, b)
    with pytest.raises(NotImplementedError, match='count'):
        grad.kernel(calc)


def test_rohf_rotation():
    mf, nf = fixed.system('ch2_rohf')
    calc = fixed.solve(mf, nf, 'ccsdt')
    a = grad.kernel(calc)
    new = mf.copy()
    rot = np.eye(mf.mol.nao)
    rng = np.random.default_rng(19)
    for n in [0., 1., 2.]:
        i = np.flatnonzero(mf.mo_occ == n)
        if n == 2.:
            i = i[nf:]
        rot[np.ix_(i, i)] = np.linalg.qr(rng.normal(size=(len(i), len(i))))[0]
    new.mo_coeff = mf.mo_coeff @ rot
    b = grad.kernel(fixed.solve(new, nf, 'ccsdt'))
    for k in ('dm1', 'dipole', 'fixed_dipole', 'de'):
        assert_allclose(getattr(a, k), getattr(b, k), atol=5.e-10, rtol=0)


def test_ci_ground_does_not_require_response_matrix(monkeypatch):
    from electrolites import _projected_derivatives
    mf, nf = fixed.system('h6')
    calc = fixed.solve(mf, nf, 'cisdt')
    ref = fixed.Response(calc).dipole

    def fail(*args, **kwargs):
        pytest.fail('a symmetric CI ground state does not need a response matrix')

    monkeypatch.setattr(_projected_derivatives, 'assemble', fail)
    r = grad.kernel(calc)
    assert r.adjoint_residual <= r.amplitude_residual
    assert_allclose(r.fixed_dipole, ref, atol=1.e-10, rtol=0)
    assert max(bench.check_density(calc)) < 2.e-10


def test_interaction_strength_and_origin():
    mf, nf = fixed.system('water')
    calc = fixed.solver(mf, nf, 'ccsdt')
    calc.coupling = .53
    calc.conv_tol_residual = 1.e-11
    calc.conv_tol = 1.e-13
    calc.kernel()
    r = grad.kernel(calc)
    with mf.mol.with_common_orig([3., -5., 7.]):
        b = grad.kernel(calc, gradient=False)
    assert b.de is None and r.residual < 1.e-8 and r.method == 'ccsdt'
    assert abs(r.e_density-calc.e_corr) < 1.e-10
    assert_allclose(r.fixed_dipole, fixed.Response(calc).dipole, atol=2.e-10, rtol=0)
    assert_allclose(b.dipole, r.dipole, atol=2.e-11, rtol=0)
    assert_allclose(r.dipole_debye, nist.AU2DEBYE*b.dipole, atol=2.e-10, rtol=0)
    assert_allclose(np.einsum('sij,ij->s', b.dm1, mf.get_ovlp()), mf.mol.nelec,
                    atol=1.e-10, rtol=0)


@pytest.mark.parametrize('name,method', [('h6_plus', 'ccsdtq'), ('nh2_rohf', 'ccsdt'),
                                         ('water', 'cisdt')])
def test_lab_frame(name, method):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([.54, -.21, .83]).as_matrix()
    shift = np.array([.71, .92, -1.83])
    bare = name.removesuffix('_rohf')
    mol = bench.molecule(bare)
    nf = bench.CASES[bare][3]

    def derivative(m):
        mf = bench.reference(m, rohf=bare != name)
        return grad.kernel(fixed.solve(mf, nf, method))

    a = derivative(mol)
    b = derivative(mol.set_geom_(mol.atom_coords() @ rot+shift, unit='Bohr', inplace=False))
    assert abs(a.e_tot-b.e_tot) < 1.e-9
    for label in ('fixed_dipole', 'dipole'):
        expected = getattr(a, label) @ rot + mol.charge*shift
        assert_allclose(getattr(b, label), expected, atol=2.e-8, rtol=0)
    assert_allclose(b.de, a.de @ rot, atol=2.e-9, rtol=0)
    assert_allclose(np.cross(mol.atom_coords(), a.de).sum(axis=0), 0., atol=2.e-9)


def test_errors():
    mf, nf = fixed.system('h4')
    with pytest.raises(TypeError):
        grad.kernel(mf)
    with pytest.raises(ValueError, match='supported methods'):
        grad.kernel(fixed.solver(mf, nf, 'cc3'))
    calc = fixed.solver(mf, nf, 'cisdt')
    with pytest.raises(ValueError, match='converge'):
        grad.kernel(calc)
    calc.kernel()
    with pytest.raises(ValueError, match='with_frozen'):
        grad.make_rdm12s(calc, with_frozen=None)
    for kw in ({'gradient': 1}, {'max_cycle': False}, {'z_tol': np.nan},
               {'max_memory': np.inf}, {'tol': False}):
        with pytest.raises(ValueError):
            grad.kernel(calc, **kw)
    with pytest.raises(MemoryError):
        grad.kernel(calc, max_memory=.01)
    calc.amplitudes[0] += .1
    with pytest.raises(ValueError, match='amplitudes'):
        grad.kernel(calc)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('name,method,fit,jfit', [
    ('nh2', 'cisdt', False, False), ('ch2', 'ccsdt', True, False),
    ('water', 'ccsdtq', False, True), ('nh2_rohf', 'ccsdtq', True, True),
    ('h6', 'ccsdt', False, False), ('h2plus', 'ccsdt', False, False),
])
def test_backend(device, name, method, fit, jfit):
    if device == 'cuda':
        cp = pytest.importorskip('cupy')
        if not cp.is_available():
            pytest.skip('no GPU')
    if name == 'h2plus':
        mol = gto.M(atom='H 0 0 0; H 0 .21 .94', spin=1, charge=1, basis='6-31g', verbose=0)
        mf, nf = scf.UHF(mol).run(), 0
    else:
        key = name.removesuffix('_rohf')
        mf = bench.reference(bench.molecule(key), key != name, jfit=jfit)
        nf = bench.CASES[key][3]
    aux = bench.fd.AUX if fit else None
    calc = fixed.solve(mf, nf, method, aux, device)
    r = grad.kernel(calc)
    assert r.backend == device and r.residual < 5.e-8
    assert_allclose(r.de.sum(axis=0), 0., atol=1.e-9)
    if name == 'h2plus':
        assert abs(r.e_corr) < 1.e-12
        assert_allclose(r.de, mf.nuc_grad_method().kernel(), atol=1.e-9, rtol=0)
    if device == 'cuda':
        cpu = fixed.solve(mf, nf, method, aux, 'cpu')
        ref = grad.kernel(cpu)
        for k in ('de', 'dm1', 'dipole', 'fixed_dipole'):
            assert_allclose(getattr(r, k), getattr(ref, k), atol=2.e-8, rtol=0)
        for x, y in zip(grad.make_rdm12s(calc), grad.make_rdm12s(cpu)):
            for a, b in zip(x, y):
                assert_allclose(a, b, atol=1.e-10, rtol=0)
