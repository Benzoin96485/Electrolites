"""UHF-ADC(2) checks with spin-resolved, all-electron and frozen controls."""
from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.adc import radc

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc import CH2, KINDS, comparison, explicit, native, reference  # noqa: E402
from electrolites.adc_gpu import UADC  # noqa: E402
from electrolites import uadc_gpu  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def nh2():
    return reference()


def run(mf, kind, nroots=3, frozen=None, approx=False):
    a = UADC(mf, frozen=frozen, method_type=kind, compute_properties=True,
             approx_trans_moments=approx)
    a.conv_tol, a.tol_residual = 1.e-11, 1.e-9
    a.kernel(nroots=nroots)
    assert a.conv.all() and a.residual.max() < a.tol_residual
    assert all(isinstance(t, cp.ndarray) for t in a.t2[0])
    assert_allclose(a.U.T @ a.U, np.eye(nroots), atol=1.e-11)
    return a


def invariants(a):
    """Recover spin electron numbers and strengths independently in AO space."""
    s = a.mol.intor_symmetric('int1e_ovlp')
    d0 = np.asarray(a.make_ref_rdm1(ao_repr=True))
    d1 = np.asarray(a.make_rdm1(ao_repr=True))
    assert_allclose(d0, d0.swapaxes(-2, -1), atol=2.e-11)
    assert_allclose(d1, d1.swapaxes(-2, -1), atol=2.e-11)
    n0 = np.array(a._scf.nelec)
    n1 = np.repeat(n0[:, None], len(a.E), axis=1)
    if a.method_type == 'ee':
        x = np.asarray(a.transition_density(ao_repr=True))
        assert_allclose(np.einsum('snpq,pq->sn', x, s), 0., atol=1.e-11)
        dip = a.mol.intor('int1e_r', comp=3)
        mu = np.einsum('snpq,xpq->nx', x, dip)
        assert_allclose(2./3*a.E*np.sum(mu**2, axis=1), a.P, atol=1.e-11)
    else:
        for k, label in enumerate(a.spin_channels):
            spin = int(label == 'beta')
            n1[spin, k] += (1 if a.method_type == 'ea' else -1)
            assert_allclose(a.X[1-spin][:, k], 0., atol=1.e-12)
        x = np.asarray(a.compute_dyson_mo())
        assert_allclose(np.einsum('spn,pq,sqn->n', x, s, x), a.P, atol=1.e-11)
    assert_allclose(np.einsum('spq,pq->s', d0, s), n0, atol=2.e-10, rtol=0.)
    assert_allclose(np.einsum('snpq,pq->sn', d1, s), n1, atol=2.e-10, rtol=0.)


@pytest.mark.parametrize('kind', KINDS)
def test_two_orbitals(kind):
    """Independent analytic two-determinant ground state and odd excited pair."""
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    c = mf.mo_coeff
    g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', mol.intor('int2e', aosym='s1'),
                  c, c, c, c, optimize=True)
    i, a = mf.mo_energy
    d = a-i
    k, j = g[0, 1, 0, 1], g[0, 0, 1, 1]
    t = -k/(2*d)
    t2 = -(g[0, 0, 0, 0]+g[1, 1, 1, 1]-4*j+2*k)*t/(2*d)
    norm = 1.-.5*t*t
    result = run(mf.to_uhf(), kind, nroots=2)
    assert_allclose(result.e_corr, t*k, atol=2.e-12)
    for den in result.make_ref_rdm1():
        assert_allclose(den, np.diag([1.-t*t, t*t]), atol=2.e-12)
    if kind == 'ee':
        w = d-j-t*k
        mu = c[:, 0] @ mol.intor('int1e_r', comp=3) @ c[:, 1]
        assert_allclose(result.E, [w, w+2*k], atol=2.e-11, rtol=0.)
        f = 4./3*(w+2*k)*(mu@mu)*(norm+t+t2)**2
        assert_allclose(result.P, [0., f], atol=2.e-11, rtol=0.)
        for spin, x in enumerate(result.X):
            assert_allclose(x[:, 0, 1], norm*result.U[spin], atol=2.e-12, rtol=0.)
            assert_allclose(x[:, 1, 0], (t+t2)*result.U[1-spin], atol=2.e-12, rtol=0.)
        for density in result.make_rdm1():
            assert_allclose(density, [.5*np.eye(2)]*2, atol=2.e-11)
        assert_allclose(result.get_spin_square()[0], [2., 0.], atol=1.e-10)
    else:
        assert set(result.spin_channels) == {'alpha', 'beta'}
        assert_allclose(result.E, (-i if kind == 'ip' else a)-t*k, atol=2.e-11, rtol=0.)
        assert_allclose(result.P, norm**2, atol=2.e-11, rtol=0.)
    invariants(result)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('frozen', [None, 1, ([0], [0, 1, 6])])
def test_open_shell(nh2, kind, frozen):
    if frozen == 1:
        # In this layout, PySCF 2.13.0 ambiguously unpacks (3,3,3) OVvv.
        ref, action = explicit(nh2, kind, (1, 1))
    else:
        ref, action = native(nh2, kind, frozen)
    a = run(nh2, kind, frozen=frozen)
    assert_allclose(a.reference_s2, nh2.spin_square()[0], atol=2.e-12, rtol=0.)
    for gpu_groups, cpu_groups in ((a.t1, ref.t1), (a.t2, ref.t2)):
        for gpu_group, cpu_group in zip(gpu_groups, cpu_groups):
            for g, h in zip(gpu_group, cpu_group):
                if h is None:
                    assert g is None
                else:
                    assert_allclose(g.get(), h, atol=2.e-12, rtol=0.)
    errors = comparison(ref, a, action)
    print('NH2', kind, frozen, errors)
    assert errors['energy'] < 1.e-10 and errors['mp2'] < 1.e-11
    assert errors['cpu_residual'] < 2.e-9 and max(errors.values()) < 2.e-8
    invariants(a)
    if kind == 'ee':
        s, n = a.get_spin_square()
        s0, n0 = ref._adc_es.get_spin_square()
        assert_allclose(s, s0, atol=2.e-8, rtol=0.)
        assert_allclose(n, n0, atol=1.e-11, rtol=0.)
    else:
        with pytest.raises(NotImplementedError):
            a.get_spin_square()


@pytest.mark.parametrize('kind', KINDS)
def test_approximate_and_restart(nh2, kind):
    roots = 2
    exact = run(nh2, kind, roots)
    approx = run(nh2, kind, roots, approx=True)
    ref, action = native(nh2, kind, None, roots, approximate=True)
    errors = comparison(ref, approx, action, density=False)
    assert max(errors.values()) < 2.e-8
    assert_allclose(approx.E, exact.E, atol=2.e-11, rtol=0.)
    assert approx.t1[0][0] is None
    with pytest.raises(ValueError, match='approx_trans_moments'):
        approx.make_rdm1()
    approx.compute_properties = False
    e, u, p, x = approx.kernel(nroots=roots, guess=exact.U)
    assert p is x is None
    assert_allclose(e, exact.E, atol=2.e-11, rtol=0.)
    assert_allclose(abs(exact.U.T @ u), np.eye(roots), atol=1.e-8, rtol=0.)
    with pytest.raises(ValueError, match='compute_properties'):
        approx.compute_dyson_mo()


@pytest.mark.parametrize('kind', KINDS)
def test_phase_and_spin_inversion(nh2, kind):
    """Invert the spin axis and flip independent orbital signs."""
    inverted = copy(nh2)
    inverted.mol = nh2.mol.copy()
    inverted.mol.spin = -nh2.mol.spin
    signs = np.random.default_rng(77).choice([-1., 1.], size=nh2.mo_occ.shape)
    inverted.mo_coeff = nh2.mo_coeff[::-1] * signs[:, None, :]
    inverted.mo_occ = nh2.mo_occ[::-1].copy()
    inverted.mo_energy = nh2.mo_energy[::-1].copy()
    orig, flip = (run(mf, kind) for mf in (nh2, inverted))
    assert_allclose(flip.E, orig.E, atol=2.e-11, rtol=0.)
    assert_allclose(flip.P, orig.P, atol=1.e-9, rtol=0.)
    assert_allclose(flip.make_rdm1(ao_repr=True)[::-1], orig.make_rdm1(ao_repr=True),
                    atol=2.e-8, rtol=0.)
    if kind == 'ee':
        x = np.asarray(orig.transition_density(ao_repr=True))
        y = np.asarray(flip.transition_density(ao_repr=True)[::-1])
        assert_allclose(orig.get_spin_square()[0], flip.get_spin_square()[0],
                        atol=2.e-8, rtol=0.)
    else:
        x = np.asarray(orig.compute_dyson_mo()).transpose(0, 2, 1)
        y = np.asarray(flip.compute_dyson_mo()[::-1]).transpose(0, 2, 1)
        assert all(a != b for a, b in zip(orig.spin_channels, flip.spin_channels))
    for left, right in zip(x.swapaxes(0, 1), y.swapaxes(0, 1)):
        phase = np.sign(np.vdot(left, right))
        assert_allclose(left, phase*right, atol=2.e-8, rtol=0.)


@pytest.mark.parametrize('kind', KINDS)
def test_closed_shell(kind):
    mol = gto.M(atom='O 0 0 0; H 0 .75 .49; H 0 -.8 .52', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    restricted = radc.RADC(mf)
    restricted.method_type = kind
    restricted.compute_properties = True
    restricted.approx_trans_moments = False
    restricted.conv_tol, restricted.tol_residual = 1.e-12, 1.e-9
    e0, _, p0, x0 = restricted.kernel(nroots=1)
    a = run(mf.to_uhf(), kind, 2)
    assert_allclose(a.e_corr, restricted.e_corr, atol=1.e-11, rtol=0.)
    if kind == 'ee':
        assert_allclose(a.get_spin_square()[0], [2., 0.], atol=1.e-9)
        assert a.P[0] < 1.e-16
        assert_allclose(a.E[1], e0[0], atol=1.e-9, rtol=0.)
        assert_allclose(a.P[1], p0[0], atol=1.e-8, rtol=0.)
        for x in a.X:
            phase = np.sign(np.vdot(x[1], x0[0]))
            assert_allclose(x[1], phase*x0[0]/np.sqrt(2.), atol=2.e-7, rtol=0.)
    else:
        assert set(a.spin_channels) == {'alpha', 'beta'}
        assert_allclose(a.E, e0[0], atol=1.e-9, rtol=0.)
        assert_allclose(a.P.sum(), p0[0], atol=2.e-8, rtol=0.)
        for i, label in enumerate(a.spin_channels):
            x = a.X[int(label == 'beta')][:, i]
            phase = np.sign(np.vdot(x, x0[:, 0]))
            assert_allclose(x, phase*x0[:, 0], atol=2.e-7, rtol=0.)
    invariants(a)


def test_explicit_spin_occupations():
    """mf.nelec can override mol.nelec without changing the physical state."""
    mol = gto.M(atom=CH2, spin=0, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol)
    mf.nelec = (5, 3)
    mf.run(conv_tol=1.e-12)
    assert mf.converged and mol.nelec == (4, 4)
    # Keep the converged orbitals fixed and set the same spin through
    # the molecule for the independent PySCF control.
    control = copy(mf)
    control.mol = mol.copy()
    control.mol.spin = 2
    sref = mf.spin_square()[0]
    assert sref >= 2. - 1.e-10
    for kind in KINDS:
        a = run(mf, kind, frozen=1)
        assert_allclose(a.reference_s2, sref, atol=2.e-12, rtol=0.)
        invariants(a)
        ref, action = native(control, kind, (1, 1))
        assert max(comparison(ref, a, action).values()) < 2.e-8
        if kind == 'ee':
            s, n = a.get_spin_square()
            assert_allclose(s, ref._adc_es.get_spin_square()[0], atol=2.e-8, rtol=0.)
            assert_allclose(n, [[5.]*3, [3.]*3], atol=1.e-10, rtol=0.)


def test_gpu4pyscf_triplet_and_no_host_path(monkeypatch):
    from gpu4pyscf import scf as gpu_scf
    from pyscf.adc import uadc, uadc_amplitudes, uadc_ao2mo
    from pyscf.lib import linalg_helper

    mol = gto.M(atom=CH2, spin=2, basis='sto-3g', verbose=0)
    mf = gpu_scf.UHF(mol).run(conv_tol=1.e-11)
    assert mf.converged and isinstance(mf.mo_coeff, cp.ndarray)
    host = mf.to_cpu()
    host._eri = mol.intor('int2e', aosym='s8')
    controls = {kind: native(host, kind, (1, 1)) for kind in KINDS}

    def forbidden(*args, **kwargs):
        raise AssertionError('host ADC fallback')

    monkeypatch.setattr(uadc, 'kernel', forbidden)
    monkeypatch.setattr(uadc_amplitudes, 'compute_amplitudes', forbidden)
    monkeypatch.setattr(uadc_ao2mo, 'transform_integrals_incore', forbidden)
    monkeypatch.setattr(uadc_ao2mo, 'transform_integrals_outcore', forbidden)
    monkeypatch.setattr(linalg_helper, 'davidson1', forbidden)
    for kind, (ref, action) in controls.items():
        a = run(mf, kind, frozen=1)
        assert max(comparison(ref, a, action).values()) < 2.e-8
        invariants(a)


def test_exceptions_and_no_stale_results(nh2, monkeypatch):
    from electrolites import fastmp2

    bad_mf = copy(nh2)
    bad_mf.mo_coeff = nh2.mo_coeff.copy()
    bad_mf.mo_coeff[0, :, 0] *= .5
    with pytest.raises(ValueError, match='orthonormal'):
        UADC(bad_mf).kernel()
    a = UADC(nh2, method_type='ip', compute_properties=True)
    a.kernel()
    assert a.E is not None
    with pytest.raises(ValueError, match='vectors'):
        a.kernel(guess=np.zeros(3))
    assert a.E is a.U is a.P is a.X is None
    for bad in (np.nan, 0.):
        with pytest.raises(ValueError, match='trial vectors'):
            a.kernel(guess=np.full(147, bad))
    monkeypatch.setattr(uadc_gpu, '_DENSE_LIMIT', 0)
    a.max_cycle = 1
    with pytest.raises(RuntimeError, match='converge'):
        a.kernel()
    assert a.X is a.E is a.conv is None
    with pytest.raises(RuntimeError, match='kernel'):
        a.make_rdm1()
    monkeypatch.setenv('FASTMP2_HOST', '1')
    with pytest.raises(RuntimeError, match='FASTMP2_HOST'):
        a.kernel()
    monkeypatch.delenv('FASTMP2_HOST')
    monkeypatch.setattr(fastmp2, '_avail', lambda: 1)
    with pytest.raises(MemoryError, match='integral block'):
        a.kernel()


@pytest.mark.parametrize('kind,failed', [('ip', 0), ('ea', 1)])
@pytest.mark.parametrize('mode,error', [('flag', RuntimeError), ('residual', RuntimeError),
                                        ('energy', ArithmeticError), ('vector', ArithmeticError)])
def test_unselected_channel_failure(monkeypatch, kind, failed, mode, error):
    """The failed channel's Ritz value would be discarded by a global sort."""
    adc = SimpleNamespace(method_type=kind, _nocc=(1, 1), _nvir=(1, 1), tol_residual=1.e-8)
    mod = SimpleNamespace(get_imds=lambda *args: None,
                          get_diag=lambda *args: cp.arange(4, dtype=float),
                          matvec=lambda *args: lambda x: x)

    def block(adc, sigma, diag, count, guess, blocks):
        bad = int(diag[0]) == failed
        e = cp.array([10. if bad else 1.])
        x, conv, res = cp.eye(1, 2), cp.ones(1, dtype=bool), cp.zeros(1)
        if bad:
            if mode == 'flag':
                conv[0] = False
            elif mode == 'residual':
                res[0] = 1.
            elif mode == 'energy':
                e[0] = cp.nan
            else:
                x[0, 0] = cp.nan
        return e, x, conv, res

    monkeypatch.setattr(uadc_gpu, '_solve_block', block)
    with pytest.raises(error, match=('alpha', 'beta')[failed]):
        uadc_gpu._solve(adc, mod, None, 1, None)


def test_high_guesses_still_seek_lowest(nh2, monkeypatch):
    a = UADC(nh2, method_type='ip', frozen=1)
    d = cp.arange(20, dtype=float)
    e, _, conv, _ = uadc_gpu._solve_block(a, lambda x: d*x, d, 5, cp.eye(20)[-5:])
    assert bool(conv.all())
    assert_allclose(e.get(), np.arange(5), atol=1.e-13)
    _, matrix = explicit(nh2, 'ip', (1, 1))
    values, vectors = np.linalg.eigh(matrix)
    for cutoff in (uadc_gpu._DENSE_LIMIT, 0):
        monkeypatch.setattr(uadc_gpu, '_DENSE_LIMIT', cutoff)
        low, *_ = a.kernel(nroots=2, guess=vectors[:, -2:])
        assert_allclose(low, values[:2], atol=1.e-10, rtol=0.)


def test_direct_reconstruction_checks_original_action():
    matrix = cp.array([[.1, .1], [.2, .9]])
    diag = matrix.diagonal()
    # The computed lower coupling is 0.2. Reflecting it would hide the
    # incorrect 0.1 upper coupling in the original action.
    _, _, conv, res = uadc_gpu._dense_block(lambda x: matrix@x, diag, 2, 1, 1.e-9)
    assert not bool(conv.any()) and float(res.min()) > 1.e-3
    with pytest.raises(ArithmeticError, match='nonsymmetric'):
        uadc_gpu._dense_block(lambda x: matrix@x, diag, 2, 2, 1.e-9)
    with pytest.raises(ArithmeticError, match='diagonal'):
        uadc_gpu._dense_block(lambda x: matrix@x, diag+1., 2, 1, 1.e-9)


@pytest.mark.parametrize('name,counts', [
    ('NH', (1, 2, 3, 4)), ('O2', (1, 2, 5)), ('N2', (2, 3, 6, 10, 12)),
    ('N2-IP', (2, 3, 6)), ('CO', (2, 3, 6)), ('Li-EA', (2, 4)),
])
@pytest.mark.parametrize('iterative', [False, True])
def test_missing_symmetries(name, counts, iterative, monkeypatch):
    """Cross degenerate cutoffs and check both direct and iterative paths."""
    from benchmarks.uadc_roots import control, errors

    if iterative:
        monkeypatch.setattr(uadc_gpu, '_DENSE_LIMIT', 0)
    solver, ref, matrix = control(name)
    if name != 'Li-EA':
        assert abs(ref.E[0]-ref.E[1]) < 1.e-10
    else:
        assert np.ptp(ref.E[1:4]) < 1.e-10
    for n in counts:
        diff = errors(solver, ref, matrix, n)
        print(name, n, diff)
        assert diff['energy'] < 1.e-10
        assert diff['orthogonality'] < 1.e-10
        assert diff['residual'] < 1.1e-7
        assert max(diff.values()) < (2.e-5 if iterative else 1.e-9)


def test_nonstandard_order_and_large_block():
    from benchmarks.uadc_roots import control, errors

    solver, ref, matrix = control('N2-all', reorder=True)
    assert len(matrix) > uadc_gpu._DENSE_LIMIT
    assert any(np.any(np.diff(e) < -1.e-6) for e in (solver.mo_energy_a, solver.mo_energy_b))
    solver.conv_tol, solver.tol_residual = 1.e-11, 1.e-9
    for count in (1, 3, 6):
        diff = errors(solver, ref, matrix, count)
        assert diff['energy'] < 1.e-10 and diff['residual'] < 1.1e-9
        assert max(diff.values()) < 2.e-7


def test_high_diagonal_disconnected_subspace():
    """All low coordinate vectors are exact, but the lowest state is elsewhere."""
    adc = SimpleNamespace(max_cycle=60, max_space=64, tol_residual=1.e-9, conv_tol=1.e-11)
    d = cp.linspace(.3, .5, 600)

    def sigma(v):
        out = d*v
        out[-4:] += .4*v[-4:].reshape(2, 2)[:, ::-1].reshape(-1)
        return out

    expected = np.linalg.eigvalsh(np.diag(d[-4:].get()) + np.kron(np.eye(2), [[0., .4], [.4, 0.]]))
    e, _, conv, res = uadc_gpu._solve_block(adc, sigma, d, 2, None, (300, 300))
    assert bool(conv.all()) and float(res.max()) < 1.e-9
    assert_allclose(e.get(), expected[:2], atol=1.e-11, rtol=0.)


def test_degenerate_orbital_rotations():
    """Independent alpha/beta rotations of the occupied and virtual pi pairs."""
    mol = gto.M(atom='N 0 0 0; N 0 0 1.10', symmetry=True, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12).to_uhf()
    ref = run(mf, 'ee')
    assert abs(ref.E[0]-ref.E[1]) < 1.e-10 and ref.E[2]-ref.E[1] > 1.e-3

    def transition_sum(a):
        t = np.array(a.transition_density(ao_repr=True))
        t = t.swapaxes(0, 1).reshape(len(a.E), -1)
        return t[:2].T @ t[:2], np.outer(t[2], t[2])

    expected = transition_sum(ref)
    rng = np.random.default_rng(708)
    for _ in range(3):
        mf2 = copy(mf)
        mf2.mo_coeff = np.array(mf.mo_coeff)
        for c, eps in zip(mf2.mo_coeff, mf.mo_energy):
            pairs = np.flatnonzero(abs(np.diff(eps)) < 1.e-10)
            assert len(pairs) == 2
            for i in pairs:
                angle = rng.uniform(0, 2*np.pi)
                a, b = np.cos(angle), np.sin(angle)
                c[:, i:i+2] = c[:, i:i+2] @ np.array([[a, b], [-b, a]])
        result = run(mf2, 'ee')
        assert_allclose(result.E, ref.E, atol=1.e-10, rtol=0.)
        assert_allclose(transition_sum(result), expected, atol=2.e-8, rtol=0.)
        assert_allclose(result.P[:2].sum(), ref.P[:2].sum(), atol=1.e-9, rtol=0.)
