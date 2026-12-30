"""A100 tests of relaxed RHF ADC(2) densities and gradients."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks.radc_cvs import CO
from benchmarks.radc_grad import ORIGIN, directional, reference, solver, water
from electrolites import radc_grad

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def mf():
    return reference(water())[0]


@pytest.mark.parametrize('kind,core', [('ip', ()), ('ea', ()), ('ee', ()), ('ip', (1,))])
@pytest.mark.parametrize('fit', [False, True])
def test_host_gradient(mf, kind, core, fit):
    # Remove the first occupied and a virtual. For native IP-CVS this
    # means the next occupied is the first active core.
    opts = dict(kind=kind, fit=fit, core=core, frozen=(0, 6))
    a, b = [solver(mf, gpu=gpu, **opts) for gpu in (False, True)]
    x, y = [radc_grad.kernel(q, origin=ORIGIN, root_tol=1.e-8) for q in (a, b)]
    assert isinstance(b._adc_es.t2[0], cp.ndarray)
    assert x.indices == y.indices
    for key in ('energy', 'omega', 'dm1', 'dipole', 'gradient', 'reference_dm1',
                'reference_gradient', 'relative_dipole', 'relative_gradient'):
        assert_allclose(getattr(y, key), getattr(x, key), atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('jk', [False, True])
def test_independent_core_selection(fit, jk):
    """All four choices of correlated holes and double core holes."""
    mol = water()
    mf = reference(mol, jk=jk)[0]
    systems = [dict(kind=k, fit=fit, frozen=(1, 2), core=(0,), correlate_core=c,
                    include_double_core=b) for k in ('ip', 'ee')
               for c in (False, True) for b in (False, True)]
    field = np.array([.33, .48, -.69])
    motion = np.array([[.1, -.4, .08], [-.55, .28, .13], [.27, -.29, -.13]])
    fd = directional(mol, systems, jk=jk, field=field)
    gd = directional(mol, systems, jk=jk, motion=motion)
    for s, f, g in zip(systems, fd, gd, strict=True):
        a = solver(mf, gpu=True, **s)
        r = radc_grad.kernel(a, origin=ORIGIN, root_tol=1.e-8)
        assert_allclose(r.field_derivative @ field, f[0], atol=1.e-7, rtol=0.)
        assert_allclose(np.vdot(r.gradient, motion), g[0], atol=1.e-7, rtol=0.)
        assert_allclose(np.vdot(r.reference_gradient, motion), g[1], atol=1.e-7, rtol=0.)
        assert_allclose(r.gradient.sum(0), 0., atol=1.e-8)
        assert_allclose(np.cross(mol.atom_coords(), r.gradient).sum(0), 0., atol=1.e-8)
        assert max(r.density_error, r.root_residual, r.z_residual, r.orbital_residual) < 1.e-8


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_fitted_device_path(mf, monkeypatch, kind):
    """The RI gradient uses the GPU metric, three-center and Z-vector kernels."""
    from electrolites import _radc_relax as relax, dfmp2_grad
    from electrolites.adc_gpu import RADC

    # nocc=3, nvir=2 also checks the ambiguous packed-ovvv dimensions.
    a = solver(mf, kind, gpu=True, fit=True, frozen=(0, 1), properties=True)
    flags = []

    def forbid(*args, **kwargs):
        raise AssertionError('unexpected host density or conventional ERIs')

    def check(kernel, expected):
        def run(*args, **kwargs):
            assert isinstance(args[expected], cp.ndarray)
            flags.append(kernel.__name__)
            return kernel(*args, **kwargs)
        return run

    monkeypatch.setattr(RADC, '_conventional', forbid)
    monkeypatch.setattr(relax._charged_host, '_derivative', forbid)
    monkeypatch.setattr(dfmp2_grad, 'nonsep_grad', check(dfmp2_grad.nonsep_grad, 4))
    monkeypatch.setattr(dfmp2_grad, '_pcg', check(dfmp2_grad._pcg, 1))
    first = radc_grad.kernel(a, index=1)
    assert flags.count('nonsep_grad') == flags.count('_pcg') == 2
    flags.clear()
    only = radc_grad.kernel(a, index=1, gradient=False)
    assert flags == ['_pcg', '_pcg']
    assert_allclose(only.dm1, first.dm1, atol=1.e-10)
    assert_allclose(only.dipole, first.dipole, atol=1.e-10)


def test_invariant_cvs_centroid():
    mf, _ = reference(gto.M(atom=CO, basis='sto-3g', verbose=0))
    a = solver(mf, 'ee', gpu=True, fit=True, core=(0,), correlate_core=False,
               include_double_core=False)
    with pytest.raises(ValueError, match='centroid'):
        radc_grad.kernel(a)
    r = radc_grad.kernel(a, group_degenerate=True)
    assert r.indices == (0, 1)
    a.U[:, :2] = a.U[:, :2] @ np.array([[1., .7], [-.2, .4]])
    s = radc_grad.kernel(a, group_degenerate=True)
    assert_allclose(s.dm1, r.dm1, atol=1.e-9)
    assert_allclose(s.gradient, r.gradient, atol=1.e-9)
    a.conv[0] = False
    with pytest.raises(RuntimeError, match='converge'):
        radc_grad.kernel(a, group_degenerate=True)


def test_nonprefix_active_core(mf):
    """Select the second hole with the lower shell correlated and a virtual frozen."""
    systems = [dict(kind=kind, core=(1,), frozen=(3, 6), fit=True, correlate_core=False,
                    include_double_core=True) for kind in ('ip', 'ee')]
    motion = np.array([[.25, -.22, .1], [-.42, .55, .13], [.06, -.34, -.09]])
    fd = directional(mf.mol, systems, motion=motion)
    for opts, ref in zip(systems, fd, strict=True):
        a = solver(mf, gpu=True, **opts)
        r = radc_grad.kernel(a, root_tol=1.e-8)
        assert_allclose([np.vdot(g, motion) for g in (r.gradient, r.reference_gradient)],
                        ref, atol=1.e-7, rtol=0.)


@pytest.mark.parametrize('kind', ['ip', 'ee'])
@pytest.mark.parametrize('fit', [False, True])
def test_cvs_reference_only(mf, kind, fit):
    """An optional all-active MP2 reference leaves the secular equation unchanged."""
    opts = dict(gpu=True, frozen=(1, 6), fit=fit)
    a = solver(mf, kind, core=(0,), correlate_core=False, include_double_core=False, **opts)
    t = a._adc_es.t2[0].copy()
    x = radc_grad.kernel(a)
    y = radc_grad.kernel(a, reference='all-active')
    z = radc_grad.kernel(solver(mf, 'ip', **opts))
    assert x.reference_mode == 'solver' and y.reference_mode == 'all-active'
    assert x.omega == y.omega
    assert abs(x.reference_energy-y.reference_energy) > 1.e-7
    assert bool(cp.array_equal(t, a._adc_es.t2[0]))
    for key in ('reference_energy', 'reference_dm1', 'reference_dipole', 'reference_gradient'):
        assert_allclose(getattr(y, key), getattr(z, key), atol=1.e-9, rtol=0.)
    for key in ('difference_dm1', 'relative_dipole', 'relative_gradient'):
        assert_allclose(getattr(y, key), getattr(x, key), atol=1.e-9, rtol=0.)
