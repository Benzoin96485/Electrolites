"""Guard against a converged excited Ritz pair hiding a lower ADC root."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf

cp = pytest.importorskip('cupy')
from electrolites import radc_count  # noqa: E402
from electrolites.adc_gpu import RADC, _solve_physical  # noqa: E402
from electrolites._radc_space import _Space  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def device():
    try:
        if cp.cuda.runtime.getDeviceCount():
            return
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip('CUDA device required')


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H 0 -.75 .53; H 0 .72 .56', basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-13)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
@pytest.mark.parametrize('fit', [False, True])
def test_spectral_counts(water, kind, fit):
    adc = RADC(water, method_type=kind, compute_properties=True)
    if fit:
        adc.density_fit('weigend')
    e, u, p, x = adc.kernel(nroots=3)
    cuts = np.r_[e[0]-.01, .5*(e[1:]+e[:-1])]
    report = radc_count.below(adc, cuts, block_size=1)
    assert report['backend'] == 'gpu'
    np.testing.assert_array_equal(report['count'], [0, 1, 2])
    e1, u1, p1, x1 = adc.kernel(nroots=1, guess=u[:, 2])
    np.testing.assert_allclose(e1, e[:1], atol=1.e-12)
    np.testing.assert_allclose(p1, p[:1], atol=1.e-10)
    assert adc._adc_es.residual.max() < 1.e-10
    assert np.isfinite(x1).all() and np.isfinite(x).all()
    np.testing.assert_allclose(abs(u1), abs(u[:, :1]), atol=1.e-10)


@pytest.mark.parametrize('kind,no,nv', [('ee', 5, 9), ('ip', 13, 5), ('ea', 5, 13)])
def test_hidden_block(kind, no, nv):
    # A precise second state is the lowest coordinate guess, and is
    # invariant under the action. A coupled pair of higher diagonal
    # entries has eigenvalues 0.7 and 2.5 in a different symmetry.
    space = _Space.valence(kind, no, nv)
    assert space.size > 512
    n = len(space.singles)
    diag = cp.full(space.full, 4.)
    diag[:n] = cp.linspace(1., 1.4, n)
    diag[n-2:n] = 1.6
    es = SimpleNamespace(method_type=kind, _nocc=no, _nvir=nv, max_space=60, max_cycle=100,
                         tol_residual=1.e-10, conv_tol=1.e-12, verbose=0)

    def action(u):
        t = diag*u
        t[n-2:n] += .9*u[n-2:n][::-1]
        return t

    guess = cp.zeros_like(diag)
    guess[0] = 1.
    for g in (None, guess):
        e, u, conv = _solve_physical(es, action, diag, 1, g)
        assert conv[0] and es.residual[0] < 1.e-10
        np.testing.assert_allclose(e, [.7], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(abs(u[n-2:n]), 1./np.sqrt(2.), atol=1.e-10)
    with pytest.raises(ValueError, match='dependent'):
        _solve_physical(es, action, diag, 2, cp.stack([guess, guess]))
    with pytest.raises(ValueError, match='physical'):
        _solve_physical(es, action, diag, space.size+1, None)



def test_physical_sixth_and_seventh_roots():
    from benchmarks.radc_lowest import lithium_hydride
    r = lithium_hydride(gpu=True)
    assert r['gpu']['pair_defect'] < 1.e-13
