"""The original dielectric PCM equations and derivatives in scaled coordinates."""
import numpy as np
from pyscf import gto, scf
import pytest

from electrolites import moist
from benchmarks.isodensity_hessian import WATER


def _mol():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('method', ['DPCM-ORIGINAL', 'DPCMORIGINAL', 'DPCM_ORIGINAL'])
@pytest.mark.parametrize('eps', [1., 1.07, 78.355, np.inf])
def test_unscaled_equation(eps, method):
    s = moist.Continuum(_mol(), method, eps, cavity='ISWIG', lebedev_order=11).build()
    assert s.method == 'DPCM-ORIGINAL'
    model = s.model
    assert isinstance(model, moist._OriginalField)
    n, area = len(model.area), model.area
    v, vn = np.random.default_rng(106).normal(size=(2, n))
    q = model.charges(v, vn)
    m = model.dipoles(v, vn)
    if eps == 1.:
        assert not np.any(q) and not np.any(m)
        return
    f = 1. if np.isinf(eps) else (eps-1.)/(eps+1.)
    d = moist.operators(np, s.surface)[1]
    a = np.diag(2.*np.pi/(f*area))-d.T
    np.testing.assert_allclose(a @ q, vn, rtol=0., atol=1.e-11)
    np.testing.assert_allclose(a.T @ m, .5*v, rtol=0., atol=1.e-11)
    assert v @ q == pytest.approx(2.*vn @ m, abs=1.e-12)
    b = np.column_stack((v, vn))
    scaled = 2.*np.pi*np.eye(n)-f*area[:, None]*d.T
    for t in (0, 1):
        x = model.solve(b, t)
        np.testing.assert_allclose((scaled.T if t else scaled) @ x, b, rtol=0., atol=1.e-11)


@pytest.mark.parametrize('cavity', ['ISWIG', 'DROP', 'ISODENSITY'])
def test_response(cavity):
    mol = _mol()
    dm = scf.RHF(mol).run(conv_tol=1.e-12).make_rdm1()

    def evaluate(method):
        s = moist.Continuum(mol, method, cavity=cavity, point_potential=True, lebedev_order=11)
        e, v = s.kernel(dm)
        return e, v, s.charges(dm), s.grad(dm), s.hess(dm)

    a, b = map(evaluate, ('DPCM', 'DPCM-ORIGINAL'))
    for left, right in zip(a, b):
        np.testing.assert_allclose(left, right, rtol=0., atol=3.e-10)
