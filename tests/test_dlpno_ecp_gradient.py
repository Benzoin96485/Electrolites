"""Scalar ECP DLPNO gradients, fitted exchange and checkpoint restarts."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto

from benchmarks import dlpno_ecp_gradient as bench
from electrolites.dlpno.orbital_adjoint import _jk_quadratic_force
from electrolites.dlpno.orbital_response import validate_reference


@pytest.mark.parametrize('name,fit,triples', [('mgh2', None, None), ('sih2', 'J', 't0'),
                                              ('mgh2', 'JK', 't1')])
def test_gradient(name, fit, triples):
    errors = bench.check(name, fit, triples, direct=name == 'mgh2')
    assert errors['slope'] < 6.e-9
    assert max(errors.values()) < 1.e-8


def test_fragments():
    errors = bench.check('sih2', 'J', 't0', fragments=[[0, 1], [2]])
    assert max(errors.values()) < 1.e-8


def test_reject_soc(monkeypatch):
    mf = bench.reference(bench.system('mgh2'))
    monkeypatch.setattr(mf.mol, 'has_ecp_soc', lambda: True)
    with pytest.raises(NotImplementedError):
        validate_reference(SimpleNamespace(mf=mf, localizer='boys'))


def device():
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')


@pytest.mark.parametrize('name,fit', [('teh2', None), ('teh2', 'J'), ('teh2', 'JK'), ('water', 'J')])
def test_gpu_reference(name, fit):
    device()
    from electrolites.dlpno.gpu_response import GPUReferenceBackend
    mol = (bench.system(name) if name != 'water' else
           gto.M(atom='O 0 0 0; H 0 .8 .62; H .07 -.82 .6', basis='sto-3g', verbose=0))
    mf = bench.reference(mol, fit)
    b = GPUReferenceBackend(SimpleNamespace(mf=mf))
    g = mf.nuc_grad_method()
    assert_allclose(b.hf_gradient(), g.kernel(), atol=2.e-9, rtol=0.)
    a = np.random.default_rng(2027).normal(size=(mol.nao, mol.nao))
    dm = (a+a.T)*.5
    v = mf.get_veff(mol, dm)
    f = _jk_quadratic_force(g, dm)
    for scale in (1., 1.e-12):
        assert_allclose(b.potential(dm*scale)/scale, v, atol=2.e-9, rtol=0.)
        assert_allclose(b.quadratic_force(dm*scale)/scale**2, f, atol=2.e-9, rtol=0.)


@pytest.mark.parametrize('fit,triples', [('J', 't0'), ('JK', 't1')])
def test_gpu_restart(fit, triples):
    device()
    errors = bench.check('sih2', fit, triples, gpu=True)
    assert max(errors.values()) < 1.e-8
