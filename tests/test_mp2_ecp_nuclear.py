"""Moving scalar ECP centers in UMP2 and local force constants."""
import json
from functools import partial

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import mp2_ecp_nuclear as bench
from benchmarks import ump2_ecp_orca as ecp
from electrolites import dlpno_field, mp2_hessian


@pytest.mark.parametrize('name,fit', [('mgh', None), ('mgh2', 'J'),
                                      ('teh2+', 'JK'), ('teh2', None)])
def test_local(name, fit):
    err = bench.probe(name, fit, diagnose=True)
    assert err['gradient'] < 1.e-9
    assert err['slope'] < 1.e-7
    assert err['force'] < 1.e-8
    assert err['second'] < 2.e-6
    assert err['correlation'] < 4.e-6
    assert err['remaining'] < 1.e-9
    assert err['hcore_second'] < 1.e-9


@pytest.mark.parametrize('name,fit', [('teh2+', 'J'), ('teh2', 'JK')])
def test_complete(name, fit):
    err = bench.probe(name, fit, full=True)
    assert max(err.values()) < 1.e-9


@pytest.mark.parametrize('name', ['mgh', 'mgh2'])
def test_spectra(name):
    mol = bench.molecule(name)
    mf = bench.reference(mol, 'JK')
    job = bench.local(mf, True)
    a = dlpno_field.infrared(job)
    b = mp2_hessian.infrared(mf, auxbasis=bench.AUX)
    for key in ('gradient', 'hessian', 'apt', 'dipole', 'polarizability'):
        assert_allclose(a[key], b[key], atol=1.e-9, rtol=0.)
    assert_allclose(a['frequency'], b['frequency'], atol=1.e-6, rtol=0.)
    assert_allclose(a['ir_intensity'], b['ir_intensity'], atol=1.e-5, rtol=0.)
    assert_allclose(b['apt'].sum(axis=0), 0., atol=1.e-9)
    assert_allclose(b['hessian'].sum(axis=0), 0., atol=1.e-9)


def test_charged():
    mol = bench.molecule('teh2+')
    mf = bench.reference(mol)
    v = np.broadcast_to(np.eye(3)[:, None], (3, mol.natm, 3))
    d = mp2_hessian.directional(mf, np.concatenate([v, v*0]), fields=np.vstack([np.zeros((3, 3)),
                                                                              np.eye(3)]))
    assert_allclose(d['hessian'][:3, 3:], -np.eye(3), atol=1.e-9)
    assert_allclose(d['hessian'][:3, :3], 0., atol=1.e-9)


def test_native():
    data = json.loads(ecp.DATA.read_text())
    for row in ecp.native.compare('conv', data, build=partial(ecp.reference, aux=None)):
        assert abs(row['energy']) < 2.e-9
        assert abs(row['gradient']) < 1.e-9
        assert abs(row['dipole']) < 1.e-9
        assert abs(row['dipole_slope']) < 1.e-7
        assert abs(row['gradient_slope']) < 1.e-7


@pytest.mark.parametrize('name', ['mgh', 'mgh2'])
def test_guards(name, monkeypatch):
    mf = bench.reference(bench.molecule(name))
    job = bench.local(mf, True)
    monkeypatch.setattr(mf.mol, 'has_ecp_soc', lambda: True)
    with pytest.raises(NotImplementedError):
        dlpno_field.nuclear_hessian(job)
    with pytest.raises(NotImplementedError):
        job.nuc_grad_method(level='mp2').kernel() if not mf.mol.spin else job.nuc_grad_method().kernel()
    with pytest.raises(NotImplementedError):
        mp2_hessian.directional(mf)


@pytest.mark.parametrize('name,fit', [('teh2+', 'JK'), ('teh2', 'J')])
def test_gpu(name, fit):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('device required')
    assert max(bench.probe(name, fit, full=True, backend='cupy').values()) < 1.e-9
