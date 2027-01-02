"""Conventional and RI-UMP2 nuclear and mixed derivatives."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, mp, scf

from benchmarks import ump2_hessian as bench
from electrolites import mp2_hessian as hess, mp2_polar, mp2_vcd
from electrolites.dlpno_ump2 import tighten

V = bench.DISPLACEMENT
AUX = bench.field.AUX


@pytest.mark.parametrize('frozen,scaled', [(0, True), (1, False), (([0], []), False)])
def test_displaced(frozen, scaled):
    err, e = bench.conventional(frozen=frozen, scaled=scaled)
    assert e < 1.e-10
    assert err[0] < 2.e-8
    assert err[1] < 3.e-6
    assert err[2] < 1.e-7


def test_dense_adjoint():
    _, grad, hessian = bench.gradients('6-31g')
    assert grad < 1.e-8
    assert hessian < 1.e-8


@pytest.mark.parametrize('fit', [None, 'J', 'JK'])
def test_local_pair_limit(fit):
    assert bench.full(fit) < 1.e-8


@pytest.mark.parametrize('fit', [None, AUX])
def test_tensor(fit):
    mf = bench.reference()
    kw = dict(frozen=1, auxbasis=fit)
    h = hess.kernel(mf, **kw)
    z = hess.infrared(mf, mass=[14., 1., 2.], **kw)
    assert_allclose(hess.gradient(mf, **kw), h['gradient'], atol=1.e-10)
    assert_allclose(z['hessian'], h['hessian'], atol=1.e-11)
    assert_allclose(z['hessian'].sum(axis=0), 0., atol=2.e-9)
    assert_allclose(z['apt'].sum(axis=0), 0., atol=2.e-9)
    assert h['response_residual'] < 1.e-8
    assert len(z['frequency']) == 3
    assert np.all(z['ir_intensity'] > 0)
    if fit:
        ref = mp2_polar.polarizability(mf, **kw)
        assert_allclose(z['polarizability'], ref['polarizability'], atol=1.e-8, rtol=0.)
        assert_allclose(z['dipole'], ref['dipole'], atol=1.e-8, rtol=0.)


def test_restricted_limit():
    mol = gto.M(atom='O 0 0 0; H 0 .8 .62; H .05 -.82 .6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    from benchmarks.triplet_grad import _polish
    _polish(mf)
    ref = mp2_vcd.kernel(mf, frozen=1)
    z = hess.infrared(mf, frozen=1)
    for key in ('hessian', 'gradient', 'apt', 'dipole'):
        assert_allclose(z[key], ref[key], atol=1.e-8, rtol=0.)


def test_high_spin():
    m = gto.M(atom='H 0 0 0; H 0 0 1.2', spin=2, basis='6-31g', verbose=0)
    mf = tighten(scf.UHF(m).run(conv_tol=1.e-12))
    z = hess.kernel(mf)
    assert_allclose(z['e_corr'], mp.UMP2(mf).run().e_corr, atol=1.e-10)
    assert z['correlation']['aa'] < 0.
    assert z['correlation']['bb'] == z['correlation']['ab'] == 0.
    assert_allclose(z['hessian'].sum(axis=0), 0., atol=1.e-9)


def test_guards():
    mf = bench.reference()
    with pytest.raises(ValueError, match='scale factors'):
        hess.kernel(mf, c_os=1j)
    with pytest.raises(ValueError, match='frozen'):
        hess.directional(mf, frozen=7)
    with pytest.raises(ValueError, match='electric field'):
        hess.directional(mf, V, fields=np.zeros((2, 3)))
    with pytest.raises(ValueError, match='displacements'):
        hess.directional(mf, np.zeros((2, 3)))
    with pytest.raises(NotImplementedError, match='HF reference'):
        hess.directional(mf.to_uks())
    with pytest.raises(ValueError, match='finite'):
        hess.directional(mf, V*np.nan)
    with pytest.raises(NotImplementedError, match='real'):
        hess.directional(mf, V, fields=[[1j, 0., 0.]])
    with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
        fit = scf.UHF(mf.mol).density_fit().run(conv_tol=1.e-12)
        hess.directional(tighten(fit), V)
    mf.max_memory = .1
    with pytest.raises(MemoryError):
        hess.kernel(mf)


@pytest.mark.parametrize('fit', [None, AUX])
def test_gpu(fit):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires device')
    mf = bench.reference()
    kw = dict(frozen=1, auxbasis=fit, c_os=1.2, c_ss=1/3)
    v = [V, 0*V]
    f = [0*bench.field.PROBE, bench.field.PROBE]
    a = hess.directional(mf, v, fields=f, **kw)
    b = hess.directional(mf, v, fields=f, backend='cupy', **kw)
    c = hess.directional(mf.to_gpu(), v, fields=f, **kw)
    for y in (b, c):
        assert y['backend'] == 'gpu'
        for k in a['components']:
            assert_allclose(a['components'][k], y['components'][k], atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('model', ['conv', 'triplet', 'j', 'scs'])
def test_native(model):
    import json
    from benchmarks import ump2_hessian_orca as native

    data = json.loads(native.DATA.read_text())
    for row in native.compare(model, data):
        assert abs(row['energy']) < 2.e-9
        assert abs(row['dipole']) < 3.e-9
        assert abs(row['dipole_slope']) < 3.e-7
        assert abs(row['energy_slope']) < 2.e-8
        assert abs(row['energy_curvature']) < 1.e-5
        if model == 'scs':
            assert abs(row['gradient']) > 4.e-6
            assert abs(row['gradient_slope']) > 3.e-5
        else:
            assert abs(row['gradient']) < 1.e-9
            assert abs(row['gradient_slope']) < 1.e-7
    if model == 'scs':
        residuals, slopes = native.exchange_probe(model, data)
        assert max(map(abs, residuals.values())) < 1.e-9
        assert max(map(abs, slopes)) < 1.e-7


def test_one_electron():
    mol = gto.M(atom='H 0 0 0; H .2 0 1.2', basis='sto-3g', spin=1, charge=1, verbose=0)
    mf = scf.UHF(mol).density_fit().run()
    out = hess.infrared(mf, auxbasis=AUX)
    assert_allclose(out['hessian'].sum(axis=0), 0., atol=1.e-10)
    assert_allclose(out['apt'].sum(axis=0), np.eye(3), atol=1.e-10)
    assert out['response']['e_corr'] == 0.
