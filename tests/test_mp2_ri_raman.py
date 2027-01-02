"""Molecular Raman and hyper-Raman derivatives, exchange controls and force constants."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import mp

from benchmarks import mp2_ri_gradient_orca as gradient
from benchmarks import mp2_ri_motion as ri
from benchmarks import mp2_ri_raman as study
from benchmarks import mp2_ri_raman_orca as native
from benchmarks.mp2_density_motion import _weights
from electrolites import mp2_hyper_raman as hr
from electrolites import mp2_raman as raman
from electrolites import mp2_spatial_raman as spatial
from electrolites._mp2_ri_response import Interactions


@pytest.mark.parametrize('method', ri.METHODS)
def test_integral_gradient(method):
    """An arbitrary symmetric pair density tests each fit and exact channel."""
    m = ri.molecule('water')
    mf = ri.solve(m, method=method)
    op = Interactions(mf, ri.PAIR, True)
    g = op.build(mf.mo_coeff)
    density = np.random.default_rng(302).normal(size=g.shape)
    for i, j in ((-4, -3), (-2, -1)):
        density = .5*(density+density.swapaxes(i, j))
    density = .5*(density+density.transpose(0, 3, 4, 1, 2))
    v = ri.direction(m)
    dg = op.derivative(v)
    for i in range(len(g)):
        d = np.zeros_like(density)
        d[i] = density[i]
        grad = op.gradient(d)
        assert_allclose(grad.sum(axis=0), 0., atol=1.e-11)
        assert_allclose(np.sum(v*grad), np.sum(dg*d), rtol=0., atol=1.e-10)


@pytest.mark.parametrize('model', [k for k, v in native.MODELS.items() if v[1]])
def test_independent(model):
    result = study.check(model)
    assert result['alpha'] < 1.e-9
    assert result['beta'] < 2.e-7
    assert result['gamma'] < 5.e-6
    assert result['raman'] < 2.e-7
    assert result['hyper_raman'] < 5.e-6


@pytest.mark.parametrize('model', native.MODELS)
def test_projections_and_external_hessian(model):
    method, auxbasis, os, ss = native.MODELS[model]
    m = ri.molecule('water')
    mf = ri.solve(m, method=method)
    v = ri.direction(m)
    opts = dict(frozen=1, auxbasis=auxbasis, c_os=os, c_ss=ss)
    h = np.diag(np.linspace(.15, .5, 3*m.natm))
    modes = dict(laser_nm=532., mass=[16., 1., 2.])
    a = raman.kernel(mf, h, **opts, **modes)
    b = hr.kernel(mf, h.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3), **opts, **modes)
    assert_allclose(a['frequency'], b['frequency'], atol=1.e-10)
    assert_allclose(a['beta'], b['beta'], atol=1.e-10)
    for item, mod in ((a, raman), (b, hr)):
        assert np.all(item['stokes'] > 0.)
        assert_allclose(item['derivative'].sum(axis=0), 0., atol=1.e-10)
        e = mod.electric(mf, **opts)
        for key in ('dipole', 'alpha', 'beta', 'gamma', 'e_corr'):
            if key in e:
                assert_allclose(item[key], e[key], atol=1.e-11)
    da = np.einsum('xy,xyij->ij', v, a['derivative'])
    db = np.einsum('xy,xyijk->ijk', v, b['derivative'])
    for j, axis in enumerate(np.eye(3)):
        line = spatial.kernel(mf, [.4], v, order=2, axis=axis, **opts)
        assert_allclose(line.alpha_derivative[0], da[j], rtol=0., atol=1.e-10)
        assert_allclose(line.beta_derivative[0], db[j], rtol=0., atol=2.e-10)


@pytest.mark.parametrize('frozen,os,ss', [(0, 1.3, 0.), (1, 1.2, 1/3), (1, .1, -.8)])
def test_scaled_force_constants(frozen, os, ss):
    m = ri.molecule('water')
    mf = ri.solve(m, method='exact')
    v = ri.direction(m)
    opts = dict(frozen=frozen, c_os=os, c_ss=ss)
    a, b = [mod.kernel(mf, **opts) for mod in (raman, hr)]
    assert_allclose(a['hessian'], b['hessian'], atol=1.e-11)
    assert_allclose(a['hessian'].sum(axis=1), 0., atol=1.e-10)
    assert a['hessian_asymmetry'] < 1.e-9
    analytic = np.einsum('ix,ijxy,jy', v, a['hessian'], v)
    h = .003
    energies = []
    for k in range(-2, 3):
        mol = m.set_geom_(m.atom_coords()+k*h*v, unit='Bohr', inplace=False)
        y = ri.solve(mol, method='exact', seed=mf.make_rdm1())
        pt = mp.MP2(y, frozen=frozen).run()
        energies.append(y.e_tot+os*pt.e_corr_os+ss*pt.e_corr_ss)
    value = _weights(2, 2) @ (np.array(energies)-energies[2])/h**2
    assert_allclose(analytic, value, atol=2.e-7, rtol=0.)
    external = hr.kernel(mf, a['hessian'], **opts)
    assert_allclose(external['activity'], b['activity'], atol=1.e-10)


def test_validation():
    mf = ri.solve(ri.molecule('water'), method='jk')
    for mod in (raman, hr):
        with pytest.raises(NotImplementedError, match='external Cartesian Hessian'):
            mod.kernel(mf, auxbasis=ri.PAIR)
        with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
            mod.electric(mf)
        with pytest.raises(ValueError, match='scale factors'):
            mod.tensors(mf, auxbasis=ri.PAIR, c_os=np.nan)
        with pytest.raises(ValueError, match='expected Hessian'):
            mod.kernel(mf, np.eye(8), auxbasis='auto')


@pytest.mark.parametrize('model', gradient.MODELS)
def test_native_gradient(model):
    rows = json.loads(gradient.DATA.read_text())[model]
    for result in gradient.compare(rows, model):
        for step in ('step1', 'step2'):
            assert abs(result[step]-result['analytic']) < 3.e-9
        if model in ('exact', 'j'):
            assert result['difference'] < 1.e-9
        elif model == 'dedicated':
            assert result['probe_difference'] < 1.e-9
            if any(result['field']):
                assert result['difference'] > .002
            else:
                assert result['difference'] < 1.e-9
        else:
            assert result['difference'] > 3.e-5
            assert result['probe_difference'] < 1.e-9


@pytest.mark.parametrize('model', native.MODELS)
def test_native_fields(model):
    rows = json.loads(native.DATA.read_text())[model]
    r = native.compare(rows, model)
    assert max(r['residual'], r['energy'], r['dipole']) < 1.e-9
    assert r['alpha'] < 1.e-7
    assert r['beta'] < 3.e-5
    assert r['gamma'] < .02
    if model == 'canonical':
        assert r['hessian'] < 1.e-8
    if model in ('ri', 'scs'):
        # Deliberately changing the bare derivative of exchange reproduces
        # the reported gradients. It is not part of the physical calculation.
        assert r['raman'] > .0009
        assert r['hyper_raman'] > .01
        assert r['raman_probe'] < 4.e-6
        assert r['hyper_raman_probe'] < .004
    else:
        assert r['raman'] < 4.e-6
        assert r['hyper_raman'] < .004
