"""Equilibrium PCM derivatives of orbital, spin and mixed DKH terms."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.dkh_hfc_pcm import CASES, check, demo
from electrolites import dkh_hfc


@pytest.mark.parametrize('label', CASES)
def test_reoptimize(label):
    row = check(label)
    assert row['residual'] < 1.e-8 and row['spin_crosscheck'] < 2.e-6
    assert max(row['1'].values()) < 2.e-6


@pytest.mark.parametrize('model', ['COSMO', 'IEF-PCM', 'SS(V)PE'])
def test_moving_cavity(model):
    mf = demo.solve(solvent='gaussian', pcm=model, fit=True)
    pcm, fit = mf.with_solvent, mf.with_df
    cache, surface = pcm._intermediates, pcm.surface
    charges = cache['q_sym'].copy()
    equilibrium, cderi = pcm.equilibrium_solvation, fit._cderi
    opts = dict(atoms=[2, 0], conv_tol=1.e-11)
    a = dkh_hfc.analyze(mf, **opts)
    b = dkh_hfc.analyze(mf, **opts, response='nucorb')
    assert_allclose(a['A_orb'], b['A_orb'], atol=1.e-8, rtol=0.)
    g = dkh_hfc.gradients(mf, **opts)
    modes = np.stack([demo.sc.ref.DIRECTION, -1.5*demo.sc.ref.DIRECTION])
    d = dkh_hfc.gradients(mf, directions=modes, **opts)
    assert a['solvent'] == b['solvent'] == g['solvent'] == d['solvent']
    assert a['solvent']['method'] == model and a['solvent']['equilibrium']
    for key in demo.KEYS:
        v = g['d'+key]
        assert_allclose(v.sum(axis=1), 0., atol=5.e-8, rtol=0.)
        assert_allclose(np.einsum('dax,saxij->sdij', modes, v),
                        d['d'+key], atol=1.e-7, rtol=0.)
    assert pcm.surface is surface and pcm._intermediates is cache
    assert pcm.equilibrium_solvation == equilibrium and fit._cderi is cderi
    np.testing.assert_array_equal(cache['q_sym'], charges)


@pytest.mark.parametrize('model', ['COSMO', 'IEF-PCM', 'SS(V)PE'])
def test_unit_dielectric(model):
    opts = dict(atoms=[0], directions=demo.sc.ref.DIRECTION, conv_tol=1.e-11)
    gas = dkh_hfc.gradients(demo.solve(), **opts)
    pcm = dkh_hfc.gradients(demo.solve(solvent='gaussian', pcm=model, eps=1.), **opts)
    for key in demo.KEYS:
        assert_allclose(gas['d'+key], pcm['d'+key], atol=2.e-7, rtol=0.)


def test_stale_surface():
    # Both methods use (eps-1)/(eps+1) but different surface matrices.
    mf = demo.solve(solvent='gaussian', pcm='IEF-PCM')
    mf.with_solvent.method = 'SS(V)PE'
    with pytest.raises(ValueError, match='PCM'):
        dkh_hfc.analyze(mf)


def test_cpu_outer_fit():
    # PySCF permits both orders on CPU. GPU4PySCF requires fitting first.
    options = dict(solvent='gaussian', **CASES['ief-rij'])
    params = dict(directions=demo.sc.ref.DIRECTION, conv_tol=1.e-11)
    a = dkh_hfc.gradients(demo.solve(**options), **params)
    b = dkh_hfc.gradients(demo.solve(outer=True, **options), **params)
    for key in demo.KEYS:
        assert_allclose(a['d'+key], b['d'+key], atol=1.e-7, rtol=0.)
