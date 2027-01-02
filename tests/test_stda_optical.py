"""Retained-space optical reaction fields against conventional PCM actions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from electrolites import stda, stda_grad
from electrolites._population import host
from test_stda_grad import VECTOR
from test_stda_grad_solvent import OPTIONS, _solved


def _options(**opts):
    return dict(OPTIONS, solvent='response', optical_eps=1.76, **opts)


@pytest.mark.parametrize('spin,method', [(0, 'C-PCM'), (1, 'COSMO'), (1, 'point')])
def test_independent_action(spin, method):
    mf = _solved(spin, None, method)
    pcm = mf.with_solvent
    charges = pcm._intermediates['q_sym'].copy()
    base = stda.matrices(mf, **OPTIONS)
    c = np.asarray(mf.mo_coeff).reshape(-1, mf.mol.nao, mf.mol.nao)
    pairs = []
    for m, i, a in base['configurations']:
        p = np.outer(c[m, :, i], c[m, :, a])
        pairs.append((p+p.T)/2)
    pairs = np.stack(pairs)
    op = pcm._B_dot_x(pairs)
    h = (1 if spin else 2)*np.einsum('mij,nij->mn', pairs, op)

    def factor(eps):
        return (eps-1)/(eps+(.5 if method == 'COSMO' else 0))

    for eps in (1., 1.76, pcm.eps):
        opts = dict(_options(), optical_eps=eps)
        out = stda.matrices(mf, block_size=3, **opts)
        for key in ('configurations', 'primary', 'pt_shift'):
            assert_allclose(out[key], base[key], atol=2.e-14, rtol=0.)
        for key in ('a', 'b'):
            diff = out[key]-base[key]
            assert_allclose(diff, h*factor(eps)/factor(pcm.eps), atol=1.e-11, rtol=0.)
            assert np.linalg.eigvalsh(diff).max() < 1.e-12
    assert_array_equal(pcm._intermediates['q_sym'], charges)
    assert np.max(abs(h)) > .001


CASES = [
    (0, None, 'C-PCM', True, True),
    (0, 'pbe0', 'COSMO', False, True),
    (0, None, 'point', False, True),
    (0, None, 'C-PCM', False, False),
    (1, None, 'COSMO', True, True),
    (1, 'pbe0', 'C-PCM', False, True),
    (1, None, 'point', False, True),
]


@pytest.mark.parametrize('spin,xc,method,tda,singlet', CASES)
def test_gradient(spin, xc, method, tda, singlet):
    opts = _options(tda=tda, singlet=singlet)
    mf = _solved(spin, xc, method)
    g = stda_grad.analyze(mf, **opts)
    h = .0004
    samples = []
    for t in (-2, -1, 1, 2):
        displaced = _solved(spin, xc, method, dx=t*h)
        r = stda.analyze(displaced, nroots=2, multipoles=False, **opts)
        assert_array_equal(r['configurations'], g['configurations'])
        assert_array_equal(r['primary'], g['primary'])
        assert r['energy'][1]-r['energy'][0] > 1.e-5
        samples.append([displaced.e_tot, r['energy'][0]])
    fd = np.array([1., -8., 8., -1.]) @ samples/(12*h)
    exact = [np.sum(g[key]*VECTOR) for key in ('ground_gradient', 'excitation_gradient')]
    assert_allclose(exact, fd, atol=6.e-7, rtol=0.)
    assert_allclose(g['gradient'].sum(axis=0), 0., atol=1.e-10, rtol=0.)
    surface = g['surface']
    assert_allclose(sum(surface[k+'_gradient'] for k in ('ground', 'difference', 'transition')),
                    surface['gradient'], rtol=0., atol=2.e-12)
    if singlet:
        assert surface['coupling'] < -1.e-9
        assert abs(surface['transition_gradient']).max() > 1.e-8
    else:
        assert_array_equal(surface['transition_gradient'], 0.)
        a = stda_grad.analyze(mf, **OPTIONS, tda=tda, singlet=False)
        assert_allclose(a['gradient'], g['gradient'], atol=2.e-11, rtol=0.)


@pytest.mark.parametrize('spin,method,tda', [(0, 'COSMO', False), (1, 'C-PCM', True)])
def test_factor_derivative(spin, method, tda):
    mf = _solved(spin, None, method, surface='SWIG')
    opts = _options(tda=tda)
    result = stda_grad.analyze(mf, **opts)
    field = result['surface']
    factor = field['optical_factor']
    delta = 1.e-4
    energy = []
    for f in (factor-delta, factor+delta):
        eps = (1+(.5 if method == 'COSMO' else 0.)*f)/(1-f)
        r = stda.analyze(mf, nroots=2, multipoles=False, **dict(opts, optical_eps=eps))
        energy.append(r['energy'][0])
    assert_allclose(field['coupling'], (energy[1]-energy[0])*factor/(2*delta),
                    rtol=0., atol=3.e-9)
    vacuum = stda_grad.analyze(mf, **dict(opts, optical_eps=1.))
    static = stda_grad.analyze(mf, **OPTIONS, tda=tda)
    assert_allclose(vacuum['gradient'], static['gradient'], atol=2.e-11, rtol=0.)
    assert_array_equal(vacuum['surface']['transition_gradient'], 0.)


def test_guards():
    mf = _solved(0, None, 'COSMO')
    for func in (stda.analyze, stda.matrices, stda_grad.analyze):
        for invalid in (None, 0., .9, True, np.nan, np.inf, 35.):
            with pytest.raises(ValueError, match='optical_eps'):
                func(mf, **dict(_options(), optical_eps=invalid))
        with pytest.raises(ValueError, match='optical_eps'):
            func(mf, **OPTIONS, optical_eps=1.8)
        with pytest.raises(MemoryError, match='surface'):
            func(mf, max_memory=1., **_options())


@pytest.mark.parametrize('spin,method', [(0, 'C-PCM'), (1, 'COSMO'), (1, 'point')])
def test_gpu_field(spin, method):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    a, b = [_solved(spin, None, method, gpu=gpu) for gpu in (False, True)]
    opts = _options(tda=False)
    mats = [stda.matrices(m, **opts) for m in (a, b)]
    # Independent eigensolvers can flip each orbital's sign.
    assert_array_equal(mats[0]['configurations'], host(mats[1]['configurations']))
    c, d = [host(m.mo_coeff).reshape(-1, m.mol.nao, m.mol.nao) for m in (a, b)]
    overlap = np.einsum('spi,pq,sqi->si', c, a.get_ovlp(), d)
    assert_allclose(abs(overlap), 1., rtol=0., atol=1.e-7)
    spin_id, i, j = mats[0]['configurations'].T
    sign = np.sign(overlap[spin_id, i]*overlap[spin_id, j])
    for key in ('a', 'b'):
        assert isinstance(mats[1][key], cp.ndarray)
        assert_allclose(mats[0][key], host(mats[1][key])*np.outer(sign, sign),
                        rtol=0., atol=2.e-7)
    g, h = [stda_grad.analyze(m, **opts) for m in (a, b)]
    for key in ('gradient', 'excitation_gradient', 'ground_gradient', 'excitation'):
        assert_allclose(g[key], h[key], rtol=0., atol=4.e-7)
