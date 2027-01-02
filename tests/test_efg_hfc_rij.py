"""RI-J orbital response, direct K, nuclear probe motion and PCM."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.efg_hfc_rij import DIRECTION, check, eh, solve


@pytest.mark.parametrize('label,xc,pcm', [
    ('water', None, None), ('nh2', None, None), ('uhf1', None, None),
    ('water', 'tpssh', None), ('nh2', 'pbe0', None), ('nh2', 'camb3lyp', None),
    ('water', 'pbe0', 'COSMO'), ('nh2', None, 'C-PCM'),
    ('nh2', 'tpssh', 'IEF-PCM'), ('water', None, 'SS(V)PE')])
def test_displaced(label, xc, pcm):
    row = check(label, xc, pcm)
    for k, err in row['errors'].items():
        assert err < (2.e-5 if k.startswith('A') else 1.e-7), k


@pytest.mark.parametrize('label', ['water', 'nh2'])
def test_fixed_grid(label):
    row = check(label, 'tpssh', moving=False)
    for k, err in row['errors'].items():
        assert err < (1.e-4 if k.startswith('A') else 1.e-6), k


@pytest.mark.parametrize('only', [None, True, False])
def test_core(only):
    row = check('core', only=only)
    assert row['errors']['V'] < 1.e-8 and row['errors']['A'] < 1.e-5
    assert row['mixed']['dA'] > 1.e3
    fields = []
    for label in ('core', 'uhf1'):
        mf = solve(label, None, None, only=only)
        r = eh.hfc_grad(mf, directions=DIRECTION, tol=1.e-11)
        fields.append(np.array([a['dA'] for a in r]))
    if only:
        # Fitted J and direct K leave self-interaction in ordinary UHF.
        assert abs(fields[0]-fields[1]).max() > .1
    else:
        assert_allclose(*fields, atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('outer', [False, True])
def test_state_and_individual_properties(outer):
    mf = solve('nh2', 'pbe0', 'COSMO', outer=outer)
    parent, pcm = mf.with_df, mf.with_solvent
    cderi = parent._cderi
    charges = pcm._intermediates['q_sym'].copy()
    dm = mf.make_rdm1().copy()
    dirs = np.stack([DIRECTION, -.3*DIRECTION, DIRECTION[::-1]])
    kw = dict(directions=dirs, atoms=[2, 0], tol=1.e-11)
    for a, v, b in zip(eh.gradients(mf, **kw), eh.efg_grad(mf, **kw),
                       eh.hfc_grad(mf, **kw), strict=True):
        for k in ('dA', 'dV', 'dA_dip', 'dV_el', 'dV_nuc'):
            assert_allclose(a[k], (v | b)[k], atol=1.e-10, rtol=0.)
            assert_allclose(a[k][1], -.3*a[k][0], atol=1.e-10, rtol=0.)
            assert_allclose(a[k], a[k].transpose(0, 2, 1), atol=1.e-10, rtol=0.)
            if k != 'dA':
                assert_allclose(a[k].trace(axis1=1, axis2=2), 0., atol=1.e-10)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    np.testing.assert_array_equal(pcm._intermediates['q_sym'], charges)
    assert mf.with_df is parent and parent._cderi is cderi
    assert mf.with_solvent is pcm and not pcm.equilibrium_solvation
