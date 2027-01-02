"""RI-J and RI-JK VCD against complex overlaps and displaced SCF data."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.vcd_ri_scf import check
from electrolites import _vcd, vibrations as vib
from tests.test_magnetizability_ri import solve


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('label', ['water', 'nh2', 'h3'])
def test_determinants(only, label):
    row = check(only, label)
    assert max(row['apt'], row['aat'], row['hessian']) < 3.e-7
    assert row['adjoint'] < 2.e-8
    assert row['energy'] < 2.e-5


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('label,xc,moving', [
    ('nh2', 'pbe', True), ('water', 'camb3lyp', False), ('nh2', 'camb3lyp', False),
    ('water', 'tpssh', True), ('nh2', 'tpssh', True)])
def test_ks(only, label, xc, moving):
    row = check(only, label, xc=xc, moving=moving)
    assert max(row['apt'], row['hessian']) < 2.e-6
    assert row['adjoint'] < 2.e-8
    assert row['energy'] < 5.e-5


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin,xc,pcm', [
    (0, None, 'vacuum'), (1, 'camb3lyp', 'vacuum'), (1, None, 'gaussian'),
    (0, 'tpssh', 'gaussian')])
def test_modes(only, spin, xc, pcm):
    mf = solve(only, xc, spin, pcm)
    dm = mf.make_rdm1().copy()
    parent = mf.with_df
    cderi = parent._cderi
    if pcm == 'gaussian':
        charges = mf.with_solvent._intermediates['q_sym'].copy()
    direct, h = _vcd.response(mf, True, 1.e-10, 80)
    ref = vib.vcd(mf)
    obs = vib.vcd(mf, h)
    for key in ('apt', 'aat'):
        assert_allclose(direct[key], obs[key], atol=1.e-8, rtol=0.)
    for key in ('frequency', 'rotatory_strength', 'ir_intensity'):
        assert_allclose(ref[key], obs[key], atol=5.e-6, rtol=1.e-8)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    assert parent is mf.with_df and parent._cderi is cderi
    if pcm == 'gaussian':
        np.testing.assert_array_equal(mf.with_solvent._intermediates['q_sym'], charges)


@pytest.mark.parametrize('only', [False, True])
def test_tau(only):
    mf = solve(only, 'tpssh', 1)
    a = vib.vcd_tensors(mf)
    for tau in ('ms', 'gi'):
        b = vib.vcd_tensors(mf, tau=tau)
        assert_allclose(a['apt'], b['apt'], atol=2.e-8, rtol=0.)
        assert abs(a['aat']-b['aat']).max() > 1.e-6
