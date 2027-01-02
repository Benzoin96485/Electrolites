"""Coulomb-fitted charge profiles in fixed and co-moving frames."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.displacement_rij import DIRECTION, PLANES, check, motion, solve


@pytest.mark.parametrize('label,xc,pcm,channel', [
    ('nh2', None, None, 'total'), ('nh2', 'camb3lyp', None, 'spin'),
    ('water', 'tpssh', None, 'total'), ('water', None, None, 'beta'),
    ('nh2', 'pbe0', 'COSMO', 'alpha'), ('nh2', None, 'C-PCM', 'total'),
    ('core', None, None, 'total'), ('uhf1', None, None, 'total'),
    ('nah', None, None, 'total')])
@pytest.mark.parametrize('fixed', [False, True])
def test_displaced(label, xc, pcm, channel, fixed):
    row = check(label, xc, pcm, channel=channel, fixed=fixed)
    for k in ('charge', 'density', 'moment', 'dipole'):
        if k in row:
            assert row[k] < 1.e-7, k
    assert row['electrons'] < 1.e-10
    if label == 'uhf1':
        assert min(row['core_charge'], row['core_density']) > 1.e-6


@pytest.mark.parametrize('label', ['core', 'uhf1', 'nh2', 'water'])
def test_spin_channels(label):
    mf = solve(label, None, None)
    dirs = np.stack([DIRECTION, DIRECTION[::-1], -.2*DIRECTION])
    args = {'directions': dirs, 'bond': (0, 1), 'fractional': True}
    parent, dm = mf.with_df, mf.make_rdm1().copy()
    cderi = parent._cderi
    x = [motion.kernel(mf, PLANES, channel=k, **args) for k in ('total', 'spin', 'alpha', 'beta')]
    for key in ('charge', 'density', 'first_moment', 'electrons'):
        t, s, a, b = [getattr(r.derivative, key) for r in x]
        assert_allclose(t, a+b, atol=1.e-9, rtol=0.)
        assert_allclose(s, a-b, atol=1.e-9, rtol=0.)
        assert_allclose(t[2], -.2*t[0], atol=1.e-10, rtol=0.)
        if label in ('core', 'uhf1'):
            assert_allclose(b, 0., atol=1.e-14)
    assert mf.with_df is parent and parent._cderi is cderi
    np.testing.assert_array_equal(dm, mf.make_rdm1())


def test_translation_in_bond_frame():
    mf = solve('nh2', None, 'C-PCM')
    v = np.tile([.4, -.2, .1], (3, 1))
    r = motion.kernel(mf, PLANES, v, bond=(0, 1), fractional=True)
    for key in ('charge', 'density', 'first_moment', 'electrons'):
        assert_allclose(getattr(r.derivative, key), 0., atol=2.e-9)
    assert_allclose(r.dipole, 0., atol=2.e-9)


@pytest.mark.parametrize('counterpoise', [False, True])
def test_fragment_response(monkeypatch, counterpoise):
    from pyscf import scf
    from benchmarks import eda_motion
    from electrolites import eda_nocv

    def adduct(mol, fragments, cp, kw, xc):
        mf = scf.RHF(mol).density_fit(auxbasis='weigend', only_dfj=True)
        mf.diis_space = 5
        mf.run(conv_tol=1.e-13, conv_tol_grad=3.e-11, max_cycle=200)
        assert mf.converged
        data = eda_nocv.eda(mf, fragments, counterpoise=cp, conv_tol=1.e-13, **kw)
        assert all(f['mf'].only_dfj for f in data['fragments'])
        return mf, data

    monkeypatch.setattr(eda_motion, 'solve', adduct)
    errors, _ = eda_motion.check('lih', counterpoise, channel='alpha', crossing=False)
    assert max(errors.values()) < 2.e-6, errors
