"""Benzene diagnostic checks independent of proprietary reference software."""
import numpy as np
import pytest

pytest.importorskip('pyscf.dispersion')

from benchmarks import hse_3c_scf as b  # noqa: E402
from benchmarks.hse_3c import SMALL, molecule  # noqa: E402


@pytest.mark.parametrize('z', [1, 6])
def test_gl_radial_weights_and_angular_shells(z):
    r, dr = b.radial(75, z)
    assert np.dot(dr, r*r*np.exp(-2*r)) == pytest.approx(.25, abs=1.e-10)
    t = np.array([.1, .2, .6, 1., 3.2, 4.])*b.radi.BRAGG_RADII[z]
    np.testing.assert_equal(b.prune(z, t, 434), [50, 146, 194, 434, 194, 194])
    np.testing.assert_equal(b.prune(z, t, 974), [86, 194, 350, 974, 974, 350])


def test_trial_changes_uniform_exchange_limit():
    analytic = b.floor_effect(0.)
    production = b.floor_effect(1.e-10)
    trial = b.floor_effect(1.e-6)
    assert abs(analytic['full_at_zero']-1.) < 2.e-7
    assert abs(production['full_at_zero']-1.) < 2.e-5
    assert trial['full_at_zero'] > 1.001
    assert production['crossing'] == pytest.approx(.01700081, abs=1.e-8)
    assert trial['crossing'] == pytest.approx(.12216028, abs=1.e-8)


def test_semilocal_change_and_first_derivatives():
    mf = b.composite(molecule(*SMALL['water']), 'HSE-3c')
    rho = np.array([[.1, .02, .6, .1, 1.e-4, .8],
                    [.005, .02, .45, .00001, .0002, 0.],
                    [.03, .04, .3, .05, .001, 0.],
                    [.015, .01, .3, .04, .0008, 0.]])
    w = np.array([.1, 1., .8, .7, 2., .9])
    stats = b.semilocal(rho, w, mf.xc, sensitivity=True)
    assert abs(stats['minus_libxc']) < 1.e-10
    assert np.isfinite(stats['no_unit_term'])
    assert 0. < stats['ne_below_trial'] < stats['ne']
    de, grad = b.trial_change(rho)
    assert np.dot(w*rho[0], de) == pytest.approx(stats['pw']+stats['floor_1e-06'], abs=1.e-12)

    def energy(r):
        return r[0]*b.trial_change(r)[0]

    for i in range(4):
        delta = np.zeros_like(rho)
        delta[i] = 1.e-4*rho[0]
        diff = (energy(rho+delta)-energy(rho-delta))/(2*delta[i])
        np.testing.assert_allclose(diff, grad[i], atol=2.e-9, rtol=0.)


def test_reassemble_rks_and_integrate_at_fixed_density():
    mf = b.composite(molecule(*SMALL['water']), 'HSE-3c')
    mf.grids = b.grids(mf.mol, (75, 434))
    mf.conv_tol = 1.e-10
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    out = b.integrate(mf, dm, (75, 434))
    assert abs(out['minus_libxc']) < 1.e-10
    j, k = b.jk(mf.mol, dm, 1.e-12)
    scf = mf.mol.energy_nuc()+np.sum(mf.get_hcore()*dm)+j+k+out['xc']
    assert mf.components_3c()['scf'] == pytest.approx(scf, abs=2.e-9)
