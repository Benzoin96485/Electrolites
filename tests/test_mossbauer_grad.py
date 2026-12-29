"""Calibrated shift, invariant splitting and hyperfine-field slopes."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.efg_hfc_grad import TightDIIS
from electrolites import mossbauer as mb


@pytest.mark.parametrize('v', [np.diag([.4, .4, -.8]), np.diag([-.27, -.08, .35]),
                               np.array([[.1, .17, -.2], [.17, -.6, .9], [-.2, .9, .5]])])
@pytest.mark.parametrize('q', [.16, -.14])
def test_invariant_derivative(v, q):
    iso = mb.Fe57(q_barn=q, gamma_kev=14.5)
    rng = np.random.default_rng(218)
    d = rng.normal(size=(4, 3, 3))
    d += d.swapaxes(-1, -2)
    d -= np.eye(3)*np.trace(d, axis1=-1, axis2=-2)[:, None, None]/3
    grad = mb.quadrupole_gradient(v, d, isotope=iso)
    assert grad['splitting_status'] == 'regular'
    assert grad['vzz_abs_gap'] > .03
    r, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot = mb.quadrupole_gradient(r.T @ v @ r, r.T @ d @ r, isotope=iso)
    h = 1.e-6
    for k in ('dEQ_mm_s', 'abs_dEQ_mm_s'):
        diff = [(mb.quadrupole(v+h*x, isotope=iso)[k] -
                 mb.quadrupole(v-h*x, isotope=iso)[k])/(2*h) for x in d]
        np.testing.assert_allclose(grad['d_'+k], diff, atol=2.e-9, rtol=0)
        np.testing.assert_allclose(grad['d_'+k], rot['d_'+k], atol=3.e-14)


def test_splitting_singularities():
    v = np.diag([-1., 0., 1.])
    d = np.diag([.2, -.5, .3])
    t = mb.quadrupole_gradient(v, d, sign_tol=0.)
    assert t['splitting_status'] == 'ambiguous_sign' and t['d_dEQ_mm_s'] is None
    h = 1.e-6
    p, m = (mb.quadrupole(v+a*d) for a in [h, -h])
    assert p['dEQ_mm_s']*m['dEQ_mm_s'] < 0
    fd = (p['abs_dEQ_mm_s']-m['abs_dEQ_mm_s'])/(2*h)
    assert fd == pytest.approx(t['d_abs_dEQ_mm_s'], abs=1.e-9)
    near = v+1.e-7*d
    assert mb.quadrupole_gradient(near, d)['d_dEQ_mm_s'] is None
    assert np.isfinite(mb.quadrupole_gradient(near, d, sign_tol=1.e-10)['d_dEQ_mm_s'])
    t = mb.quadrupole_gradient(v*0, d)
    assert t['splitting_status'] == 'zero_efg'
    assert t['d_dEQ_mm_s'] is None and t['d_abs_dEQ_mm_s'] is None
    t = mb.quadrupole_gradient(v*0, d, isotope=mb.Fe57(q_barn=0))
    assert t['splitting_status'] == 'zero_moment'
    assert t['d_dEQ_mm_s'] == t['d_abs_dEQ_mm_s'] == 0.
    for tol in (True, np.nan, -.1):
        with pytest.raises(ValueError):
            mb.quadrupole_gradient(v, d, sign_tol=tol)
    for bad in (d*1j, np.ones(3), d.ravel(), d+np.nan):
        with pytest.raises(ValueError):
            mb.quadrupole_gradient(v, bad)


def _molecule(basis='sto-3g'):
    return gto.M(atom='Fe .1 -.05 .2; F .25 .12 1.96', basis=basis, spin=5, charge=2, verbose=0)


def _small(mol, dm=None):
    mf = scf.UHF(mol)
    mf.chkfile = None
    mf.DIIS, mf.diis_space = TightDIIS, 16
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 2.e-10, 100
    mf.kernel(dm0=dm)
    assert mf.converged
    return mf


def test_calibrated_slopes_against_reoptimized_displacements():
    mol = _molecule()
    mf = _small(mol)
    iso = mb.Fe57(mu_ground=.096, q_barn=-.18)
    cal = mb.Calibration(-.41, .2, 10000., mb.protocol(mf, 'model'),
                         'test standard', 'slope check only')
    opts = dict(geometry='model', calibration=cal, isotope=iso)
    spin = [.25, -.6, 1.2]
    a, = mb.gradients(mf, spin=spin, tol=1.e-11, **opts)
    b, = mb.gradients(mf, atoms=[0], tol=1.e-11, **opts)
    assert a['atom'] == 0 and a['isotope'] == iso and a['backend'] == 'cpu'
    assert a['response_residual'] < 1.e-8 and a['splitting_status'] == 'regular'
    assert 'd_field_t' not in b and 'd_doublet_mm_s' not in a
    assert b['d_doublet_mm_s'].shape == (2, 3, 2)
    np.testing.assert_allclose(b['d_doublet_mm_s'].mean(axis=-1), a['d_isomer_shift_mm_s'])
    u = np.array([[.37, -.16, .21], [.12, -.08, -.35]])
    keys = ('rho0', 'V', 'isomer_shift_mm_s', 'dEQ_mm_s', 'abs_dEQ_mm_s', 'field_t')
    for k in keys:
        derivative = a['d'+k if k in ('V', 'rho0') else 'd_'+k]
        np.testing.assert_allclose(derivative.sum(axis=0), 0., atol=1.e-8)
    trial = []
    for h in (.002, .001):
        vals = []
        for step in (h, -h):
            displaced = mol.set_geom_(mol.atom_coords()+step*u, unit='Bohr', inplace=False)
            other = _small(displaced, mf.make_rdm1())
            r, = mb.analyze(other, spin=spin, **opts)
            r['doublet_mm_s'] = r['isomer_shift_mm_s']+np.array([-.5, .5])*r['abs_dEQ_mm_s']
            vals.append(r)
        trial.append({k: (vals[0][k]-vals[1][k])/(2*h) for k in (*keys, 'doublet_mm_s')})
    for k in trial[0]:
        derivative = (a | b)['d'+k if k in ('V', 'rho0') else 'd_'+k]
        fd = (4*trial[1][k]-trial[0][k])/3
        np.testing.assert_allclose(np.einsum('ai,ai...->...', u, derivative),
                                   fd, atol=5.e-5, rtol=0, err_msg=k)


def test_coverage_and_missing_inputs():
    mol = gto.M(atom='Fe 0 0 0', basis='sto-3g', spin=5, charge=3, verbose=0)
    mf = scf.UHF(mol)
    with pytest.raises(ValueError, match='converge'):
        mb.gradients(mf)
    mf.run()
    r, = mb.gradients(mf)
    assert r['d_isomer_shift_mm_s'] is None and 'd_doublet_mm_s' not in r
    np.testing.assert_array_equal(r['drho0'], 0.)
    with pytest.raises(ValueError, match='protocol mismatch'):
        mb.gradients(mf, calibration=mb.romelt(), geometry='TPSS')
    with pytest.raises(ValueError, match='distinct'):
        mb.gradients(mf, atoms=[])
    mol = _molecule()
    mol.set_nuc_mod(0, gto.mole.dyall_nuc_mod(26))
    with pytest.raises(NotImplementedError, match='point nuclei'):
        mb.gradients(dft.UKS(mol))


def test_small_efg_homogeneity():
    v = np.diag([-.68, -.32, 1.])
    tiny = 1.e-14*v
    q = mb.quadrupole_gradient(tiny, v)
    assert q['splitting_status'] == 'ambiguous_sign'
    assert mb.quadrupole(tiny)['abs_dEQ_mm_s']*1.e14 == pytest.approx(q['d_abs_dEQ_mm_s'])


def test_analytic_ferrate_against_independent_displacements():
    import json
    from benchmarks import mossbauer_grad as mg

    data = json.loads(mg.DATA.read_text())
    np.testing.assert_array_equal(data['direction'], mg.DIRECTION)
    np.testing.assert_array_equal(data['spin'], mg.SPIN)
    for h in mg.STEPS:
        for x in (h, -h):
            a = data['displaced'][str(x)]
            assert a['h'] == x
            assert a['isomer_shift_mm_s'] == pytest.approx(mb.romelt().predict(a['rho0']), abs=1.e-12)
            assert a['dEQ_mm_s'] == pytest.approx(mb.quadrupole(a['V'])['dEQ_mm_s'], abs=1.e-12)
    for side in ('cpu', 'gpu'):
        a = data[side]
        assert a['backend'] == side and a['residual'] < 2.e-11
        assert a['solvent'] == dict(method='COSMO', eps=80.151, equilibrium=True,
                                    surface='SWIG', lebedev_order=29)
        slopes = mg.slopes(data, side)
        assert slopes['rho0'] == pytest.approx(1.16987855)
        assert slopes['dEQ_mm_s'] == pytest.approx(.13341047)
        assert slopes['isomer_shift_mm_s'] == pytest.approx(-.428257255)
        for k, v in slopes.items():
            atol = 2.e-6 if k == 'field_t' else 2.e-7
            np.testing.assert_allclose(v, mg.extrapolate(data, k), atol=atol, rtol=0)
        for k in (*mg.KEYS.values(), 'dA'):
            g = np.array(a[k])
            np.testing.assert_allclose(g.sum(axis=0), 0., atol=1.e-9)
            tol = 1.5e-8 if 'dEQ' in k else 1.e-9
            np.testing.assert_allclose(g, data['cpu'][k], atol=tol, rtol=0)
        g = mb.quadrupole_gradient(a['site']['V'], a['dV'])
        np.testing.assert_allclose(a['d_dEQ_mm_s'], g['d_dEQ_mm_s'], atol=1.e-13)
        np.testing.assert_allclose(a['d_field_t'], -(mg.SPIN @ np.array(a['dA']))/
                                   (mb.FE57.g_ground*mb.MU_N_MHZ_T), atol=1.e-13)
        for powder, tol in ((False, 6.e-6), (True, 9.e-7)):
            values, errors = mg.spectral_slopes(data, side, powder, order=6)
            assert values.shape == (601,) and max(abs(values)) > 1.
            assert errors[0] > 3.8*errors[1] > 3.8**2*errors[2]
            assert max(errors[3:]) < tol
            if side == 'gpu':
                ref, _ = mg.spectral_slopes(data, 'cpu', powder, order=6)
                np.testing.assert_allclose(values, ref, atol=3.e-7, rtol=0)


def test_benchmark_refinement_uses_metric_and_degenerate_blocks():
    from benchmarks.mossbauer_grad import _refine

    s = np.diag([.3, 1., .2, 1.])
    e = np.array([-7., .7, .7, 1.e6])
    h = np.diag(e*s.diagonal())
    rng = np.random.default_rng(17)
    c = np.diag(s.diagonal()**-.5)+1.e-6*rng.normal(size=(4, 4))
    energy, coeff = _refine(e, c, h, s)
    np.testing.assert_allclose(energy, e, rtol=1.e-13, atol=2.e-11)
    np.testing.assert_allclose(coeff.T @ s @ coeff, np.eye(4), atol=2.e-12)
    np.testing.assert_allclose(coeff.T @ h @ coeff, np.diag(e), rtol=1.e-13, atol=2.e-10)
