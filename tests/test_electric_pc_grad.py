"""Scalar EFG, contact-density, hyperfine and spectrum derivatives."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, scf

from benchmarks import electric_pc_grad as demo
from electrolites import _electric_pc_grad as pc, _scalar_property_grad as response
from electrolites import efg_hfc as eh, mossbauer
from electrolites.scalar_rel import ScalarHelper, scalar_relativistic
from test_magnetic_pc_grad import AXIS, XYZ, five, ion, reference


def closed(method, h=0., *, ks=False, one_centre=False, df=False):
    mol = ion(XYZ + h*AXIS)
    mol.spin = mol.charge = 0
    if ks:
        x = dft.RKS(mol, xc='pbe0')
        x.grids.level, x.small_rho_cutoff = 0, 0.
    else:
        x = scf.RHF(mol)
    mf = scalar_relativistic(x, method, light_speed=5.7, one_centre=one_centre)
    if df:
        mf = mf.density_fit(auxbasis='weigend')
    mf.conv_tol = 1.e-13
    mf.conv_tol_grad = 1.e-10
    mf.chkfile = None
    mf.kernel()
    assert mf.converged
    return mf


def flat(rows, prefix=''):
    return np.hstack([np.r_[r[prefix+'V'].ravel(), r[prefix+'rho0']] for r in rows])


@pytest.mark.parametrize('method, one_centre', [
    ('dkh1', False), ('dkh2', False), ('x2c', False), ('dkh2', True), ('x2c', True)])
def test_adjoint_on_independent_electric_probes(method, one_centre):
    # Deliberately unrelated V, W probes. The static implementation
    # differentiates the Hamiltonian in each field, without adjoints.
    rng = np.random.default_rng(942)

    def symmetric(*shape):
        m = rng.normal(size=shape)
        return m + m.swapaxes(-1, -2)

    def helper(h):
        return ScalarHelper(ion(XYZ + h*AXIS), method, light_speed=5.7, one_centre=one_centre)

    ref = helper(0.)
    n = ref.mol.nao
    m = ref.get_xmol()[0].nao
    v, w = symmetric(2, 4, m, m)
    v[0] = 0.
    w[1] = 0.
    d, dd = symmetric(2, n, n)
    (ll, ss), _ = response._effective(ref, AXIS[None], charge=(d, dd[None]))

    def value(h):
        return np.einsum('aij,ij->a', helper(h).operator(v, w), d+h*dd)

    assert_allclose(np.einsum('ij,aij->a', ll.x, v) + np.einsum('ij,aij->a', ss.x, w),
                    value(0.), atol=5e-11, rtol=0)
    assert_allclose(np.einsum('ij,aij->a', ll.d[0], v) + np.einsum('ij,aij->a', ss.d[0], w),
                    five(value), atol=2e-8, rtol=0)


@pytest.mark.parametrize('cart', [True, False])
def test_fifth_derivative_integral(cart):
    # Pure p.Gp contraction on a mixed s,p,d basis. The Gaussian width
    # is intentionally large on the scale of the bond.
    def ref(h):
        mol = gto.M(atom=list(zip(('He', 'H', 'H'), XYZ+h*AXIS)), unit='Bohr',
                    basis='cc-pvdz', verbose=0, cart=cart)
        mol.set_nuc_mod(0, 1.32)
        return ScalarHelper(mol)

    mol = ref(0.).get_xmol()[0]
    rng = np.random.default_rng(277)
    dm = rng.normal(size=(mol.nao, mol.nao))
    dm = .5 * (dm+dm.T)
    probe = pc._MomentumProbe(mol, dm)
    for k, zeta in ((0, 1.32), (1, 0.)):
        def value(h):
            w = ref(h).field_gradient_operator(k)[1]
            return np.einsum('aij,ij->a', w, dm).reshape(3, 3)

        explicit = probe.explicit(mol.atom_coord(k), zeta)
        slope = np.einsum('ax,axij->ij', AXIS - AXIS[k], explicit)
        assert_allclose(slope, five(value, h=.0015), rtol=2e-8, atol=2e-7)


@pytest.mark.parametrize('method, ks, one_centre, df', [
    ('nr', False, False, False), ('dkh1', False, False, True),
    ('dkh2', True, False, False), ('x2c', True, False, True),
    ('dkh1', False, True, False), ('dkh2', False, True, False), ('x2c', False, True, False)])
def test_closed_shell(method, ks, one_centre, df):
    def solve(h):
        return closed(method, h, ks=ks, df=df, one_centre=one_centre)

    mf = solve(0.)
    sites = [2, 0]
    rows = eh.gradients(mf, sites, directions=AXIS)
    assert [r['atom'] for r in rows] == sites
    assert all(r['grid_response'] == ks and r['backend'] == 'cpu' for r in rows)
    assert all('dA' not in r and r['response_residual'] < 2.e-9 for r in rows)
    assert_allclose(flat(rows, 'd'), five(lambda h: flat(eh.efg(solve(h), sites))),
                    atol=2.e-8, rtol=0)


@pytest.mark.parametrize('method', ['nr', 'dkh1', 'dkh2', 'x2c'])
def test_covariance_and_modes(method):
    mf = reference(method)
    omega = np.array([[0., -.75, -.25], [.75, 0., .39], [.25, -.39, 0.]])
    modes = np.stack([AXIS, XYZ @ omega.T, -2.*AXIS, np.zeros_like(XYZ)])
    env = [m._env.copy() for m in (mf.mol, mf.with_x2c._build()[0])]
    full = eh.efg_grad(mf)
    moving = eh.gradients(mf, directions=modes)
    assert all('dA' not in r for r in full)
    for q, g, val in zip(full, moving, eh.efg(mf)):
        assert_allclose(g['dV'], g['dV_el'] + g['dV_nuc'], atol=1e-13, rtol=0)
        assert_allclose(g['dV'].trace(axis1=-1, axis2=-2), 0., atol=1e-12)
        for key in ('dV', 'dV_el', 'dV_nuc', 'drho0'):
            assert_allclose(q[key].sum(axis=0), 0., atol=2e-10)
            assert_allclose(g[key], np.tensordot(modes, q[key], axes=2), atol=5e-10, rtol=0)
        v = val['V']
        assert_allclose(g['dV'][1], omega @ v - v @ omega, atol=2e-10, rtol=0)
        assert_allclose(g['drho0'][1], 0., atol=2e-10)
    for old, mol in zip(env, (mf.mol, mf.with_x2c._build()[0])):
        assert np.array_equal(old, mol._env)
    assert_allclose(flat(eh.efg_grad(mf, directions=AXIS), 'd'),
                    five(lambda h: flat(eh.efg(reference(method, h)))), atol=2.e-8, rtol=0)


@pytest.mark.parametrize('method', ['nr', 'dkh1', 'dkh2', 'x2c'])
def test_beta_electron(method):
    mol = ion()
    mol.spin = -1
    beta = scalar_relativistic(scf.UHF(mol), method, light_speed=5.7).run()
    assert not beta.mo_occ[0].any()
    rows = eh.gradients(beta, directions=AXIS)
    assert all('dA' not in r for r in rows)
    assert_allclose(flat(rows, 'd'), flat(eh.efg_grad(reference(method), directions=AXIS), 'd'),
                    atol=1.e-10, rtol=0)


def test_nr_and_combined_response(monkeypatch):
    bare = demo.spin.nh2(None, 'HF', 0.)
    nr = demo.spin.nh2('nr', 'HF', 0.)
    assert_allclose(flat(eh.efg_grad(nr, directions=AXIS), 'd'),
                    flat(eh.efg_grad(bare, directions=AXIS), 'd'), atol=2.e-8, rtol=0)
    mf = demo.spin.nh2('x2c', 'PBE0', 0., df=True, finite=True, speed=17.)
    electric = eh.efg_grad(mf, directions=AXIS)
    magnetic = eh.hfc_grad(mf, directions=AXIS)
    calls = []

    def wrap(name):
        fn = getattr(response, name)

        def count(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)
        monkeypatch.setattr(response, name, count)

    for name in ('_response', '_X2CDensity', '_integral_blocks'):
        wrap(name)
    both = eh.gradients(mf, directions=AXIS)
    assert sorted(calls) == ['_X2CDensity', '_integral_blocks', '_response']
    for e, s, b in zip(electric, magnetic, both):
        for key in ('dV', 'dV_el', 'dV_nuc', 'drho0'):
            assert_allclose(b[key], e[key], rtol=0, atol=2e-10)
        for key in ('dA', 'dA_antisym', 'drho_spin'):
            assert_allclose(b[key], s[key], rtol=0, atol=2e-8)


def test_limits_and_zeros():
    mf = reference('dkh2')
    assert eh.efg_grad(mf, []) == []
    row, = eh.efg_grad(mf, [2], directions=np.zeros((2, 3, 3)))
    assert not row['dV'].any() and not row['drho0'].any()
    assert row['dV'].shape == (2, 3, 3)
    with pytest.raises(NotImplementedError, match='ZORA'):
        eh.efg_grad(reference('zora'))
    mf.mol.set_nuc_mod(0, 3.)
    with pytest.raises(ValueError, match='nuclei changed'):
        eh.efg_grad(mf)
    ref = closed('x2c')
    with pytest.raises(ValueError, match='open-shell'):
        eh.hfc_grad(ref)
    with pytest.raises(NotImplementedError):
        eh.efg_grad(ref.undo_x2c().sfx2c1e())


@pytest.mark.parametrize('case', demo.CASES['carbon'])
def test_displaced_orca_ion(case):
    data = json.loads(demo.ARCHIVE.read_text())['carbon']
    assert data['step'] == demo.spin.STEP
    assert np.array_equal(data['direction'], demo.spin.AXIS)
    series = demo.compare('carbon', case, data[case])
    assert .05 < series[-2]['v']/series[-3]['v'] < .08
    assert series[-1]['v'] < 5e-8
    assert series[-1]['rho'] < 8e-7
    assert series[-1]['static_v'] < 1.e-9
    assert series[-1]['static_rho'] < 1.e-9


@pytest.mark.parametrize('case', demo.CASES['iron'])
def test_displaced_orca_iron(case):
    data = json.loads(demo.ARCHIVE.read_text())['iron']
    assert data['step'] == demo.FE_STEP
    assert np.array_equal(data['direction'], demo.FE_DIR)
    row = demo.compare('iron', case, data[case])[-1]
    # These are intentionally sensitive to amplification of roundoff in
    # the poorly conditioned decontracted primitive metric of iron.
    assert row['energy'] < 1.e-8 and row['spin'] < 1.e-6
    assert row['static_v'] < 1.5e-8 and row['static_rho'] < 1.e-8
    assert row['v'] < 6.e-7 and row['rho'] < 8.e-7
    assert row['iso'] < 5.e-7 and row['mirror'] < 6.e-7
    if case.startswith('dkh'):
        assert 7e-5 < row['sd'] < 1.3e-4
    else:
        assert row['sd'] < 5.e-7


def test_archive_integrity():
    archive = json.loads(demo.ARCHIVE.read_text())
    assert archive['version'] == 'ORCA 7.0.0 UHF'
    rows = archive['carbon']['nr0']
    rows['1'][1] = 1.75
    with pytest.raises(ValueError, match='SCF solutions'):
        demo.compare('carbon', 'nr0', rows)
    rows['1'][1] = np.nan
    with pytest.raises(ValueError, match='invalid'):
        demo.compare('carbon', 'nr0', rows)
    del rows['1']
    with pytest.raises(ValueError, match='displacement grid'):
        demo.compare('carbon', 'nr0', rows)


def test_finite_iron_spectrum():
    case = 'dkh22_gauss'
    mf = demo.iron(case)
    opts = dict(geometry='model', calibration=demo.standard(mf))
    row, = mossbauer.gradients(mf, directions=demo.FE_DIR, **opts)
    assert 'dA' not in row and row['splitting_status'] == 'regular'
    assert_allclose(row['d_doublet_mm_s'].mean(axis=1), -.41*row['drho0'], atol=2e-12, rtol=0)
    opts['spin'] = demo.FE_SPIN
    grad = demo.spectrum(mf, opts, gradient=True)
    assert_allclose(row['dV'][0], grad['efg'], atol=1e-7, rtol=0)
    assert_allclose(row['drho0'][0], grad['rho'], atol=1e-8, rtol=0)
    samples = {}
    for k in (-2, -1, 1, 2):
        trial = demo.iron(case, k*.002, mf.make_rdm1())
        samples[k] = demo.spectrum(trial, opts)
    for key, atol in dict(efg=6.e-6, rho=3.e-6, field=3.e-5, shift=2.e-6,
                          splitting=2.e-5, profile=5.e-5).items():
        slope = demo.spin._five({k: r[key] for k, r in samples.items()}, 1, .002)
        assert_allclose(grad[key], slope, rtol=0, atol=atol)
    with pytest.raises(ValueError, match='protocol|method|hamiltonian'):
        mossbauer.gradients(mf, geometry='model', calibration=mossbauer.romelt())
