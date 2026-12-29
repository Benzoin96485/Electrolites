"""Independent displacement, covariance and response checks for spin HFC."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import magnetic_pc_grad as demo
from electrolites import _magnetic_pc_grad as grad
from electrolites import efg_hfc, magnetic_pc
from electrolites.scalar_rel import ScalarHelper, scalar_relativistic


XYZ = np.array([[.12, 0., -.10], [-.4, .8, .5], [1., -.3, .4]])
AXIS = demo.nh.DIRECTION


def ion(pos=XYZ):
    # A contracted basis whose uncontracted kinetic spectrum contains
    # near-degenerate directions. All sites move independently.
    mol = gto.M(atom=list(zip(('He', 'H', 'H'), pos)), spin=1, charge=3, unit='Bohr',
                basis={'He': [[0, [2.8, .35], [.62, .83]], [1, [.78, 1.]]],
                       'H': [[0, [1.9, .3], [.41, .8]]]}, verbose=0)
    mol.set_nuc_mod(0, 5.19)
    return mol


def reference(method, h=0., *, restricted=False):
    mol = ion(XYZ + h*AXIS)
    mf = scf.HF(mol) if restricted else scf.UHF(mol)
    mf = scalar_relativistic(mf, method, grid=(110, 146), light_speed=5.7)
    mf.chkfile = None
    mf.kernel()
    assert mf.converged
    return mf


def five(f, h=.001):
    return (f(-2*h) - 8*f(-h) + 8*f(h) - f(2*h)) / (12*h)


@pytest.mark.parametrize('method, order', [
    ('dkh1', 1), ('dkh2', 1), ('dkh2', 2), ('x2c', 1), ('x2c', 2)])
def test_adjoint_on_nonsymmetric_operators(method, order):
    # Probe the full linear map, not just the nine physical components.
    # Vary S, T, V, W and an AO density while holding the raw operators fixed.
    mol = ion()
    rng = np.random.default_rng(55)
    dm = rng.normal(size=(mol.nao, mol.nao))
    dm = dm + dm.T
    ds = rng.normal(size=(3, mol.nao, mol.nao))
    ds = ds + ds.swapaxes(-1, -2)
    helper = ScalarHelper(mol, method, light_speed=5.7)
    n = helper.get_xmol()[0].nao
    fields = rng.normal(size=(7, n, n))
    axes = np.eye(9)[3:6].reshape(-1, 3, 3)
    _, _, gamma = grad._effective(helper, order, dm, ds, axes)

    def evaluate(i, h):
        x = ScalarHelper(ion(XYZ+h*axes[i]), method, light_speed=5.7)
        op = magnetic_pc._Magnetic(x, order)._transform(fields)
        return np.einsum('aij,ij->a', op, dm + h*ds[i])

    assert_allclose(np.einsum('ij,aij->a', gamma.x, fields), evaluate(0, 0),
                    atol=5e-11, rtol=0)
    diff = [five(lambda h: evaluate(i, h)) for i in range(3)]
    assert_allclose(np.einsum('cij,aij->ca', gamma.d, fields), diff, atol=2e-8, rtol=0)


@pytest.mark.parametrize('method, order, magnetization', [
    ('nr', None, 'charge'), ('dkh2', 0, 'point'), ('dkh1', 1, 'charge'),
    ('dkh2', None, 2.19), ('x2c', 1, 'point'), ('x2c', 2, 'charge'),
    ('zora', 1, 'point'), ('zora', 1, 2.19)])
def test_one_electron(method, order, magnetization):
    options = dict(picture_change=order, magnetization=magnetization,
                   g_factors={0: -1.65, 'H': 2.})
    ref = reference(method)
    sites = [1, 0]
    dirs = np.stack([AXIS, np.zeros_like(AXIS), -2*AXIS])
    original, uncontracted = ref.mol, ref.with_x2c._build()[0]
    old = [m._env.copy() for m in (original, uncontracted)]
    projected = efg_hfc.hfc_grad(ref, sites, directions=dirs, **options)
    cart = efg_hfc.hfc_grad(ref, sites, **options)
    for env, m in zip(old, (original, uncontracted)):
        assert np.array_equal(env, m._env)
    assert [r['atom'] for r in projected] == sites
    assert [r['g_N'] for r in projected] == [2., -1.65]
    n, = efg_hfc.hfc_grad(reference(method, restricted=True), [0], directions=AXIS, **options)
    assert_allclose(n['dA'][0], projected[1]['dA'][0], atol=1e-8, rtol=0)

    def f(h):
        values = efg_hfc.hfc(reference(method, h), sites, **options)
        return np.array([np.r_[v['A'].ravel()/p['prefactor'], v['rho_spin']]
                         for v, p in zip(values, projected)])

    derivatives = five(f)
    for actual, full, fd in zip(projected, cart, derivatives):
        assert actual['response_residual'] == 0
        assert actual['backend'] == 'cpu'
        a, rho = actual['dA'], actual['drho_spin']
        assert_allclose(a, np.einsum('pax,axij->pij', dirs, full['dA']), atol=1e-9, rtol=0)
        assert_allclose(rho, np.einsum('pax,ax->p', dirs, full['drho_spin']), atol=1e-12, rtol=0)
        assert_allclose(full['dA'].sum(axis=0), 0., atol=2e-9)
        assert_allclose(full['drho_spin'].sum(axis=0), 0., atol=1e-11)
        assert_allclose(a, np.eye(3)*actual['dA_iso'][:, None, None] +
                        actual['dA_dip'] + actual['dA_antisym'], atol=5e-13, rtol=0)
        assert_allclose(np.trace(actual['dA_dip'], axis1=1, axis2=2), 0., atol=5e-13)
        assert_allclose(np.r_[a[0].ravel()/actual['prefactor'], rho[0]], fd,
                        atol=3e-9, rtol=0)



@pytest.mark.parametrize('method', ['dkh1', 'dkh2', 'x2c'])
def test_rotation_of_all_components(method):
    # d(R A R^T)/dtheta = omega A - A omega. Mirroring only a triangle
    # before rotating fails for this nonsymmetric spin tensor.
    omega = np.array([[0., -1., -.4], [1., 0., .2], [.4, -.2, 0.]])
    mf = reference(method)
    rows = efg_hfc.hfc_grad(mf, directions=XYZ @ omega.T)
    assert max(np.linalg.norm(row['dA_antisym']) for row in rows) > 1e-4
    for g, value in zip(rows, efg_hfc.hfc(mf)):
        a = value['A']
        assert_allclose(g['dA'][0], omega @ a - a @ omega, atol=3.e-9, rtol=0)
        assert_allclose(g['drho_spin'], 0., atol=1e-11)


def test_nonrelativistic_agreement_and_limits():
    mf = demo.nh2(None, 'HF', 0.)
    x = demo.nh2('nr', 'HF', 0.)
    nr = efg_hfc.hfc_grad(mf, directions=AXIS)
    for i, r in enumerate(efg_hfc.hfc_grad(x, directions=AXIS)):
        for key in ('dA', 'dA_iso', 'dA_dip', 'drho_spin'):
            assert_allclose(r[key], nr[i][key], atol=3e-6, rtol=1e-10)
        assert_allclose(r['dA_antisym'], 0., atol=2e-10)
        assert_allclose(r['dA_iso'], r['prefactor'] * 8*np.pi/3 * r['drho_spin'],
                        atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match='scalar_relativistic'):
        efg_hfc.hfc_grad(mf, picture_change=1)
    with pytest.raises(NotImplementedError):
        efg_hfc.efg_grad(x)


def test_validation_and_zeros():
    x = reference('dkh1')
    assert efg_hfc.hfc_grad(x, []) == []
    zero = efg_hfc.hfc_grad(x, [1], directions=np.zeros((2, 3, 3)))[0]
    assert zero['dA'].shape == (2, 3, 3) and not zero['dA'].any()
    assert not zero['drho_spin'].any()
    cases = [dict(atoms=[True]), dict(atoms=[3]), dict(picture_change=True),
             dict(picture_change=2), dict(magnetization=-1), dict(magnetization=np.nan),
             dict(directions=np.ones((1, 3))), dict(directions=np.nan*AXIS),
             dict(tol=0.), dict(grid_response=1)]
    for invalid in cases:
        with pytest.raises(ValueError):
            efg_hfc.hfc_grad(x, **invalid)
    x.with_x2c.light_speed += 2
    with pytest.raises(ValueError, match='settings changed'):
        efg_hfc.hfc_grad(x, picture_change=0)
    x = reference('zora')
    x.with_x2c.reset()
    with pytest.raises(ValueError, match='settings changed'):
        efg_hfc.hfc_grad(x)
    x = reference('x2c')
    x.converged = False
    with pytest.raises(ValueError, match='converge'):
        efg_hfc.hfc_grad(x)
    single = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    row, = efg_hfc.hfc_grad(scalar_relativistic(scf.HF(single), 'x2c').run())
    assert row['dA'].shape == (1, 3, 3, 3) and not row['dA'].any()
    x = scalar_relativistic(scf.UHF(ion()), one_centre=True).run()
    with pytest.raises(NotImplementedError, match='one-centre'):
        efg_hfc.hfc_grad(x)
    y = scalar_relativistic(scf.UHF(ion()).run(), 'x2c', light_speed=5.7)
    with pytest.raises(ValueError, match='rerun SCF'):
        efg_hfc.hfc_grad(y)
    z = demo.nh2('dkh2', 'HF', 0.)
    z.mo_energy[0, 0] += .1
    with pytest.raises(ValueError, match='orbitals disagree'):
        efg_hfc.hfc_grad(z)


@pytest.mark.parametrize('method, xc, df', [('dkh2', 'HF', True), ('x2c', 'PBE0', False)])
def test_relaxed_radical(method, xc, df):
    def solve(h):
        return demo.nh2(method, xc, h, df=df, finite=True, speed=17.)

    mf = solve(0.)
    r, = efg_hfc.hfc_grad(mf, [0], directions=AXIS, tol=1e-11)
    assert r['response_residual'] < 1e-10
    assert r['grid_response'] == (xc != 'HF')
    assert r['magnetization_zeta'] == 13.17

    def displaced(h):
        p, = efg_hfc.hfc(solve(h), [0])
        return np.r_[p['A'].ravel()/r['prefactor'], p['rho_spin']]

    assert_allclose(np.r_[r['dA'].ravel()/r['prefactor'], r['drho_spin']],
                    five(displaced, h=.0015), atol=2e-8, rtol=0)


@pytest.mark.parametrize('case', demo.CASES)
def test_orca_displacements(case):
    data = json.loads(demo.ARCHIVE.read_text())
    assert data['step'] == demo.STEP
    assert_allclose(data['direction'], demo.AXIS, atol=0., rtol=0)
    r = demo.compare(case, data['data'][case])
    # Consecutive refinements and the zero-step Richardson limit.
    assert .04 < r[2]['pauli']/r[1]['pauli'] < .09
    final = r[-1]
    assert final['energy'] < 2e-9 and final['pauli'] < 6e-8
    assert final['iso'] < 6e-7 and final['mirror'] < 6e-7
    if case in ('nr0', 'dkh20'):
        assert final['sd'] < 6e-7
    elif case.startswith('dkh'):
        assert .007 < final['sd'] < .008
    else:
        assert 3e-5 < final['sd'] < 4e-5

@pytest.mark.parametrize('method', ['dkh2', 'x2c', 'zora'])
def test_stale_nucleus(method):
    ref = reference(method)
    ref.mol.set_nuc_mod(0, 1.1)
    with pytest.raises(ValueError, match='nuclei changed'):
        ref.get_hcore()
    with pytest.raises(ValueError, match='nuclei changed'):
        efg_hfc.hfc_grad(ref)
    if method != 'zora':
        ref.with_x2c.reset()
        with pytest.raises(ValueError, match='nuclei changed'):
            efg_hfc.hfc_grad(ref)
    ref.reset().kernel()
    assert np.isfinite(efg_hfc.hfc_grad(ref)[0]['dA']).all()


def test_wrapping_converged_light_molecule_needs_new_solution():
    mol = gto.M(atom='H 0 0 0; H .18 1.5 -.05; H .3 .26 1.77',
                spin=1, basis='sto-3g', verbose=0)
    nr = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)
    ref = scalar_relativistic(nr, 'dkh2')
    with pytest.raises(ValueError, match='rerun SCF'):
        efg_hfc.hfc_grad(ref)
    ref.conv_tol_grad = 1e-8
    ref.kernel(dm0=nr.make_rdm1())
    assert np.isfinite(efg_hfc.hfc_grad(ref)[0]['dA']).all()
