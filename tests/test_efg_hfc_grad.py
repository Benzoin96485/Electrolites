"""Analytic nuclear derivatives of FC, SD, EFG and contact densities."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.efg_hfc_grad import COORDS, DIRECTION, REFERENCE, TightDIIS
from electrolites import efg_hfc as eh


def _scf(spin=1, xc=None, fitted=False, coord=COORDS):
    elements = ('N' if spin else 'O', 'H', 'H')
    mol = gto.M(atom=list(zip(elements, coord)), unit='Bohr', spin=spin,
                basis='def2-svp', verbose=0)
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        # Deliberately coarse. The gradient of a fixed integration grid
        # here differs substantially from the derivative of the SCF.
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.direct_scf = xc == 'cam-b3lyp'
    mf.chkfile = None
    mf.DIIS = TightDIIS
    mf.diis_space = 12
    mf.run(conv_tol=1e-13, conv_tol_grad=2e-11, max_cycle=200)
    assert mf.converged
    return mf


def _static(mf):
    v = eh.efg(mf)
    a = eh.hfc(mf) if mf.mol.spin else [{} for r in v]
    result = [x | y for x, y in zip(v, a)]
    # Independent evaluation at the moving point, without the trace identity.
    ao = mf.mol.eval_gto('GTOval', mf.mol.atom_coords())
    rho = np.einsum('ki,...ij,kj->...k', ao, mf.make_rdm1(), ao)
    for k, row in enumerate(result):
        row['rho0'] = rho[..., k].sum()
        if mf.mol.spin:
            row['rho_spin'] = rho[0, k] - rho[1, k]
    return result


@pytest.mark.parametrize('spin,xc,fitted', [
    (1, None, False), (0, None, False), (1, 'svwn', False), (1, 'pbe0', False),
    (1, 'pbe0', True), (0, 'pbe0', False), (1, 'tpss', False), (0, 'tpss', False),
    (1, 'cam-b3lyp', False),
])
def test_relaxed_two_steps(spin, xc, fitted):
    args = spin, xc, fitted
    mf = _scf(*args)
    before, env = mf.make_rdm1().copy(), mf.mol._env.copy()
    rows = eh.gradients(mf, tol=1e-11)
    np.testing.assert_array_equal(mf.make_rdm1(), before)
    np.testing.assert_array_equal(mf.mol._env, env)
    assert rows[0]['backend'] == 'cpu'
    assert rows[0]['grid_response'] == bool(xc)
    assert rows[0]['response_residual'] < 1e-8
    keys = ['V', 'V_nuc', 'V_el', 'rho0']
    if spin:
        keys.extend(['A', 'A_dip', 'A_iso', 'rho_spin'])
    else:
        assert 'dA' not in rows[0]
    central = []
    for h in (.008, .004):
        minus, plus = [_static(_scf(*args, COORDS+s*h*DIRECTION)) for s in (-1, 1)]
        central.append({k: np.array([p[k]-m[k] for p, m in zip(plus, minus)])/(2*h)
                        for k in keys})
    for k in keys:
        g = np.array([r['d'+k] for r in rows])
        assert g.shape[:3] == (3, 3, 3)
        tol = 1e-5 if k.startswith('A') else 8e-8
        np.testing.assert_allclose(g.sum(axis=1), 0., atol=tol)
        if k in ('V', 'V_nuc', 'V_el', 'A_dip'):
            np.testing.assert_allclose(g, g.swapaxes(-1, -2), atol=1e-11)
            np.testing.assert_allclose(np.trace(g, axis1=-2, axis2=-1), 0., atol=1e-11)
        actual = np.einsum('sax...,ax->s...', g, DIRECTION)
        extrapolated = (4*central[1][k]-central[0][k])/3
        np.testing.assert_allclose(actual, extrapolated, atol=tol, rtol=0, err_msg=k)
        if k in ('V', 'A'):
            assert abs(actual-central[1][k]).max() < .3*abs(actual-central[0][k]).max()


def test_cartesian_integral_part():
    from electrolites._efg_hfc_grad import _explicit

    # Both spin channels, an arbitrary non-SCF density, and all displacements
    # of the other centers. No response solver or probe motion enters here.
    mol = gto.M(atom=list(zip('NHH', COORDS)), spin=1, basis='def2-svp', cart=True,
                unit='Bohr', verbose=0)
    dm = np.random.default_rng(22).normal(size=(2, mol.nao, mol.nao))
    dm = dm + dm.swapaxes(-1, -2)
    with mol.with_rinv_origin(mol.atom_coord(0)):
        deriv = _explicit(mol, dm)

    def value(displacement):
        m = mol.set_geom_(COORDS+displacement, unit='Bohr', inplace=False)
        return np.array([eh.field_gradient_integrals(m, d, atoms=[0])[0] for d in dm])

    for a in (1, 2):
        for x in range(3):
            delta = np.zeros_like(COORDS)
            delta[a, x] = 1e-4
            actual = (value(delta)-value(-delta))/2e-4
            np.testing.assert_allclose(deriv[:, a, x], actual, atol=2e-7, rtol=1e-7)


def test_hf_rotation_and_isotopes(monkeypatch):
    mf = _scf()
    # A derivative call must neither launch another SCF nor displace nuclei.
    monkeypatch.setattr(mf, 'kernel', lambda *a, **kw: pytest.fail('unexpected SCF'))
    monkeypatch.setattr(mf.mol, 'set_geom_', lambda *a, **kw: pytest.fail('displacement'))
    sites = [2, 0]
    rows = eh.gradients(mf, atoms=sites, tol=1e-11)
    assert [r['atom'] for r in rows] == sites
    a = eh.hfc(mf, atoms=sites)
    v = eh.efg(mf, atoms=sites)
    scaled = eh.hfc_grad(mf, atoms=sites, g_factors={'H': 0., 0: -a[1]['g_N']}, tol=1e-11)
    np.testing.assert_array_equal(scaled[0]['dA'], 0.)
    np.testing.assert_allclose(scaled[1]['dA'], -rows[1]['dA'], atol=1e-9)
    assert 'dV' not in scaled[0]
    for r, ar, vr in zip(rows, a, v):
        np.testing.assert_allclose(r['dA_iso'], 8*np.pi/3*r['prefactor']*r['drho_spin'])
        np.testing.assert_allclose(r['dA'], r['dA_dip']+np.eye(3)*r['dA_iso'][..., None, None])
        for axis in np.eye(3):
            gen = np.cross(axis, np.eye(3)).T
            step = COORDS @ gen.T
            for k in ('V', 'V_nuc', 'V_el', 'A', 'A_dip'):
                x = (ar | vr)[k]
                value = np.einsum('axij,ax->ij', r['d'+k], step)
                np.testing.assert_allclose(value, gen @ x-x @ gen, atol=5e-7, rtol=0)
            for k in ('A_iso', 'rho0', 'rho_spin'):
                assert abs((r['d'+k]*step).sum()) < 5e-7


def test_grid_motion_is_material():
    mf = _scf(xc='pbe0')
    with_grid = eh.gradients(mf, atoms=[0])[0]
    fixed = eh.gradients(mf, atoms=[0], grid_response=False)[0]
    assert not fixed['grid_response']
    assert abs(with_grid['dV']-fixed['dV']).max() > 1e-4
    assert abs(with_grid['dA']-fixed['dA']).max() > 1e-3


def test_zero_virtuals_and_one_atom():
    def he2(r):
        mol = gto.M(atom=f'He 0 0 0; He 0 0 {r}', basis='sto-3g', unit='Bohr', verbose=0)
        return scf.RHF(mol).run()

    v = eh.efg_grad(he2(2.5), atoms=[0])[0]
    assert 'dA' not in v
    minus, plus = [eh.efg(he2(r))[0] for r in (2.4999, 2.5001)]
    for k in ('V', 'rho0'):
        np.testing.assert_allclose(v['d'+k][1, 2], (plus[k]-minus[k])/.0002, atol=5e-9)
    atom = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    grad = eh.gradients(scf.UHF(atom).run())[0]
    for k in ('dA', 'dV', 'drho0', 'drho_spin'):
        np.testing.assert_array_equal(grad[k], 0.)


def test_orca7_uhf():
    data = json.loads(REFERENCE.read_text())
    assert data['orca'] == '7.0.0'
    np.testing.assert_array_equal(data['geometry_bohr'], COORDS)
    np.testing.assert_array_equal(data['direction'], DIRECTION)
    results = eh.gradients(_scf(), tol=1e-11)
    rows = data['methods']['UHF']
    for k, tol in [('A', 2e-5), ('V', 2e-7), ('rho0', 4e-7)]:
        central = [(np.array(r['plus'][k])-r['minus'][k])/(2*r['step']) for r in rows]
        ref = (4*central[2]-central[1])/3
        if k == 'A':
            pfac = np.array([r['prefactor'] for r in results])
            ref *= (pfac/rows[0]['plus']['prefactor'])[:, None, None]
        actual = np.einsum('sax...,ax->s...', np.array([r['d'+k] for r in results]), DIRECTION)
        np.testing.assert_allclose(actual, ref, atol=tol, rtol=0, err_msg=k)


def test_input_guards():
    mf = _scf(spin=0)
    with pytest.raises(ValueError, match='open-shell'):
        eh.hfc_grad(mf)
    for invalid in ([-1], [3], [1.5], [False]):
        with pytest.raises(ValueError, match='indices'):
            eh.efg_grad(mf, invalid)
    with pytest.raises(ValueError, match='boolean'):
        eh.gradients(mf, grid_response='false')
    with pytest.raises(ValueError, match='positive'):
        eh.gradients(mf, tol=-1)
    assert eh.gradients(mf, atoms=[]) == []
    mf.with_x2c = object()
    with pytest.raises(NotImplementedError):
        eh.efg_grad(mf)
    mf.with_x2c = None
    mf.only_dfj = True
    with pytest.raises(NotImplementedError):
        eh.efg_grad(mf)
    mf.only_dfj = False
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        eh.gradients(mf)
    mf = scf.ROHF(_scf().mol).run()
    with pytest.raises(NotImplementedError, match='integer'):
        eh.hfc_grad(mf)
