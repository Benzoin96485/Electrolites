"""Thermal derivatives of native GFN populations on fixed-spin branches."""

import numpy as np
import pytest
from pyscf import gto

from benchmarks import gfn_moist_fod_orca as ref
from electrolites import gfn0_data
from test_gfn import FOD, gfn, require_data, system


@pytest.mark.parametrize('key', sorted(FOD))
def test_previous_gas_fod(gfn, key):
    method, name, t = key.split('_')
    sp = method.startswith('sp')
    if sp:
        require_data()
    mf = gfn(system(name), int(method[-1]), temperature=int(t), spin_polarized=sp).run()
    result = mf.fod_analysis()
    ref = FOD[key]
    assert abs(result.n_fod-ref['fod']) < 2.e-5
    np.testing.assert_allclose(result.charge_column, ref['fod_charge_column'], atol=2.e-5, rtol=0.)
    raw = mf.fod()
    if sp:
        np.testing.assert_allclose(result.n_fod_spin, np.einsum('aij,ij->a', raw, mf.get_ovlp()),
                                   rtol=0., atol=1.e-13)
        raw = raw.sum(0)
    else:
        assert result.n_fod_spin is None
    np.testing.assert_array_equal(result.dm_fod, raw)
    assert abs(np.sum(result.dm_fod*mf.get_ovlp())-result.n_fod) < 1.e-13
    np.testing.assert_allclose(result.atom_fod, np.bincount(mf.basis.atom, result.shell_fod),
                               atol=1.e-13, rtol=0.)
    assert result.orbital_fod.shape == (mf.mol.natm, 9)
    if method == 'GFN1' and name == 'oh':
        assert len(result.shell_fod) == 4
        assert result.orbital_fod[1, 0] == sum(result.shell_fod[-2:])


def test_common_orbital_count(gfn):
    # With four unpaired electrons the shared-orbital convention includes
    # them in the hole count. Per-spin thermal holes give a different sum.
    mf = gfn(system('fecl2'), 2, temperature=5000.).run()
    x = mf.fod_analysis()
    assert 4. < x.n_fod < 4.01
    f = mf.occupations
    assert abs(x.n_fod-np.minimum(f, 1.-f).sum()) > 1.
    np.testing.assert_allclose(x.charge_column+x.atom_fod, [8, 7, 7], atol=1.e-14, rtol=0.)
    assert abs(mf.charges.sum()) < 1.e-12
    assert abs(x.charge_column.sum()+x.n_fod-22) < 1.e-12
    assert x.orbital_fod.min() < 0.  # signed Mulliken contributions


def thermal_fd(gfn, key, device):
    c = ref.CASES[key] if key in ref.CASES else ref.CASES['GFN1/water/gas']
    if c.spin or c.model == 'alpb':
        require_data()
    kw = c.settings()
    t = kw.pop('temperature')
    if key == 'xtb-cosmo':
        if not gfn0_data.archive_path().is_file():
            pytest.skip('need the optional xTB 6.8.0 archive')
        kw.update(model='xtb-cosmo', solvent='water')
    opts = kw.get('moist_options', {})
    if 'slic' in opts:
        opts['newton_tol'] = 1.e-13
    if c.model == 'lpb':
        opts.pop('kappa')
        opts.update(ionic_strength=.15, temperature=298.15)

    def run(temp):
        return gfn(system(c.name), c.gfn, temperature=temp, device=device,
                   conv_tol=2.e-12, **kw)

    mf = run(t).run()
    state = mf.make_rdm1()
    if 'slic' in opts:
        interface = mf._model.moist.interface
        q = interface.q
        info = interface.newton_info.copy()
    r = mf.thermal_response(tol=1.e-11)
    assert r.lowest_curvature > 1.e-7 and r.residual < 1.e-9
    assert r.entropy > 0 and r.d_free_energy == -r.entropy
    assert r.heat_capacity >= 0 and r.d2_free_energy == pytest.approx(-r.heat_capacity/t)
    assert abs(r.internal_energy-(mf.e_tot+t*r.entropy)) < 1.e-14
    assert r.d_fod is not None
    np.testing.assert_array_equal(state, mf.make_rdm1())
    if 'slic' in opts:
        assert interface.q is q and interface.newton_info == info
        assert interface.newton_info is mf.with_solvent.solver_info['gfn_newton']
    if c.model == 'lpb':
        assert mf.with_solvent.temperature == 298.15

    h = 3.
    points = [run(t+h*i).run(state) for i in ref.OFFSETS]

    def fd(fn):
        a, b, c, d = map(fn, points)
        return (a-8*b+8*c-d)/(12*h)

    assert abs(fd(lambda x: x.e_tot)-r.d_free_energy) < 1.e-12
    assert abs(fd(lambda x: x.e_tot-x.components['entropy'])-r.heat_capacity) < 1.e-12
    actual = fd(lambda x: x.make_rdm1(spin_resolved=True))
    np.testing.assert_allclose(actual, r.d_density, rtol=0., atol=5.e-11)
    np.testing.assert_allclose(np.einsum('aij,ij->a', r.d_density, mf.get_ovlp()), 0.,
                               rtol=0., atol=1.e-14)
    eps = np.broadcast_to(mf.mo_energy, mf.occupations.shape)
    assert abs(np.sum(eps*r.d_occupations)-r.heat_capacity) < 1.e-14
    np.testing.assert_allclose(r.d_occupations, fd(lambda x: x.occupations),
                               rtol=0., atol=5.e-11)
    for name in ('n_fod', 'weights', 'atom_fod', 'shell_fod', 'orbital_fod', 'dm_fod',
                 'charge_column', 'n_fod_spin'):
        if name == 'n_fod_spin' and not c.spin:
            continue
        expected = fd(lambda x: getattr(x.fod_analysis(), name))
        np.testing.assert_allclose(getattr(r.d_fod, name), expected, rtol=0., atol=5.e-11)


@pytest.mark.parametrize('key', [*ref.STEPS, 'xtb-cosmo'])
def test_analytic_thermal_response(gfn, key):
    thermal_fd(gfn, key, 'cpu')


def test_degenerate_boundary(gfn):
    require_data()
    mf = gfn(system('oh'), 2, spin_polarized=True, temperature=1500.).run()
    assert abs(mf.fod_analysis().n_fod-1.) < 1.e-8
    r = mf.thermal_response()
    assert r.minimum_gap < 1.e-10 and r.d_fod is None
    assert r.d_free_energy < 0. and np.isfinite(r.d_density).all()
    # At 300 K the same equal occupation branch is not a minimum.
    saddle = gfn(system('oh'), 2, spin_polarized=True, resolve_degeneracy=False).run()
    assert saddle.stability().eigenvalues[0] < 0
    with pytest.raises(RuntimeError, match='stable regular branch'):
        saddle.thermal_response()


def test_dense_iterative_and_guards(gfn):
    c = ref.CASES['GFN2/water/joint']
    mf = gfn(system('water'), 2, **c.settings())
    for fn in (mf.fod_analysis, mf.thermal_response):
        with pytest.raises(RuntimeError, match='converged'):
            fn()
    mf.run()
    a, b = [mf.thermal_response(method=s) for s in ('dense', 'iterative')]
    np.testing.assert_allclose(a.d_density, b.d_density, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(a.d_fod.dm_fod, b.d_fod.dm_fod, atol=1.e-12, rtol=0.)
    assert abs(a.lowest_curvature-b.lowest_curvature) < 1.e-9
    assert mf.thermal_response(gap_tol=1.).d_fod is None
    with pytest.raises(RuntimeError, match='stable regular branch'):
        mf.thermal_response(threshold=1.)
    for kw in ({'tol': -1}, {'cutoff': 0}, {'gap_tol': np.nan}, {'threshold': True},
               {'method': 'qr'}, {'max_cycle': 0}):
        with pytest.raises(ValueError):
            mf.thermal_response(**kw)
    mf.temperature += 1.
    for fn in (mf.fod_analysis, mf.thermal_response):
        with pytest.raises(RuntimeError, match='model changed'):
            fn()


def test_empty_valence_space(gfn):
    mf = gfn(gto.M(atom='Na 0 0 0', charge=1, verbose=0), 2).run()
    r = mf.thermal_response()
    assert r.dimension == 0 and r.entropy == r.heat_capacity == 0.
    assert r.d_fod.n_fod == 0.
    assert not r.d_density.any() and not r.d_fod.dm_fod.any()
