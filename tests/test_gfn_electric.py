"""Independent field, geometry and temperature derivatives of GFN free energies."""
import numpy as np
from pyscf import gto
import pytest

from benchmarks import gfn_electric_orca as ref
from electrolites import gfn0_data, xtb
from test_gfn import gfn, require_data, system


CASES = ['GFN1/water/gas/12000', 'GFN2/water/alpb/300', 'spGFN2/fecl2/joint/5000',
         'spGFN1/fecl2/alpb/5000', 'GFN2/fecl2/gas/5000', 'GFN2/formate/cpcm/300',
         'GFN1/ammonium/iefpcm/300', 'GFN1/water/lpb/300', 'GFN2/water/nle/300',
         'GFN1/water/joint/300', 'xtb-cosmo']


def check_field(gfn, key, device):
    s = ref.SERIES[key if key != 'xtb-cosmo' else 'GFN2/water/gas/300']
    if s.model == 'alpb' or s.base.spin:
        require_data()
    mol = ref.pv.molecule(s.geometry)
    if s.name == 'fecl2':
        # Bend the nearly linear molecule to resolve the Fe d levels
        # for individual occupation and FOD projector differences.
        xyz = mol.atom_coords()
        xyz[1] += ([1.4, -.48, -.28] if s.model == 'alpb' else [.5, -.18, .06])
        mol = mol.set_geom_(xyz, unit='bohr', inplace=False)
    kw = s.base.settings()
    if key == 'xtb-cosmo':
        if not gfn0_data.archive_path().is_file():
            pytest.skip('need the optional xTB 6.8.0 archive')
        kw.update(model='xtb-cosmo', solvent='water')
    opts = kw.get('moist_options', {})
    if 'slic' in opts:
        opts['newton_tol'] = 1.e-13
    field = np.array([.0007, -.0003, .0002])
    direction = np.array([.5, -.31, .64])
    origin = np.array([.64, -.22, 2.])

    def run(f, geom=mol, dm=None):
        return gfn(geom, s.base.gfn, field=f, field_origin=origin,
                   device=device, conv_tol=2.e-13, **kw).run(dm)

    mf = run(field)
    dm = mf.make_rdm1()
    interface = getattr(mf._model.moist, 'interface', None)
    if interface is not None:
        q, state = interface.q, interface.newton_info.copy()
    r = mf.electric_response(tol=2.e-11)
    if interface is not None:
        assert q is interface.q and interface.newton_info == state
        assert interface.newton_info is mf.with_solvent.solver_info['gfn_newton']
    assert abs(sum(mf.components.values())-mf.e_tot) < 2.e-14
    assert abs(mf.components['field']+field@mf.dipole()) < 1.e-14
    np.testing.assert_allclose(mf.gradient().sum(0), -mf.charge*field, rtol=0., atol=2.e-10)
    np.testing.assert_allclose(mf.dipole([0., 0., 0.]), r.dipole+mf.charge*origin,
                               rtol=0., atol=1.e-13)
    assert r.residuals.max() < 3.e-11 and r.lowest_curvature > 0.
    np.testing.assert_allclose(r.polarizability, r.polarizability.T, rtol=0., atol=1.e-8)
    np.testing.assert_allclose(np.einsum('xsij,ij->xs', r.d_density, mf.get_ovlp()),
                               0., rtol=0., atol=1.e-12)
    direct = -np.einsum('xij,ysij->xy', mf.basis.moments(1)[1], r.d_density)
    np.testing.assert_allclose(r.polarizability, direct, rtol=0., atol=1.e-11)

    h = 5.e-5
    if s.name == 'fecl2':
        h = 2.e-5 if s.model == 'alpb' else 1.e-5
    points = [run(field+k*h*direction, dm=dm) for k in ref.pv.OFFSETS]

    def fd(fn):
        a, b, c, d = map(fn, points)
        return (a-8*b+8*c-d)/(12*h)

    def along(tensor):
        return np.tensordot(direction, tensor, axes=1)

    assert abs(fd(lambda a: a.e_tot)+r.dipole@direction) < 8.e-9
    np.testing.assert_allclose(fd(lambda a: a.dipole()), r.polarizability@direction,
                               rtol=0., atol=3.e-7)
    np.testing.assert_allclose(fd(lambda a: a.make_rdm1(spin_resolved=True)), along(r.d_density),
                               rtol=0., atol=3.e-7)
    np.testing.assert_allclose(fd(lambda a: a.occupations), along(r.d_occupations),
                               rtol=0., atol=3.e-7)
    assert r.d_fod is not None
    for name in ('n_fod', 'weights', 'atom_fod', 'shell_fod', 'orbital_fod', 'dm_fod',
                 'charge_column', 'n_fod_spin'):
        if name == 'n_fod_spin' and not s.base.spin:
            continue
        actual = along(np.stack([getattr(fod, name) for fod in r.d_fod]))
        expected = fd(lambda x: getattr(x.fod_analysis(), name))
        np.testing.assert_allclose(actual, expected, rtol=0., atol=5.e-7)

    # Mixed derivative ∂S/∂F = ∂μ/∂T at a nonzero reference field.
    dr = mf.thermal_response(tol=2.e-11).d_density
    d_mu = -np.einsum('xij,sij->x', mf.basis.moments(1)[1], dr)
    d_s = fd(lambda x: -x.components['entropy']/x.temperature)
    assert abs(d_s-direction@d_mu) < 1.e-10

    # Numerical geometry derivative with the field and origin held fixed.
    shifts = np.zeros_like(mf.xyz)
    shifts[1] = [.2, .6, -.4]
    shift = 2.e-4
    displaced = [mol.set_geom_(mf.xyz+j*shift*shifts, unit='bohr', inplace=False) for j in (-1, 1)]
    minus, plus = [run(field, geom) for geom in displaced]
    derivative = (plus.e_tot-minus.e_tot)/(2*shift)
    assert abs(derivative-(mf.gradient()*shifts).sum()) < 1.e-7


@pytest.mark.parametrize('key', CASES)
def test_field(gfn, key):
    check_field(gfn, key, 'cpu')


@pytest.mark.parametrize('level', [1, 2])
def test_frozen_alpb(gfn, level, monkeypatch):
    """Explicitly hold the whole ALPB potential at its reference value."""
    require_data()
    from electrolites._gfn_alpb import ALPB
    mol = system('water')
    mf = gfn(mol, level, solvent='water', conv_tol=2.e-13).run()
    full = mf.electric_response()
    frozen = mf.electric_response(freeze_solvent=True)
    assert frozen.freeze_solvent and not full.freeze_solvent
    assert abs(full.polarizability-frozen.polarizability).max() > .1
    fixed = mf._model.value(mf.charges)
    original = ALPB.energy

    def linear(self, charges):
        q = fixed+self.cm5
        value = original(self, fixed)
        value['electrostatic_solvation'] += (charges-fixed)@(self.matrix@q)
        value['hydrogen_bond'] += (charges-fixed)@(2*self.hydrogen*q)
        return value

    monkeypatch.setattr(ALPB, 'energy', linear)
    h = .00015
    for axis, direction in enumerate(np.eye(3)):
        points = [gfn(mol, level, solvent='water', field=k*h*direction, conv_tol=2.e-13).run()
                  for k in ref.pv.OFFSETS]
        a, b, c, d = [p.dipole() for p in points]
        np.testing.assert_allclose((a-8*b+8*c-d)/(12*h), frozen.polarizability[:, axis],
                                   rtol=0., atol=5.e-8)
        a, b, c, d = [p.e_tot-mf.e_tot for p in points]
        diag = (a-16*b-16*c+d)/(12*h*h)
        assert abs(diag-frozen.polarizability[axis, axis]) < 2.e-6


@pytest.mark.parametrize('level', [1, 2])
def test_charged_translation(gfn, level):
    require_data()
    field = np.array([.002, -.003, .0009])
    t = np.array([1.2, -2.4, 3.])
    mol = system('cuhp')
    kwargs = dict(field=field, spin_polarized=True)
    mf = gfn(mol, level, **kwargs).run()
    shifted = gfn(system('cuhp', translation=t), level, **kwargs).run()
    origin = gfn(mol, level, field_origin=t, **kwargs).run()
    for v, sign in ((shifted, +1), (origin, -1)):
        delta = sign*t
        assert abs(v.e_tot-mf.e_tot+mf.charge*(field@delta)) < 2.e-12
        np.testing.assert_allclose(v.dipole(), mf.dipole()+mf.charge*delta, atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(v.mo_energy, mf.mo_energy+field@delta, atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(v.make_rdm1(), mf.make_rdm1(), atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(v.gradient(), mf.gradient(), atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(v.electric_response().polarizability,
                                   mf.electric_response().polarizability, atol=2.e-7, rtol=0.)


def test_public_api_and_solver(gfn):
    mol = system('water')
    field = [0., .001, -.0005]
    kw = dict(field=field, field_origin=[2., -1., 0.])
    result = xtb.run(mol, backend='native', grad=True, **kw)
    assert result.field == tuple(field) and result.field_origin == (2., -1., 0.)
    assert abs(result.field_energy+result.dipole@field) < 1.e-14
    fd = xtb.run(mol, backend='native', grad='central', **kw)
    np.testing.assert_allclose(result.gradient, fd.gradient, atol=5.e-8, rtol=0.)
    mf = gfn(mol, **kw)
    with pytest.raises(RuntimeError, match='converged'):
        mf.electric_response()
    mf.run()
    assert result.energy == mf.e_tot
    field[0] = 1.
    assert mf.field[0] == 0.
    with np.errstate(all='raise'):
        r = mf.electric_response(method='dense')
        s = mf.electric_response(method='iterative')
    np.testing.assert_allclose(r.polarizability, s.polarizability, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(r.d_density, s.d_density, rtol=0., atol=1.e-9)
    assert mf.electric_response(gap_tol=1.).d_fod is None
    for bad in (dict(freeze_solvent='yes'), dict(method='newton'), dict(tol=0), dict(cutoff=-1)):
        with pytest.raises(ValueError):
            mf.electric_response(**bad)
    with pytest.raises(RuntimeError, match='stable regular branch'):
        mf.electric_response(threshold=2.)
    mf.field = [0., -.001, .0005]
    with pytest.raises(RuntimeError, match='model changed'):
        mf.electric_response()
    mf.run()
    mf.field_origin = (-2., 0., 0.)
    with pytest.raises(RuntimeError, match='model changed'):
        mf.gradient()
    for bad in ([1., 0.], [np.nan, 0., 0.], [1., 2., 3j], [False, 0., 0.], ['1', 0., 0.]):
        with pytest.raises(ValueError, match='3-vector'):
            gfn(mol, field=bad)
        with pytest.raises(ValueError, match='3-vector'):
            gfn(mol, field_origin=bad)
    for bad in (dict(backend='native', gfn=0), dict(backend='tblite'), dict(backend='xtb')):
        with pytest.raises(ValueError, match='field'):
            xtb.run(mol, field=field, **bad)


def test_limits(gfn):
    ion = gto.M(atom='Na 0 0 0', charge=1, verbose=0)
    mf = gfn(ion, field=[0., 0., .01], field_origin=[0., 0., 1.]).run()
    r = mf.electric_response()
    assert r.dimension == 0 and not r.d_density.any() and not r.polarizability.any()
    np.testing.assert_allclose(mf.gradient(), [[0., 0., -.01]], rtol=0., atol=1.e-14)
    assert abs(mf.components['field']-.01) < 1.e-14
    require_data()
    oh = gfn(system('oh'), 2, spin_polarized=True, temperature=1500.).run()
    r = oh.electric_response()
    assert r.minimum_gap < 1.e-10 and r.d_fod is None
    assert np.isfinite(r.polarizability).all()
    saddle = gfn(system('oh'), 2, spin_polarized=True, resolve_degeneracy=False).run()
    with pytest.raises(RuntimeError, match='stable regular branch'):
        saddle.electric_response()
