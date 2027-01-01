"""Native GFN QField signs, gauge covariance and derivative identities."""
import numpy as np
from pyscf import gto
import pytest

from benchmarks import gfn_qfield_orca as ref
from electrolites import gfn0_data, multipole, xtb
from test_gfn import gfn, require_data, system


def field_gradient(q):
    b = np.zeros((3, 3))
    b[ref.I, ref.J] = q
    return b+b.T


def translation(t):
    """Matrix A such that monomials at O+t = A times those at O plus constants."""
    a = np.eye(9)
    for k, (i, j) in enumerate(zip(ref.I, ref.J)):
        a[k+3, i] -= t[j]
        a[k+3, j] -= t[i]
    return a


def make(gfn, key, device):
    s = ref.SERIES[key if key != 'cosmo' else 'gfn2']
    if s.system.base.spin or s.system.model == 'alpb':
        require_data()
    kw = s.system.base.settings()
    if key == 'cosmo':
        if not gfn0_data.archive_path().is_file():
            pytest.skip('need the optional xTB 6.8.0 archive')
        kw.update(model='xtb-cosmo', solvent='water')
    opts = kw.get('moist_options', {})
    if 'slic' in opts:
        opts['newton_tol'] = 1.e-13
    mol = ref.electric.pv.molecule(s.system.geometry)
    origin = np.array([-.46, .27, .82])

    def run(field, geom=mol, dm=None, o=origin):
        return gfn(geom, s.system.base.gfn, field=field[:3], qfield=field[3:],
                   field_origin=o, device=device, conv_tol=3.e-13, **kw).run(dm)

    return run


def check_field(gfn, key, device):
    run = make(gfn, key, device)
    field = ref.MIXED
    mf = run(field)
    r = mf.electric_response(quadrupole=True, tol=1.e-11)
    assert r.polarizability.shape == (9, 9)
    assert r.residuals.shape == (9,) and r.residuals.max() < 2.e-11
    assert r.reciprocity_error < 1.e-8 and r.lowest_curvature > 0.
    assert np.linalg.eigvalsh(r.polarizability).min() > -1.e-8
    dipole = mf.electric_response(tol=1.e-11)
    np.testing.assert_allclose(r.dipole, mf.dipole(), rtol=0., atol=5.e-13)
    np.testing.assert_allclose(r.dipole_dipole, dipole.polarizability, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(r.d_density[:3], dipole.d_density, rtol=0., atol=1.e-10)
    assert abs(field[:3]@r.dipole+mf.components['field']) < 1.e-14
    assert abs(field[3:]@r.quadrupole+mf.components['qfield']) < 1.e-14
    assert abs(sum(mf.components.values())-mf.e_tot) < 2.e-14

    # Build independent PySCF AO integrals about the specified origin.
    b = mf.basis
    ops = multipole._operators(b.mol, r.origin-b.center)
    core = np.bincount(b.atom, b.refs)
    x = mf.xyz-r.origin
    nuclear = core@np.c_[x, x[:, ref.I]*x[:, ref.J]]
    electronic = np.einsum('xij,ji->x', ops, mf.make_rdm1(spin_resolved=False))
    observed = np.r_[r.dipole, r.quadrupole]
    np.testing.assert_allclose(observed, nuclear-electronic, rtol=0., atol=5.e-13)
    np.testing.assert_allclose(mf.get_hcore()-mf._numpy(mf._model.h0),
                               np.einsum('x,xij->ij', field, ops), rtol=0., atol=1.e-14)
    direct = -np.einsum('xij,ysji->xy', ops, r.d_density)
    np.testing.assert_allclose(direct, r.polarizability, rtol=0., atol=5.e-11)
    assert abs(r.traceless_quadrupole[:3].sum()) < 5.e-13
    np.testing.assert_allclose(r.traceless_dipole_quadrupole[:, :3].sum(1),
                               0., rtol=0., atol=5.e-12)
    tq = r.traceless_quadrupole_quadrupole
    np.testing.assert_allclose(tq[:, :3].sum(1), 0., rtol=0., atol=5.e-12)
    np.testing.assert_allclose(tq[:3].sum(0), 0., rtol=0., atol=5.e-12)
    expected = -mf.charge*field[:3]-field_gradient(field[3:])@r.dipole
    np.testing.assert_allclose(mf.gradient().sum(0), expected, rtol=0., atol=3.e-10)

    # A general direction probes diagonal and mixed field components together.
    direction = np.array([.1, .4, -.12, .21, -.12, .1, -.09, .31, .08])
    h = 6.e-5
    points = [run(field+k*h*direction, dm=mf.make_rdm1()) for k in ref.OFFSETS]

    def fd(fn):
        a, b, c, d = map(fn, points)
        return (a-8*b+8*c-d)/(12*h)

    def along(values):
        return np.tensordot(direction, values, axes=1)

    assert abs(fd(lambda p: p.e_tot)+direction@observed) < 3.e-9
    actual = fd(lambda p: np.r_[p.dipole(), p.moments()['quadrupole']])
    np.testing.assert_allclose(actual, r.polarizability@direction, rtol=0., atol=2.e-7)
    actual = fd(lambda p: p.make_rdm1(spin_resolved=True))
    np.testing.assert_allclose(actual, along(r.d_density), rtol=0., atol=2.e-7)
    if key in ('hot', 'nonlinear'):
        assert len(r.d_fod) == 9
        actual = fd(lambda p: p.fod_analysis().dm_fod)
        np.testing.assert_allclose(actual, along([v.dm_fod for v in r.d_fod]),
                                   rtol=0., atol=2.e-7)

    # An independent nuclear displacement at fixed lab-frame potential.
    shifts = np.zeros_like(mf.xyz)
    shifts[-1] = [.21, -.33, .43]
    dx = .0002
    geo = [mf.mol.set_geom_(mf.xyz+j*dx*shifts, unit='bohr', inplace=False) for j in (-1, 1)]
    minus, plus = [run(field, geom) for geom in geo]
    assert abs((plus.e_tot-minus.e_tot)/(2*dx)-np.sum(mf.gradient()*shifts)) < 3.e-8


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'alpb2', 'nonlinear', 'cation',
                                 'anion', 'sp1', 'sp2', 'cosmo'])
def test_mixed_field(gfn, key):
    check_field(gfn, key, 'cpu')


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'cation', 'anion'])
def test_origin_covariance(gfn, key):
    run = make(gfn, key, 'cpu')
    f = ref.MIXED
    mf = run(f)
    t = np.array([.72, -.18, .24])
    b = field_gradient(f[3:])
    f2 = np.r_[f[:3]+b@t, f[3:]]
    offset = t@(f[:3]+.5*b@t)
    origin = t+mf.field_origin
    shifted = run(f2, o=origin)
    # The Hamiltonian changes only by a constant times the overlap.
    assert abs(shifted.e_tot-mf.e_tot-mf.charge*offset) < 5.e-12
    np.testing.assert_allclose(shifted.mo_energy, mf.mo_energy-offset, rtol=0., atol=2.e-11)
    np.testing.assert_allclose(shifted.gradient(), mf.gradient(), rtol=0., atol=2.e-10)
    r = mf.electric_response(quadrupole=True)
    shifted_r = mf.electric_response(quadrupole=True, origin=origin)
    a = translation(t)
    expected = a@np.r_[r.dipole, r.quadrupole]+mf.charge*np.r_[-t, t[ref.I]*t[ref.J]]
    np.testing.assert_allclose(np.r_[shifted_r.dipole, shifted_r.quadrupole], expected,
                               rtol=0., atol=2.e-12)
    np.testing.assert_allclose(shifted.moments()['quadrupole'], expected[3:], rtol=0., atol=2.e-10)
    np.testing.assert_allclose(shifted_r.polarizability, a@r.polarizability@a.T,
                               rtol=0., atol=1.e-7)
    np.testing.assert_allclose(shifted_r.d_density, np.tensordot(a, r.d_density, axes=1),
                               rtol=0., atol=1.e-8)


def test_public_api_and_guards(gfn):
    mol = system('water')
    q = list(ref.MIXED[3:])
    opts = dict(qfield=q, field_origin=[.12, .44, -.51])
    mf = gfn(mol, 1, **opts)
    with pytest.raises(RuntimeError, match='converged'):
        mf.moments()
    mf.run()
    result = xtb.run(mol, 1, backend='native', grad=True, **opts)
    assert result.qfield == mf.qfield == tuple(q)
    assert result.field is result.field_energy is None
    assert abs(result.qfield_energy+result.quadrupole@q) < 1.e-13
    assert abs(result.energy-mf.e_tot) < 1.e-13
    np.testing.assert_allclose(result.dipole, mf.moments()['dipole'], atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(result.quadrupole, mf.moments()['quadrupole'], atol=1.e-13, rtol=0.)
    fd = xtb.run(mol, 1, backend='native', grad='central', **opts)
    np.testing.assert_allclose(result.gradient, fd.gradient, rtol=0., atol=4.e-8)
    r = mf.electric_response(quadrupole=True)
    dense = mf.electric_response(quadrupole=True, method='dense')
    np.testing.assert_allclose(r.polarizability, dense.polarizability, rtol=0., atol=1.e-8)
    for bad in ({'quadrupole': 1}, {'origin': [1.]}, {'origin': [1., 1., np.inf]}):
        with pytest.raises(ValueError):
            mf.electric_response(**bad)
    q[0] = 1.
    assert mf.qfield[0] != 1.
    mf.qfield = q
    for fn in (mf.gradient, mf.moments, mf.electric_response):
        with pytest.raises(RuntimeError, match='model changed'):
            fn()
    for bad in ([[0.]*3]*3, [0.]*5, [False]*6, [0j]*6, ['1']*6, [np.inf]*6):
        with pytest.raises(ValueError, match='6-vector'):
            gfn(mol, qfield=bad)
    for bad in (dict(backend='native', gfn=0), dict(backend='tblite'), dict(backend='xtb')):
        with pytest.raises(ValueError, match='qfield'):
            xtb.run(mol, qfield=q, **bad)


def test_empty_ion(gfn):
    xyz = np.array([[.12, .44, -.51]])
    mol = gto.M(atom=[('Na', xyz[0])], unit='bohr', charge=1, verbose=0)
    mf = gfn(mol, qfield=ref.MIXED[3:]).run()
    r = mf.electric_response(quadrupole=True)
    assert r.dimension == 0 and not r.polarizability.any()
    q = xyz[0, ref.I]*xyz[0, ref.J]
    np.testing.assert_allclose(r.quadrupole, q, rtol=0., atol=1.e-14)
    np.testing.assert_allclose(mf.gradient(), -xyz@field_gradient(mf.qfield), atol=1.e-14, rtol=0.)
    assert abs(mf.components['qfield']+mf.qfield@q) < 1.e-14
