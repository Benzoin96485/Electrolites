"""Atomic polar tensors by two independent mixed derivatives."""
import numpy as np
from pyscf import gto
import pytest

from benchmarks import gfn_ir_orca as ref
from test_gfn import gfn, require_data, system
from test_gfn_qfield import make


def check_ir(gfn, key, device):
    run = make(gfn, key, device)
    field = ref.qf.MIXED
    mf = run(field)
    dm = mf.make_rdm1()
    wet = mf.with_solvent
    if wet is not None and wet.method == 'SLIC':
        q, info = wet.model.q, wet.model.newton_info.copy()
        internal = mf._model.moist.interface
        saved = internal.q, internal.newton_info.copy()
    r = mf.ir_response(tol=1.e-11)
    if wet is not None and wet.method == 'SLIC':
        assert wet.model.q is q and wet.model.newton_info == info
        assert saved[0] is internal.q and saved[1] == internal.newton_info
    assert r.residuals.max() < 2.e-11 and r.lowest_curvature > 0.
    assert r.charge_error < 2.e-10
    apt = r.dipole_derivative
    assert apt.shape == (len(mf.z), 3, 3)
    a = mf.electric_response(tol=1.e-11)
    np.testing.assert_allclose(r.d_density, a.d_density, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(r.polarizability, a.polarizability, rtol=0., atol=1.e-10)

    direction = np.array([.41, -.25, .28])
    h = .00008
    df = np.r_[direction, np.zeros(6)]*h
    points = [run(field+k*df, dm=dm) for k in ref.qf.OFFSETS]

    def derivative(fn):
        a, b, c, d = [fn(p) for p in points]
        return (a-8*b+8*c-d)/(12*h)

    # Field derivative of gradients. The energy-weighted density is
    # reported for a centered field, so restore its constant gauge shift.
    np.testing.assert_allclose(-derivative(lambda p: p.gradient()), apt@direction,
                               rtol=0., atol=3.e-7)
    dw = np.einsum('xij,x->ij', r.d_weighted, direction)
    dw += ((mf.basis.center-mf.field_origin)@direction)*mf.make_rdm1(spin_resolved=False)
    np.testing.assert_allclose(derivative(lambda p: p._numpy(p._weighted)), dw,
                               rtol=0., atol=3.e-7)

    # Geometry derivative of the equilibrium dipole, with both fields fixed.
    displacement = np.sin(np.arange(mf.xyz.size)*.91).reshape(mf.xyz.shape)*.27
    dx = .00016
    points = [run(field, mf.mol.set_geom_(mf.xyz+k*dx*displacement,
                                         unit='bohr', inplace=False), dm=dm) for k in (-1, 1)]
    measured = (points[1].dipole()-points[0].dipole())/(2*dx)
    np.testing.assert_allclose(measured, np.einsum('ax,axi->i', displacement, apt),
                               rtol=0., atol=4.e-7)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'alpb2', 'nonlinear', 'cation',
                                 'anion', 'sp1', 'sp2', 'cosmo'])
def test_mixed(gfn, key):
    check_ir(gfn, key, 'cpu')


@pytest.mark.parametrize('model,cavity', [
    ('cpcm', 'ISWIG'), ('cosmo', 'CFC-DROP'), ('dpcm', 'DROP'), ('dpcm-original', 'DROP'),
    ('ssvpe', 'ISWIG'), ('nle', 'DROP'), ('gostshyp', 'DROP'), ('pv', 'DROP')])
def test_medium(gfn, model, cavity):
    s = ref.electric.SERIES[f'GFN2/water/{model}/300']
    kw = s.base.settings()
    if 'moist_options' in kw:
        kw['moist_options']['cavity'] = cavity
    mol = system('water')
    mf = gfn(mol, 2, conv_tol=3.e-13, **kw).run()
    r = mf.ir_response()
    delta = np.zeros_like(mf.xyz)
    delta[1] = [.4, -.35, .28]
    step = .00015
    points = [gfn(mol.set_geom_(mf.xyz+k*delta*step, unit='bohr', inplace=False),
                  2, conv_tol=3.e-13, **kw).run().dipole() for k in (-1, 1)]
    expected = np.einsum('ax,axi->i', delta, r.dipole_derivative)
    np.testing.assert_allclose((points[1]-points[0])/(2*step), expected, rtol=0., atol=4.e-7)
    assert r.charge_error < 1.e-10


def test_rotation_translation_and_origin(gfn):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([.41, -.37, .62]).as_matrix()
    t = np.array([-.6, .2, 1.41])
    opts = dict(temperature=12000., conv_tol=2.e-13)
    mf = gfn(system('water'), 2, **opts).run()
    other = gfn(system('water', rotation=rot, translation=t), 2, field_origin=t/2, **opts).run()
    apt = mf.ir_response().dipole_derivative
    np.testing.assert_allclose(other.ir_response().dipole_derivative,
                               rot.T@apt@rot, atol=2.e-10, rtol=0.)
    # Rigid rotation about each Cartesian axis must carry the dipole with it.
    for v in np.eye(3):
        expected = np.cross(v, mf.dipole())
        observed = np.einsum('ax,axi->i', np.cross(v, mf.xyz), apt)
        np.testing.assert_allclose(observed, expected, atol=2.e-10, rtol=0.)
    ion = gto.M(atom='Na 0 0 0', charge=1, verbose=0)
    bare = gfn(ion, 2, field_origin=t).run().ir_response()
    assert bare.dimension == 0
    np.testing.assert_allclose(bare.dipole_derivative[0], np.eye(3), atol=1.e-13, rtol=0.)
    require_data()
    oh = gfn(system('oh'), 2, spin_polarized=True, temperature=1500.).run()
    assert oh.electric_response().d_fod is None
    assert np.isfinite(oh.ir_response().dipole_derivative).all()


def test_guards(gfn):
    from electrolites.gfn_ir import numerical_hessian
    mf = gfn(system('water'), 2)
    with pytest.raises(RuntimeError, match='converged'):
        mf.ir_response()
    mf.run()
    for bad in (dict(order=1), dict(order=3), dict(step=0.), dict(strict_surface=1)):
        with pytest.raises(ValueError):
            numerical_hessian(mf, **bad)
    with pytest.raises(ValueError, match='Hessian'):
        mf.ir_spectrum(np.eye(3))
    with pytest.raises(RuntimeError, match='stable regular branch'):
        mf.ir_response(threshold=2.)
    mf.temperature = 850.
    with pytest.raises(RuntimeError, match='model changed'):
        mf.ir_response()


def test_auto_step(gfn):
    from electrolites.gfn_ir import numerical_hessian
    require_data()
    mf = gfn(system('water'), 2, solvent='water', conv_tol=1.e-12).run()
    before = mf.make_rdm1()
    with pytest.raises(ValueError, match='solvent-accessible area cutoff'):
        numerical_hessian(mf, step=.001)
    result = mf.ir_spectrum()
    assert result['step'] == .0000625 and len(result['rejected_steps']) == 5
    assert result['stencil_evaluations'] > 18 and not result['surface_changes']
    assert result['gradient_asymmetry'] < 1.e-6
    np.testing.assert_allclose(result['dipole_derivative'],
                               result['displaced_dipole_derivative'], atol=1.e-7, rtol=0.)
    np.testing.assert_array_equal(mf.make_rdm1(), before)


def test_fourth_order(gfn):
    mf = gfn(system('water'), 1, conv_tol=2.e-13).run()
    result = mf.ir_spectrum(step=.002, order=4)
    assert result['stencil_evaluations'] == 36 and not result['rejected_steps']
    assert result['gradient_asymmetry'] < 1.e-8
    np.testing.assert_allclose(result['dipole_derivative'],
                               result['displaced_dipole_derivative'], atol=1.e-8, rtol=0.)
