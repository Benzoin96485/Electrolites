"""Analytic GFN Raman derivatives against independent electronic and ionic paths."""
import numpy as np
from pyscf import gto
import pytest

from benchmarks import gfn_raman_orca as ref
from test_gfn import gfn, require_data, system
from test_gfn_qfield import make


def check_mixed(gfn, key, device, frozen=False):
    run = make(gfn, key, device)
    field = ref.qf.MIXED
    mf = run(field)
    dm = mf.make_rdm1()
    wet = mf.with_solvent
    if wet is not None and wet.method == 'SLIC':
        q, info = wet.model.q, wet.model.newton_info.copy()
        internal = mf._model.moist.interface
        saved = internal.q, internal.newton_info.copy()
    options = dict(tol=1.e-11, freeze_solvent=frozen)
    r = mf.raman_response(**options)
    if wet is not None and wet.method == 'SLIC':
        assert wet.model.q is q and wet.model.newton_info == info
        assert saved[0] is internal.q and saved[1] == internal.newton_info
    assert r.residuals.shape == (15 if frozen else 9,)
    assert r.residuals.max() < 2.e-11 and r.lowest_curvature > 0.
    assert r.translation_error < 3.e-9
    da = r.derivative
    assert da.shape == (len(mf.z), 3, 3, 3)
    np.testing.assert_array_equal(da, da.swapaxes(-1, -2))
    s = mf.get_ovlp()
    assert r.d2_density.shape == (3, 3, 2, *s.shape)
    assert r.d2_weighted.shape == (3, 3, *s.shape)
    trace = np.einsum('xysij,ij->xys', r.d2_density, s)
    np.testing.assert_allclose(trace, 0., atol=2.e-10, rtol=0.)
    # The independent static beta contracts only first field responses.
    a = mf.electric_response(**options)
    np.testing.assert_allclose(r.polarizability, a.polarizability, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(r.hyperpolarizability, mf.hyperpolarizability(**options),
                               rtol=1.e-9, atol=3.e-8)
    # Reequilibrate the reference at each nuclear geometry. In the frozen
    # case only the subsequent field perturbation clamps the solvent.
    u = ref.direction(mf.mol.natm)
    dx = .00013
    points = [run(field, mf.mol.set_geom_(mf.xyz+k*dx*u, unit='bohr', inplace=False),
                  dm=dm) for k in (-1, 1)]
    ap, bp = [p.electric_response(**options).polarizability for p in points]
    expected = np.einsum('ax,axij->ij', u, da)
    np.testing.assert_allclose((bp-ap)/(2*dx), expected, rtol=1.e-7, atol=2.e-6)

    h = .00048
    v = np.array([.41, -.25, .28])
    df = np.r_[v, np.zeros(6)]*h
    points = [run(field+k*df, dm=dm) for k in ref.qf.OFFSETS]

    def first(fn):
        a, b, c, d = [fn(p) for p in points]
        return (a-8*b+8*c-d)/(12*h)

    measured = first(lambda p: p.electric_response(**options).polarizability)
    expected = np.einsum('i,ijk->jk', v, r.polarizability_field_derivative)
    np.testing.assert_allclose(measured, expected, rtol=1.e-7, atol=5.e-7)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    if frozen:
        assert abs(r.polarizability_field_derivative-r.hyperpolarizability).max() > 1.e-4
        return

    # Two uniform field derivatives of a force are independent of the
    # analytic polarizability and the normal-mode projection.
    def second(fn):
        center = fn(mf)
        a, b, c, d = [fn(p)-center for p in points]
        return (-a+16*b+16*c-d)/(12*h*h)

    gradient = second(lambda p: p.gradient())
    np.testing.assert_allclose(-gradient, np.einsum('axij,i,j->ax', da, v, v),
                               atol=2.e-5, rtol=1.e-6)
    density = second(lambda p: p.make_rdm1(spin_resolved=True))
    predicted = np.einsum('xysij,x,y->sij', r.d2_density, v, v)
    np.testing.assert_allclose(density, predicted, atol=2.e-5, rtol=1.e-6)
    # In the lab gauge W(F) contains a scalar times P(F).
    weight = second(lambda p: p._numpy(p._weighted))
    delta = (mf.basis.center-mf.field_origin)@v
    predicted = (np.einsum('xyij,x,y->ij', r.d2_weighted, v, v)
                 +2*delta*np.einsum('xsij,x->ij', a.d_density, v))
    np.testing.assert_allclose(weight, predicted, atol=2.e-5, rtol=1.e-6)
    # Differentiate the independently calculated IR dipole derivative.
    actual = first(lambda p: p.ir_response(tol=1.e-11).dipole_derivative)
    np.testing.assert_allclose(actual, da@v, atol=2.e-7, rtol=1.e-7)


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'alpb2', 'nonlinear', 'cation',
                                 'anion', 'sp1', 'sp2', 'spin', 'cosmo'])
def test_mixed(gfn, key):
    check_mixed(gfn, key, 'cpu')


@pytest.mark.parametrize('key', ['alpb1', 'alpb2', 'nonlinear', 'anion', 'sp1', 'sp2', 'cosmo'])
def test_frozen(gfn, key):
    check_mixed(gfn, key, 'cpu', True)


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
    r = mf.raman_response()
    delta = np.zeros_like(mf.xyz)
    delta[1] = [.4, -.35, .28]
    step = .00015
    points = [gfn(mol.set_geom_(mf.xyz+k*delta*step, unit='bohr', inplace=False),
                  2, conv_tol=3.e-13, **kw).run().electric_response().polarizability
              for k in (-1, 1)]
    expected = np.einsum('ax,axij->ij', delta, r.derivative)
    np.testing.assert_allclose((points[1]-points[0])/(2*step), expected, rtol=0., atol=4.e-7)
    assert r.translation_error < 1.e-9


@pytest.mark.parametrize('levels,number', [
    ([-.27, -.15, -.15, -.15, .31, .78], 2),
    ([-.27, -.15, -.15+1.e-9, -.15+2.e-9, .31, .78], 2),
    ([-.81, -.17, .31, .63], 0),
    ([-.81, -.17, .31, .63], 4),
])
def test_fermi_matrix(gfn, levels, number):
    import torch
    from electrolites.gfn import _fermi
    from electrolites.gfn_stability import _susceptibility
    from electrolites.gfn_raman import _band
    e, kt = np.array(levels), .07
    f = _fermi(e, number, kt)
    w = _susceptibility(e, f, kt)
    rng = np.random.default_rng(599)
    a = rng.normal(size=(6, len(e), len(e)))
    v = .5*(a+a.transpose(0, 2, 1))

    def band(ops, block):
        return _band(torch.as_tensor(e), torch.as_tensor(f), torch.as_tensor(w), kt,
                     torch.as_tensor(ops), block).numpy()

    b = band(v, 2)
    shift = np.arange(6)[:, None, None]*np.eye(len(e))
    np.testing.assert_allclose(b, band(v+shift, 1), rtol=1.e-11, atol=2.e-11)
    np.testing.assert_allclose(b.trace(axis1=1, axis2=2), 0., atol=2.e-12, rtol=0.)
    h = .00015
    for field, ref_matrix in zip(v, b):
        def density(k):
            eps, rot = np.linalg.eigh(np.diag(e)+k*h*field)
            return (rot*_fermi(eps, number, kt))@rot.T-np.diag(f)

        a, b1, c, d = [density(k) for k in ref.qf.OFFSETS]
        measurement = (-a+16*b1+16*c-d)/(12*h*h)
        np.testing.assert_allclose(measurement, ref_matrix, rtol=3.e-8, atol=6.e-7)


def test_rotation_and_translation(gfn):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([.41, -.37, .62]).as_matrix()
    t = np.array([-.6, .2, 1.41])
    opts = dict(temperature=12000., conv_tol=2.e-13)
    mf = gfn(system('water'), 2, **opts).run()
    other = gfn(system('water', rotation=rot, translation=t), 2, field_origin=t/2, **opts).run()
    r = mf.raman_response()
    da = np.einsum('axij,xy,ip,jq->aypq', r.derivative, rot, rot, rot)
    np.testing.assert_allclose(other.raman_response().derivative, da, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(mf.raman_response(block_size=1, method='iterative').derivative,
                               r.derivative, atol=3.e-9, rtol=0.)
    for v in np.eye(3):
        # Rotate both Cartesian indices on the polarizability.
        generator = np.cross(v, np.eye(3))
        predicted = generator.T@r.polarizability+r.polarizability@generator
        measured = np.einsum('ax,axij->ij', np.cross(v, mf.xyz), r.derivative)
        np.testing.assert_allclose(measured, predicted, atol=1.e-9, rtol=0.)


def test_limits(gfn):
    ion = gto.M(atom='Na 0 0 0', charge=1, verbose=0)
    mf = gfn(ion)
    with pytest.raises(RuntimeError, match='converged'):
        mf.raman_response()
    mf.run()
    r = mf.raman_response()
    assert r.dimension == 0 and not r.derivative.any()
    assert not r.d2_density.any() and not r.d2_weighted.any()
    for bad in (dict(block_size=0), dict(block_size=True), dict(freeze_solvent=1),
                dict(method='guess'), dict(cutoff=0.), dict(threshold=-1.)):
        with pytest.raises(ValueError):
            mf.raman_response(**bad)
    require_data()
    oh = gfn(system('oh'), 2, spin_polarized=True, temperature=1500.).run()
    assert oh.electric_response().d_fod is None
    assert np.isfinite(oh.raman_response().derivative).all()
    saddle = gfn(system('oh'), 2, spin_polarized=True, resolve_degeneracy=False).run()
    with pytest.raises(RuntimeError, match='stable regular branch'):
        saddle.raman_response()


def test_spectrum(gfn):
    mf = gfn(system('water'), 2, conv_tol=2.e-13, temperature=12000.).run()
    result = mf.raman_spectrum(step=.001, laser_nm=532., temperature=400.)
    assert result['stencil_evaluations'] == 18 and not result['surface_changes']
    assert result['gradient_asymmetry'] < 1.e-6
    modes = result['modes']
    assert np.all(modes['activity'] > 0.) and np.all(modes['stokes'] > 0.)
    cold = mf.raman_spectrum(result['hessian'], laser_nm=532., temperature=150.)
    assert cold['stencil_evaluations'] == 0
    assert np.all(cold['modes']['stokes'] <= modes['stokes'])
    np.testing.assert_allclose(modes['activity'], cold['modes']['activity'], rtol=1.e-10)
    with pytest.raises(ValueError, match='Hessian'):
        mf.raman_spectrum(np.eye(3))
