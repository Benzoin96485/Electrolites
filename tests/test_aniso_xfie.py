"""Longitudinal susceptibilities at finite field, including powder averages."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad_vec
from scipy.spatial.transform import Rotation

from electrolites import aniso, qdpt
from electrolites.aniso import KB_CM, MOLAR, MUB_CM


def doublet(g):
    sp = qdpt._spin(.5)
    orbital = (np.array(g) - aniso.GE)[:, None, None] * sp
    return aniso.SpinOrbitModel.from_hamiltonian(np.zeros((2, 2)), sp, orbital)


def analytic(g, t, b):
    """Spin half with longitudinal g_eff = |g^T n|."""
    x = MUB_CM * b * g / (2*KB_CM*t)
    zero = MOLAR * MUB_CM * g**2 / (4*KB_CM*t)
    ratio = np.divide(np.tanh(x), x, where=x != 0., out=np.ones_like(x))
    moment = .5*g*np.tanh(x)
    return moment, np.stack(np.broadcast_arrays(zero, zero/np.cosh(x)**2, zero*ratio), axis=-1)


def test_broadcast_signed_fields_and_zero_limit():
    m = doublet([1.8, 2.4, 4.7])
    direction = np.array([.2, -.4, .5])
    g = np.linalg.norm([1.8, 2.4, 4.7]*direction)/np.linalg.norm(direction)
    t = np.array([[1.2], [10.]])
    b = np.array([-3., -1.e-19, 0., 1.e-19, .1, 2., 3.])
    out = m.field_susceptibility(t, b, orientation=direction)
    moment, chi = analytic(g, t, b)
    assert out.temperature.shape == (2, 7) == out.field.shape
    assert_allclose(out.chi_t, t[..., None]*chi, rtol=2e-12, atol=1e-14)
    assert_allclose(out.moment_mu_b, moment, rtol=2e-13, atol=0.)
    assert_allclose(out.orientation, direction/np.linalg.norm(direction))
    assert_allclose(m.field_susceptibility(10., 3., orientation=direction*1e300).chi_t,
                    out.chi_t[-1, -1])
    assert np.all(out.ratio_cm3_mol[:, -1] > out.differential_cm3_mol[:, -1])


def test_isotropic_trace_is_distinct_at_finite_bias():
    g, b, t = 2., 4., 2.
    m = doublet([g]*3)
    mo, chi = analytic(g, t, b)
    for orient in ('xyz', 'powder', [2., 3., 4.]):
        out = m.field_susceptibility(t, b, orientation=orient, order=5)
        assert_allclose(out.moment_mu_b, mo, atol=1e-14)
        assert_allclose(out.chi_t, t*chi, atol=1e-14)
    fixed = m.chi_t(t, field=[0., 0., b])
    assert_allclose(fixed, t*(chi[1]+2*chi[2])/3, atol=1e-14)
    assert fixed[0] - t*chi[1] > .05


def test_powder_axial_doublet_and_rotation():
    t, b = 4., 3.
    g = np.array([1.1, 1.1, 7.2])
    m = doublet(g)
    r = Rotation.from_rotvec([.19, 1.02, -.22]).as_matrix()
    rotated = m.rotated(r)

    def integrand(u):
        gn = np.sqrt(g[0]**2*(1-u*u) + g[2]**2*u*u)
        return t*analytic(gn, t, b)[1]

    expected, _ = quad_vec(integrand, 0., 1., epsabs=1e-13, epsrel=1e-13)
    for model in (m, rotated):
        powder = model.field_susceptibility(t, b, order=53)
        assert_allclose(powder.chi_t, expected, rtol=1e-10, atol=1e-12)
        assert_allclose(model.powder(t, b, order=53),
                        [powder.moment_mu_b, powder.differential_cm3_mol], atol=1e-14)
        axes = model.field_susceptibility(t, b, orientation='xyz')
        separate = [model.field_susceptibility(t, b, orientation=n).chi_t for n in np.eye(3)]
        assert_allclose(axes.chi_t, np.mean(separate, axis=0), atol=1e-14)
        assert_allclose(axes.zero_cm3_mol, powder.zero_cm3_mol, atol=1e-14)
    a, b = [x.field_susceptibility(t, b, orientation='xyz').chi_t for x in [m, rotated]]
    assert abs(a[1] - b[1]) > .05
    assert abs(a[2] - b[2]) > .05


def test_finite_field_mean_field_and_nonlinear_mixing():
    sp = qdpt._spin(1.)
    h = 2.1*sp[2] @ sp[2] + .3*(sp[0] @ sp[0] - sp[1] @ sp[1])
    m = aniso.SpinOrbitModel.from_hamiltonian(h, sp)
    f, t, zj, step = 2.7, 4.3, -.8, .001
    n = np.array([1., 2., -2.])/3
    out = m.field_susceptibility(t, f, orientation=n, zj=zj)
    mo = [n @ m.response(t, (f+i*step)*n, zj=zj).moment_mu_b for i in range(-2, 3)]
    deriv = np.dot([1., -8., 0., 8., -1.], mo) / (12*step)
    assert_allclose(out.differential_cm3_mol, MOLAR*deriv, rtol=2e-10)
    assert_allclose(out.ratio_cm3_mol, MOLAR*mo[2]/f, rtol=1e-14)
    zero = m.response(t, zj=zj).susceptibility_cm3_mol
    assert_allclose(out.zero_cm3_mol, n @ zero @ n, atol=1e-14)


def test_remanence_no_finite_ratio_and_zero_powder_moment():
    sp = qdpt._spin(.5)
    biased = aniso.SpinOrbitModel.from_hamiltonian(sp[2], sp)
    axis = biased.field_susceptibility(5., [0., 1.e-10], orientation=[0., 0., 1.])
    assert axis.moment_mu_b[0] > 0.
    assert np.isnan(axis.ratio_cm3_mol[0])
    assert_allclose(axis.ratio_cm3_mol[1], MOLAR*axis.moment_mu_b[1]/1.e-10)
    powder = biased.field_susceptibility(5., 0.)
    assert powder.moment_mu_b == 0.
    assert_allclose(powder.chi_t, biased.chi_t(5.)[0], atol=1e-14)


def test_validation_and_ordering():
    m = doublet([2., 2., 2.])
    for t, b in [(0., 1.), (np.nan, 0.), (5., 1j), ([5., 8.], [0., 1., 2.]), (3., [])]:
        with pytest.raises(ValueError):
            m.field_susceptibility(t, b)
    for direction in (np.zeros(3), [np.inf, 0., 0.], [1], np.eye(3), 'wrong'):
        with pytest.raises(ValueError):
            m.field_susceptibility(5., 1., orientation=direction)
    with pytest.raises(ValueError):
        m.field_susceptibility(5., 1., order=4)
    with pytest.raises(RuntimeError, match='ordering'):
        m.field_susceptibility(.1, 1., zj=20.)


def test_orca_xyz_controls_and_mean_field_diagnostic():
    import json
    from benchmarks.aniso_xfie import DATA, compare, model

    data = json.loads(DATA.read_text())
    assert set(data) == {'co', 'rot', 'weak', 'seven', 'reversed', 'mean'}
    for name, row in data.items():
        m = model(row if name == 'rot' else data['co'])
        table = row['table']
        assert len(table['temperatures']) == table['header_count'] - 1
        errors, axes, restricted = compare(m, table, zj=-.12 if name == 'mean' else 0.)
        assert errors[0] < 6.5e-6
        if name == 'mean':
            assert errors[1] > .01 and errors[2] > .005
            assert restricted[0] > .006
            assert max(restricted[1:]) < 2.1e-7
        else:
            assert max(errors[1:]) < 2.1e-7
            assert axes < 1.6e-6
    native = [np.array(data[k]['table']['chi_t'][0]) for k in ['co', 'rot']]
    delta = abs(native[0] - native[1])
    assert delta[0] < 3e-6 and delta[1] > .33 and delta[2] > .43


def test_orca_powder_crosscheck():
    import json
    from benchmarks.aniso_xfie import DATA, model, quadrature

    data = json.loads(DATA.read_text())
    m = model(data['co'])
    target = quadrature(m, 5., 3., 19)
    got = m.field_susceptibility(5., 3., order=41).chi_t[1:]
    assert_allclose(got, target, atol=1e-8, rtol=0.)
    assert_allclose(got, [.713859319, 2.228957609], atol=1e-8, rtol=0.)
    assert np.max(abs(got-data['co']['table']['chi_t'][0][1:])) > .3
