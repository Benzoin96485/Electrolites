"""Differentiate independent surface data and compare with the value-only code."""
import numpy as np
import pytest

from electrolites import cosmors as rs, cosmors_geometry as geo
from test_cosmors import DATA, stored


def profiles(parameters='24a'):
    rng = np.random.default_rng(601)

    def surface(z, n, volume):
        coords = rng.normal(scale=1.5, size=(n, 3))
        area = rng.uniform(.3, .6, n)
        q = rng.normal(scale=.004, size=n)
        return rs.Segments(coords, area, q-q.mean(), np.arange(n) % len(z), z, volume,
                           -.017, parameters=parameters)

    return [surface(z, n, v) for z, n, v in (([1, 6, 7], 8, 6.), ([1, 8, 1], 10, 4.),
                                               ([8, 6, 1, 1], 13, 11.))]


def moved(m, field, change):
    args = {k: getattr(m, k) for k in ('coords', 'area', 'charge', 'volume', 'e_diel')}
    args[field] = args[field]+change
    return rs.Segments(**args, atom=m.atom, z=m.z, rings=m.rings, parameters=m.parameters)


@pytest.mark.parametrize('step', [.001, None])
@pytest.mark.parametrize('x,pars,ref,comb', [([.21, .28, .51], '24a', 'pure', True),
                                             ([0., .4, .6], 'orca7', 'conductor', False),
                                             ([0., 0., 1.], 'orca7', 'pure', True)])
def test_activity_partials(step, x, pars, ref, comb):
    ms = profiles(pars)
    opts = dict(reference=ref, combinatorial=comb, step=step)
    out = geo.activity_derivatives(ms, x, 327., **opts)
    np.testing.assert_allclose(out['ln_gamma'], rs.ln_gamma(ms, x, 327., **opts), atol=2.e-12)
    assert out['adjoint_residual'] < 1.e-12
    rng = np.random.default_rng(106)
    for j, (m, deriv) in enumerate(zip(ms, out['derivatives'])):
        np.testing.assert_allclose(deriv['coords'].sum(axis=1), 0., atol=1.e-13)
        if x[j] == 0.:
            np.testing.assert_allclose(np.delete(deriv['charge'], j, axis=0), 0., atol=1.e-11)
        for field, grad in deriv.items():
            direction = rng.normal(size=grad.shape[1:])
            if field == 'charge':
                direction *= .01
            slope = grad.reshape(len(ms), -1) @ direction.ravel()

            def value(h):
                pair = ms.copy()
                pair[j] = moved(m, field, h*direction)
                return rs.ln_gamma(pair, x, 327., **opts)

            h = 1.e-6
            np.testing.assert_allclose(slope, (value(h)-value(-h))/(2.*h), atol=2.e-8, rtol=1.e-7)


@pytest.mark.parametrize('step', [.001, None])
@pytest.mark.parametrize('pars,volume', [('24a', None), ('orca7', None), ('24a', 83.)])
def test_solvation_partials(step, pars, volume):
    pair = profiles(pars)[:2]
    opts = dict(molar_volume=volume, step=step)
    out = geo.gsolv_derivatives(*pair, **opts)
    for name, amount in rs.gsolv(*pair, **opts).items():
        assert out[name] == pytest.approx(amount, abs=1.e-11)
    rng = np.random.default_rng(106)
    for j, deriv in enumerate(out['derivatives']):
        for field, grad in deriv.items():
            direction = rng.normal(size=np.shape(grad))
            if field == 'charge':
                direction *= .01

            def value(h):
                ms = pair.copy()
                ms[j] = moved(pair[j], field, h*direction)
                return rs.gsolv(*ms, **opts)

            h = 1.e-6
            a, b = value(h), value(-h)
            for key, group in dict(out['term_derivatives'], dgsolv=out['derivatives']).items():
                slope = np.sum(group[j][field]*direction)
                assert slope == pytest.approx((a[key]-b[key])/(2.*h), abs=3.e-8, rel=1.e-7)
    qspr = out['term_derivatives']['volume'][1]
    if volume or pars == 'orca7':
        assert not any(np.any(d) for d in qspr.values())
    else:
        assert np.linalg.norm(qspr['charge']) > .1


def simple(s, z=(1, 8), **parameters):
    # The smoothing kernel vanishes between the two distant points.
    return rs.Segments([[0., 0., 0.], [60., 0., 0.]], [1., 1.], [-s, s], [0, 1], z,
                       2., -.01, parameters=parameters)


def test_grid_and_hydrogen_boundaries():
    a = simple(.013)
    with pytest.raises(ValueError, match='bin boundary'):
        geo.activity_derivatives([a], [1.])
    out = geo.activity_derivatives([a], [1.], step=None)
    assert out['margins'][0]['hydrogen_bond'] == pytest.approx(.013-rs.PARAMETERS['sigma_hb'])
    assert out['margins'][0]['bin'] == np.inf
    limit = rs.PARAMETERS['sigma_hb']
    b = simple(limit, z=(1, 14))
    with pytest.raises(ValueError, match='hydrogen-bond'):
        geo.gsolv_derivatives(b, a, step=None)
    # Neither a disabled H-bond nor a contact between two absent probes
    # can create a kink in the activities themselves.
    geo.activity_derivatives([b, a], [0., 1.], 1000., step=None)
    geo.activity_derivatives([a, b, simple(.0051)], [0., 0., 1.], step=None)
    geo.gsolv_derivatives(b, a, step=.00073)
    with pytest.raises(ValueError, match='bin boundary'):
        geo.activity_derivatives([simple(.012999999)], [1.], branch_tol=2.e-9)


def test_duplicate_continuous_descriptors():
    m = simple(.0137)
    out = geo.activity_derivatives([m, m], [.3, .7], step=None)
    # Moving both copies of the same species keeps the mixture ideal.
    for field in out['derivatives'][0]:
        np.testing.assert_allclose(sum(d[field] for d in out['derivatives']), 0., atol=1.e-10)


def test_orca_profiles():
    case = DATA['cases']['acetone in water']
    a = stored('acetone', case['e_gas'], parameters='orca7')
    b = stored('solvent water', parameters='orca7')
    out = geo.gsolv_derivatives(a, b)
    assert out['dgsolv_kcal'] == pytest.approx(case['dgsolv'], abs=2.e-5)
    assert out['molar_volume'] == rs.WATER
    for j, m in enumerate((a, b)):
        # An infinitesimal area transfer on unmodified ORCA data.
        direction = np.zeros(len(m.area))
        direction[np.argsort(-m.area, kind='stable')[:2]] = [1., -1.]

        def value(h):
            pair = [a, b]
            pair[j] = moved(m, 'area', h*direction)
            return rs.gsolv(*pair)['dgsolv']

        h = 3.e-6
        slope = out['derivatives'][j]['area'] @ direction
        assert slope == pytest.approx((value(h)-value(-h))/(2.*h), abs=5.e-8)


def test_surface_inputs():
    ms = profiles()
    with pytest.raises(TypeError, match='Segments'):
        geo.activity_derivatives([ms], [1.])
    with pytest.raises(ValueError, match='neutral'):
        geo.gsolv_derivatives(moved(ms[0], 'charge', .1), ms[1])
    with pytest.raises(MemoryError, match='coarser'):
        geo.gsolv_derivatives(*ms[:2], max_memory=.001)
    with pytest.raises(ValueError, match='branch_tol'):
        geo.activity_derivatives(ms, [.2, .3, .5], branch_tol=-.1)
    ms[1].charge += np.linspace(-.01, .01, len(ms[1].charge))
    with pytest.raises(ValueError, match='stale'):
        geo.gsolv_derivatives(*ms[:2])


def test_exact_probe_contact_derivative():
    """A single donor can contact one of the two equal solvent patches."""
    s = .0137
    a = simple(s, z=(1, 14), alpha=0.)
    b = simple(s, z=(14, 8), alpha=0.)
    t = 298.15
    out = geo.activity_derivatives([a, b], [0., 1.], t, step=None, combinatorial=False)
    p = a.parameters
    u = s-p['sigma_hb']
    strength = p['c_hb']/(rs.R*t)
    contact = np.exp(p['a_eff']*strength*u**2)
    assert out['ln_gamma'][0] == pytest.approx(-np.log(.5*(1.+contact))/p['a_eff'], abs=1.e-13)
    slope = strength*u*contact/(1.+contact)
    for d, target in zip(out['derivatives'], ([slope, 0.], [0., -slope])):
        np.testing.assert_allclose(d['charge'][0], target, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(d['charge'][1], 0., atol=1.e-12)


def test_external_methanol_in_water():
    """opencosmorspy 1.0.0, centered transfer of ±1e−6 e on ORCA segments 172/173."""
    case = DATA['cases']['methanol in water']
    solute = stored('methanol', case['e_gas'], bohr=.52917721092)
    water = stored('solvent water', bohr=.52917721092)
    a = geo.activity_derivatives([solute, water], [.3, .7])['derivatives'][0]['charge']
    g = geo.gsolv_derivatives(solute, water, molar_volume=18.06863632)['derivatives'][0]['charge']
    np.testing.assert_allclose(np.r_[a[:, 172]-a[:, 173], g[172]-g[173]],
                               [-4.71825829, -.10539957, -49.28765046], atol=1.e-7, rtol=0.)


def test_orca_native_methanol_charge_transfer():
    """Integrate along the ORCA cell and compare native openCOSMORS energy changes."""
    case = DATA['cases']['methanol in water']
    solute = stored('methanol', case['e_gas'], parameters='orca7')
    water = stored('solvent water', parameters='orca7')
    transfer = np.zeros(len(solute.area))
    transfer[172], transfer[173] = 1., -1.
    h = 6.25e-6
    # Independent ORCA 7.0.0 openCOSMORS endpoints from benchmarks/cosmors_geometry.py
    # at +h, -h, +h/2, -h/2 respectively, converted from kcal/mol to kJ/mol.
    reference = [-19.557790733337402, -19.557178241729737, -19.55763711166382, -19.55732986831665]
    slopes = []
    for t in (h, -h, h/2., -h/2., 0.):
        m = moved(solute, 'charge', t*transfer)
        np.testing.assert_array_equal(m._cells(.001)[1], solute._cells(.001)[1])
        result = geo.gsolv_derivatives(m, water)
        slopes.append(result['derivatives'][0]['charge'] @ transfer)
    integral = h*np.dot(slopes, [1., 1., 4., 4., 2.])/6.
    half = h*np.dot(slopes[2:], [1., 1., 4.])/6.
    assert integral == pytest.approx(reference[0]-reference[1], abs=1.e-7)
    assert half == pytest.approx(reference[2]-reference[3], abs=1.5e-6)


@pytest.mark.parametrize('step', [.001, None])
@pytest.mark.parametrize('source,x,moving', [('24a', [.2, .3, .5], 1), ('orca7', [0., 0., 1.], 0)])
def test_commuting_thermodynamic_partials(step, source, x, moving):
    """Differentiate a forward response and a transpose response in opposite orders."""
    ms = profiles(source)
    x = np.array(x)
    t = 327.
    m = ms[moving]
    probe = np.zeros_like(m.charge)
    probe[:2] = [.01, -.01]

    def forward(scale):
        pair = ms.copy()
        pair[moving] = moved(m, 'charge', scale*probe)
        if step is not None:
            np.testing.assert_array_equal(pair[moving]._cells(step)[1], m._cells(step)[1])
        return rs.activity_response(pair, x, t, step=step)

    def adjoint(fraction, temperature):
        result = geo.activity_derivatives(ms, fraction, temperature, step=step)
        return result['derivatives'][moving]['charge'] @ probe

    delta = 1.e-6
    up, down = forward(delta), forward(-delta)
    dt = .04
    mixed_t = (up['dln_gamma_dT']-down['dln_gamma_dT'])/(2.*delta)
    np.testing.assert_allclose((adjoint(x, t+dt)-adjoint(x, t-dt))/(2.*dt),
                               mixed_t, atol=5.e-9, rtol=1.e-6)
    mixed_n = (up['dln_gamma_dn']-down['dln_gamma_dn'])/(2.*delta)
    np.testing.assert_allclose(x @ mixed_n, 0., atol=1.e-8)
    dn = 2.e-5
    for k, axis in enumerate(np.eye(len(x))):
        def slope(amount):
            return adjoint((x+amount*axis)/(1.+amount), t)
        if x[k] == 0.:
            diff = (-3.*slope(0.)+4.*slope(dn)-slope(2.*dn))/(2.*dn)
        else:
            diff = (slope(dn)-slope(-dn))/(2.*dn)
        np.testing.assert_allclose(diff, mixed_n[:, k], atol=1.e-7, rtol=1.e-6)
