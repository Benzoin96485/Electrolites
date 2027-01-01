"""One-electron sum rules, finite fields and independent Kramers averages."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import spinor_spectrum as bench, spinor_velocity as current
from electrolites import spinor_spectrum as spec, x2c_spinor as spin
from electrolites.isc import somf_gpu as somf


def _ion(*, cart=False, gaussian=False):
    return gto.M(atom='He .3 -.2 .1; H .71 .92 -.19', basis='6-31g**',
                 charge=2, spin=1, cart=cart, verbose=0, nucmod='gauss' if gaussian else None)


@pytest.mark.parametrize('cart,gaussian', [(False, False), (True, True)])
def test_direct_moments_and_finite_field(cart, gaussian):
    mol = _ion(cart=cart, gaussian=gaussian)
    f = np.arange(-4, 5)*.0004
    d = np.array([.12, .3, .82, -.6, -.1, .44, .012, -.331, .23])

    def run(t):
        a = f+t*d
        return spec.one_electron(mol, field=a[:3], qfield=a[3:], light_speed=12.,
                                 origin=(.32, .45, -.26))

    base = run(0.)
    q = base.response()
    h = 1.e-4
    displaced = [run(i*h) for i in (-2, -1, 1, 2)]
    w = np.array([1., -8., 8., -1.])/(12*h)
    assert_allclose(w @ [s.energy for s in displaced], -base.moments @ d, atol=1.e-9)
    assert_allclose(w @ [s.moments for s in displaced], q.matrix @ d, atol=1.e-8)
    assert q.quadrupole_quadrupole.shape == (6, 6)
    assert base.multiplicity.sum() == 4*mol.nao-2
    assert base.multiplicity[:base.nnegative].sum() == 2*mol.nao
    assert base.symmetry_error < 1.e-8


def test_energy_weighted_sum():
    mol = _ion()
    v = np.zeros(3)
    result = spec.one_electron(mol, quadrupole=False, light_speed=12.)
    sys = spec._system(mol, 0, 12., False, v, v, None, None)
    e, p = np.linalg.eigh(sys.h)
    x = spec.sr._electric(sys, v) @ p[:, sys.m:sys.m+2]
    value = np.vdot(x, (sys.h-e[sys.m]*np.eye(len(e))) @ x).real/3
    assert_allclose(result.sum_rule(0), value, atol=1.e-11)
    assert abs(value) > 1.e-4
    assert_allclose(result.sum_rule(0, kind='velocity'),
                    np.trace(result.response().velocity_static)/3, atol=1.e-12)


@pytest.mark.parametrize('atom', ['H', 'H2+', 'HeH++'])
def test_two_self_consistent_partners(atom):
    if atom == 'H':
        mol = current.molecule('H')
    else:
        mol = gto.M(atom=('H' if atom == 'H2+' else 'He')+' .2 .3 .1; H .77 .1 -.3',
                    charge=1 if atom == 'H2+' else 2, spin=1, verbose=0, basis='6-31g')
    args = dict(light_speed=12., origin=(.1, -.3, .2))
    s = spec.one_electron(mol, **args)
    a = spin.solve(mol, conv_tol_grad=1.e-11, **args)
    b = spin.solve(mol, conv_tol_grad=1.e-11, dm0=spin.time_reversal(a.density), **args)
    assert_allclose(s.energy, a.e_tot, atol=1.e-11)
    z = .13+.007j
    x = s.response(z.real, damping=z.imag)
    pa, pb = [state.multipole(z.real, damping=z.imag) for state in (a, b)]
    assert_allclose(s.moments, pa.moments, atol=2.e-11)
    assert_allclose(x.matrix, .5*(pa.matrix+pb.matrix), atol=3.e-10)
    va, vb = [state.velocity(z.real, damping=z.imag, regularize=False) for state in (a, b)]
    for k in ('velocity', 'dipole_current', 'dipole_dipole'):
        assert_allclose(getattr(x, k), .5*(getattr(va, k)+getattr(vb, k)), atol=3.e-10)


@pytest.mark.parametrize('negative', [True, False])
def test_spherical_spinor_eigensum(negative):
    m = current.molecule('H')
    a = spin.solve(m, light_speed=12., conv_tol_grad=1.e-11)
    s = spec.one_electron(m, light_speed=12.)
    for z in (0., .15+.007j, .002j):
        x = s.response(z.real, damping=z.imag, negative=negative)
        r, vv, lv = current.single(a, z, negative, bare=True)
        t = np.diag([1.]*3+[-1.]*3)
        full = .5*(r+t@r.T@t)
        assert_allclose(x.dipole_dipole, full[:3, :3], atol=1.e-10)
        assert_allclose(x.dipole_current, full[:3, 3:], atol=1.e-10)
        assert_allclose(x.velocity, full[3:, 3:], atol=1.e-10)
        assert_allclose(x.modified_velocity, .5*(vv+vv.T), atol=1.e-10)
        assert_allclose(x.length_velocity, np.eye(3)*lv.trace()/3, atol=1.e-10)
        assert_allclose(x.velocity-x.velocity_static, z*z*x.modified_velocity, atol=1.e-11)
        assert_allclose(x.dipole_current, 1j*z*x.length_velocity, atol=1.e-11)
    dc = s.response(negative=negative)
    for kind, mat in [('dipole', dc.dipole_dipole), ('velocity', dc.modified_velocity)]:
        assert_allclose(s.sum_rule(kind=kind, negative=negative), np.trace(mat).real/3, atol=1.e-12)


@pytest.mark.parametrize('z,rank', [(1, 1), (1, 2), (5, 1), (40, 1), (80, 2)])
def test_radial_reference(z, rank):
    row = bench.compare(z, n=10, low=-2, high=3, rank=rank)
    assert abs(row['radial']) < 5.e-9*row['signed']
    assert abs(row['radial_positive']) < 5.e-9*row['electronic']
    assert abs(row['radial_sum']) < 1.e-8
    assert row['energy_error'] > 0.


def test_tang_and_near_degenerate_lines():
    # Two nearly degenerate levels in a relativistic Coulomb field.
    x = bench.compare(40, n=28, low=-3., high=7.)
    assert x['parity_error'] < 2.e-7
    assert abs(x['relative']) < 3.e-5
    assert x['electronic'] > x['signed']
    assert abs(x['radial_positive']) < 2.e-14
    assert abs(x['radial']) < 2.e-14


def test_dynamic_radial_and_origin():
    a = np.geomspace(.01, 1.e4, 14)
    m = gto.M(atom='H 0 0 0', basis=[[ell, [x, 1.]] for ell in (0, 1) for x in a],
              spin=1, verbose=0)
    s, t = [spec.one_electron(m, quadrupole=False, light_speed=bench.C, origin=origin)
            for origin in [(0., 0., 0.), (-.2, .4, .73)]]
    z = .14+.009j
    ref = bench.radial(1, a, 1, z)
    for negative in (True, False):
        r = s.response([z.real, -z.real], damping=z.imag, negative=negative)
        assert_allclose(r.matrix[0], np.eye(3)*ref['signed' if negative else 'electronic'],
                        atol=5.e-10)
        assert_allclose(r.matrix[1], r.matrix[0].conj(), atol=1.e-11)
        assert_allclose(t.response(z.real, damping=z.imag, negative=negative).matrix,
                        r.matrix[0], atol=1.e-11)
    assert_allclose(s.moments, t.moments, atol=1.e-11)


@pytest.mark.parametrize('cart', [False, True])
def test_derivative_basis_residual(cart):
    m = _ion(cart=cart)
    d, t = somf.deriv_basis(m)
    c = somf.cart_mol(m)
    g = c.intor('int1e_ipovlpip', comp=9).reshape(3, 3, c.nao, c.nao)
    ip = gto.intor_cross('int1e_ipovlp', c, d)
    if not cart:
        u = m.cart2sph_coeff()
        g = np.einsum('ci,abcd,dj->abij', u, g, u)
        ip = np.einsum('ci,acp->aip', u, ip)
    s = d.intor('int1e_ovlp')
    for shift in (0., .04):
        t[2, -1, 2] += shift
        worst = 0.
        for i in range(3):
            scale = g[i, i].diagonal()
            err = np.diag(t[i]@s@t[i].T-2*t[i]@ip[i].T)+scale
            worst = max(worst, max(abs(err/scale)))
        assert_allclose(somf.projection_residual(m, d, t), worst, rtol=0., atol=5.e-15)
        if shift:
            assert worst > 1.e-6


def test_excited_lower_electronic_state():
    m = gto.M(atom='H 0 0 0; H 0 0 1', basis='sto-3g', charge=1, spin=1, verbose=0)
    a, b = (spec.one_electron(m, pair=i) for i in range(2))
    assert b.gap[b.nnegative] < 0.
    for key in ('dipole', 'velocity'):
        assert b.sum_rule(kind=key, negative=False) < 0.
        assert_allclose(b.sum_rule(kind=key, negative=False),
                        -a.sum_rule(kind=key, negative=False), atol=1.e-11)
    with pytest.raises(ArithmeticError, match='damping'):
        b.response([0., -b.gap[-1]], negative=False)


def test_empty_electronic_complement_and_poles():
    m = gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)
    s = spec.one_electron(m, quadrupole=False)
    assert s.sum_rule(negative=False) == 0.
    for z in (1., [-s.gap[0], 0.]):
        assert_allclose(s.response(z, negative=False).matrix, 0., atol=0.)
    with pytest.raises(ArithmeticError, match='damping'):
        s.response(-s.gap[0])
    assert np.isfinite(s.response(s.gap[0], damping=.001).matrix).all()
    with pytest.raises(ValueError, match='quadrupole'):
        s.strengths('quadrupole')
    with pytest.raises(ValueError, match='quadrupole'):
        _ = s.response().quadrupole_quadrupole


def test_input():
    m = _ion()
    with pytest.raises(ValueError, match='one electron'):
        spec.one_electron(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    for pair in (False, -1, .5, m.nao):
        with pytest.raises(ValueError, match='pair'):
            spec.one_electron(m, pair=pair)
    with pytest.raises(MemoryError):
        spec.one_electron(m, max_memory=1.e-4)
    with pytest.raises(TypeError):
        spec.one_electron(m, quadrupole=1)
    s = spec.one_electron(m)
    with pytest.raises(MemoryError):
        s.response(max_memory=1.e-6)
    with pytest.raises(ValueError):
        s.response(np.inf)
    with pytest.raises(ValueError):
        s.response(damping=-.1)
    with pytest.raises(TypeError):
        s.response(negative=1)
    with pytest.raises(ValueError):
        s.strengths('octupole')
    with pytest.raises(TypeError):
        s.sum_rule(-1.)
    with pytest.raises(ArithmeticError):
        spec._levels(np.array([1., 1.0001]))
    p = gto.M(atom='H 0 0 0', basis=[[1, [1., 1.]]], spin=1, verbose=0)
    with pytest.raises(ValueError, match='isolated'):
        spec.one_electron(p, pair=2)


def test_ground_state_formula():
    pytest.importorskip('mpmath')
    ref = float(bench.exact_1s(5, dps=18))
    assert_allclose(ref, .007190061246047617, atol=1.e-18, rtol=1.e-15)
    assert 2.14e-10 < bench.DIPOLE[5][1]-ref < 2.15e-10
    assert_allclose(float(bench.exact_1s(5, speed=137.0359895, dps=18)),
                    .007190061244659088, atol=1.e-18, rtol=1.e-15)
    assert_allclose(float(bench.exact_1s(1, 2, dps=18)),
                    bench.H_QUAD, atol=2.e-14, rtol=0.)


@pytest.mark.parametrize('reverse', [False, True])
def test_corrected_subspace(monkeypatch, reverse):
    m = _ion()
    x = spec.one_electron(m, light_speed=12.)
    original = spec.eigenpairs

    def perturbed(h):
        e, u = original(h)
        i = h.shape[-1]//2
        j = i-2 if reverse else i+2
        v = u[0, :, i:i+2].copy()
        w = u[0, :, j:j+2].copy()
        c, s = np.cos(2.e-6), np.sin(2.e-6)
        u[0, :, i:i+2] = c*v+1j*s*w
        u[0, :, j:j+2] = 1j*s*v+c*w
        return e, u

    monkeypatch.setattr(spec, 'eigenpairs', perturbed)
    y = spec.one_electron(m, light_speed=12.)
    assert y.residual < 1.e-10
    assert_allclose(y.moments, x.moments, atol=1.e-11)
    assert_allclose(y.response().matrix, x.response().matrix, atol=2.e-10)
    assert_allclose(y.sum_rule(0), x.sum_rule(0), atol=1.e-10)


def test_bad_initial_projection():
    h = np.diag([0., 0., 3., 3.]).astype(complex)
    v = np.array([[.8, -.6], [.6, .8]])
    u = np.kron(v, np.eye(2)).astype(complex)
    with pytest.raises(ArithmeticError, match='ill-resolved'):
        spec._polish(h, u, 0, 0.)
