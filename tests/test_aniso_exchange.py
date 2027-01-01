"""Effective pair interactions. Independent product, gauge and native controls."""
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.aniso_exchange import CHANGES, DATA, cases, compare, setup
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso, aniso_exchange as ex
from electrolites.aniso import Center, SpinOrbitModel

EYE = np.eye(3)


def _action(r, a):
    return np.einsum('ij,jab->iab', r, a)


def _site(g=2., s=.5, position=None, q=None):
    spin = aniso._spin(s)
    a = _action(aniso._tensor(g), spin)
    m = SpinOrbitModel(np.zeros(spin.shape[1]), spin, a-aniso.GE*spin)
    return Center(m, len(m.energies_cm), position, q)


def _product(a, j, b):
    return -sum(j[x, y]*np.kron(a[x], b[y]) for x in range(3) for y in range(3))


def test_decomposition_dm_sign_and_weights():
    d = np.array([.3, -.4, .8])
    j = aniso.exchange_tensor(-2., diagonal=[-.3, .9, -.6], dm=d)
    k = ex.decompose(j)
    assert_allclose(k.dm_cm, d)
    assert_allclose(k.isotropic_cm, -2.)
    assert_allclose(k.symmetric_cm, np.diag([-.3, .9, -.6]))
    assert_allclose(k.matrix_cm, k.symmetric_cm+k.antisymmetric_cm+k.isotropic_cm*EYE)
    assert_allclose(k.weights_percent @ k.weights_percent, 10000.)
    assert k.weights_percent.sum() > 100.
    assert_array_equal(ex.decompose(0.).weights_percent, 0.)
    x, y, z = aniso._spin(.5)
    cross = [np.kron(a, b)-np.kron(b, a) for a, b in ((y, z), (z, x), (x, y))]
    assert_allclose(_product(aniso._spin(.5), k.antisymmetric_cm, aniso._spin(.5)),
                    sum(v*t for v, t in zip(d, cross)))


def test_dipolar_tensor_and_swapped_sites():
    a = _site([1., 3., 5.], position=np.array([2., 3., 4.]))
    b = _site([1.5, 2., 4.], position=np.array([1., 5., 2.]))
    j = aniso.exchange_tensor(.6, dm=[.1, -.2, .5])
    r = ex.project(a, b, j, dipolar=True, axes=(EYE, EYE))
    n = (b.position-a.position)/3
    k = aniso.DIPOLAR/27*np.diag([1., 3., 5.]) @ (3*np.outer(n, n)-EYE) @ np.diag([1.5, 2., 4.])
    assert_allclose(r.dipolar.matrix_cm, k)
    assert_allclose(r.total.matrix_cm, j+k)
    assert_allclose(r.operator_cm(), _product(a.model.spin, j+k, b.model.spin))
    assert_allclose(r.operator_cm(), r.operator_cm(bilinear=True))
    flip = ex.project(b, a, j.T, dipolar=True, axes=(EYE, EYE))
    assert_allclose(flip.total.matrix_cm, r.total.matrix_cm.T)
    assert_allclose(flip.total.dm_cm, -r.total.dm_cm)
    assert_allclose(r.bilinear_fraction, 1.)


def test_two_canted_principal_frames_and_common_frame():
    u, v, rot = Rotation.random(3, random_state=205).as_matrix()
    a, b = (_site(q @ np.diag([1., 1.3, 5.]) @ q.T) for q in (u, v))
    r = ex.project(a, b, 1.1)
    assert r.left.axes_resolved.all() and r.right.axes_resolved.all()
    assert np.linalg.norm(r.total.dm_cm) > .1
    assert_allclose(r.total.matrix_cm, 1.1*r.left.axes.T @ r.right.axes, atol=3.e-14)
    assert_allclose(r.lab.matrix_cm, 1.1*EYE, atol=3.e-14)
    assert_allclose(r.lab.dm_cm, 0., atol=3.e-14)
    # Swapping the signs of two principal directions can change a local
    # decomposition. Expressing both spins in the lab restores the same J.
    r2 = ex.project(a, b, 1.1, axes=(u @ np.diag([1, -1, -1]), v))
    assert_allclose(r2.lab.matrix_cm, r.lab.matrix_cm, atol=3.e-14)
    j = aniso.exchange_tensor(1.2, dm=[.8, -.4, .3])
    aa, bb = (Center(c.model.rotated(rot), 2) for c in (a, b))
    rr = ex.project(aa, bb, rot @ j @ rot.T)
    assert_allclose(rr.lab.dm_cm, rot @ ex.decompose(j).dm_cm, atol=3.e-14)
    assert_allclose(rr.total.singular_values_cm, ex.decompose(j).singular_values_cm)


def test_axis_resolution_phase_flags_and_zero_interaction():
    r = ex.project(_site([0., 0., 4.]), _site())
    assert_array_equal(r.left.axes_resolved, [False, False, True])
    assert_array_equal(r.right.axes_resolved, False)
    assert_array_equal(r.left.phase_defined, [False])
    assert np.isnan(r.bilinear_fraction)
    assert_array_equal(r.rank_norms_cm, 0.)
    raw = ex.project(_site(), _site(), 1., basis='input')
    assert raw.left.axes is None and raw.right.phase_defined is None
    with pytest.raises(ValueError, match='input basis'):
        _ = raw.lab


@pytest.mark.parametrize('n,m', [(2, 2), (3, 2), (4, 3), (4, 4)])
def test_independent_rank_one_fit_and_full_reconstruction(n, m):
    rng = np.random.default_rng(1356+n+10*m)

    def site(size):
        z = rng.normal(size=(3, size, size))+1j*rng.normal(size=(3, size, size))
        op = z+z.conj().swapaxes(1, 2)
        return _site(rng.uniform(1., 3., 3), (size-1)/2, rng.normal(size=3), op)

    a, b = site(n), site(m)
    j = rng.normal(size=(3, 3))
    pair = ex.project(a, b, j, dipolar=True, basis='input')
    h = aniso._product_hamiltonian([a, b], [(0, 1, j)], True, 64)[-1]
    assert_allclose(pair.operator_cm(), h, atol=1.e-12)
    # Fit the entire matrix by least squares on nine spin products.
    basis = np.stack([-np.kron(x, y).ravel() for x in a.model.spin for y in b.model.spin], axis=1)
    k = np.linalg.lstsq(basis, h.ravel(), rcond=None)[0]
    assert_allclose(pair.total.matrix_cm, k.reshape(3, 3), atol=1.e-12)
    h11 = pair.operator_cm(bilinear=True)
    assert_allclose(h11, (basis @ k).reshape(h.shape), atol=1.e-12)
    assert_allclose(np.vdot(h-h11, h11), 0., atol=2.e-11)
    assert_allclose(pair.bilinear_fraction, (np.linalg.norm(h11)/np.linalg.norm(h))**2)
    norms = pair.rank_norms_cm
    assert_allclose(np.linalg.norm(norms), np.linalg.norm(h))
    recovered = np.zeros_like(h)
    for i, rank in np.ndindex(n, m):
        coeff = pair.stevens_cm(i, rank)
        block = sum(coeff[x+i, y+rank]*np.kron(aniso.stevens(pair.left.spin, i, x),
                                             aniso.stevens(pair.right.spin, rank, y))
                    for x in range(-i, i+1) for y in range(-rank, rank+1))
        recovered += block
        assert_allclose(np.linalg.norm(block), norms[i, rank], atol=1.e-12)
    assert_allclose(recovered, h, atol=1.e-12)


def test_exact_octupole_and_bilinear_truncation():
    q = np.zeros((3, 4, 4), complex)
    q[2] = aniso._spin(1.5)[2]+.27*aniso.stevens(1.5, 3, 0)
    r = ex.project(_site(s=1.5, q=q), _site(), -3.4, axes=(EYE, EYE))
    assert_allclose(r.exchange.matrix_cm, np.diag([0., 0., -3.4]), atol=1.e-15)
    assert_allclose(r.stevens_cm(3, 1)[3, 1], .27*3.4)
    assert_allclose(r.rank_norms_cm[[0, 2]], 0., atol=1.e-13)
    assert 0. < r.bilinear_fraction < .9
    residual = 3.4*.27*np.kron(aniso.stevens(1.5, 3, 0), aniso._spin(.5)[2])
    assert_allclose(r.operator_cm()-r.operator_cm(bilinear=True), residual, atol=1.e-14)


def test_native_tables_and_fixed_axes_under_basis_changes():
    saved = json.loads(DATA.read_text())
    reference = cases()[1]
    assert set(reference) == set(saved['cases'])
    for name, row in saved['cases'].items():
        assert all(row[k] == v for k, v in reference[name].items())
        assert row['status'] == 0
    assert sum(len(r['terms']) for r in saved['cases'].values()) == 20
    report = dict(compare(saved))
    assert len(report) == 18
    for name, r in report.items():
        assert r['exchange'] < 9.e-10 and r.get('dip', 0.) < 1.53e-7, name
        assert r['weight'] < .0005 and r['levels'] < 2.4e-7, name
        if name in CHANGES:
            assert r['axis_change'] == 0. and r['level_change'] == 0., name
            assert r['zeeman_change'] < 1.1e-13
            control = report[CHANGES[name][0]]
            assert abs(r['iso_input']-control['iso_input']) > .05
            assert_allclose(r['iso_mag'], control['iso_mag'], atol=1.e-11, rtol=0.)
            assert_allclose(r['fraction_mag'], control['fraction_mag'], atol=1.e-11, rtol=0.)
    assert report['rotate_left']['iso_input'] < -1.29 < 0 < report['af']['iso_input']
    assert report['quartets']['fraction_input'] < .009 and report['quartets']['fraction_mag'] > .64


def test_magnetic_frame_against_native_axes_and_hamiltonian():
    archive, co = replay()
    models = [model(co), model(archive['cobalt'])]
    saved = json.loads(DATA.read_text())['cases']
    reference = {}
    for name in ['af', 'eight', 'dip', 'quartets', *CHANGES]:
        if name == 'rotate_mixed':
            continue
        row = saved[name]
        sites, j, dip = setup(row, models)
        pair = ex.project(*sites, j, dipolar=dip)
        for site, native in zip((pair.left, pair.right), row['g_axes']):
            principal = np.array(native)[:, 1:].T
            assert_allclose(abs(site.axes.T @ principal), EYE, atol=9.e-6)
        u = np.kron(pair.left.basis, pair.right.basis)
        h = aniso._product_hamiltonian(sites, [(0, 1, j)], dip, 16)[-1]
        e = [s.model.energies_cm[:s.nstates] for s in sites]
        h -= np.diag(np.add.outer(*e).ravel())
        assert_allclose(pair.operator_cm(), u.conj().T @ h @ u, atol=1.e-12)
        if name in CHANGES:
            base = reference[CHANGES[name][0]]
            assert_allclose(pair.operator_cm(), base.operator_cm(), atol=2.e-11, rtol=0.)
            assert_allclose(pair.total.matrix_cm, base.total.matrix_cm, atol=2.e-11, rtol=0.)
        else:
            reference[name] = pair


def test_invalid_inputs():
    a = _site()
    with pytest.raises(ValueError, match='at least two'):
        ex.project(Center(a.model, 1), a)
    with pytest.raises(ValueError, match='basis'):
        ex.project(a, a, basis='other')
    with pytest.raises(ValueError, match='axes'):
        ex.project(a, a, basis='input', axes=(EYE, EYE))
    with pytest.raises(ValueError, match='two local'):
        ex.project(a, a, axes=EYE)
    with pytest.raises(ValueError, match='right-handed'):
        ex.project(a, a, axes=(-EYE, None))
    with pytest.raises(ValueError, match='real'):
        ex.project(a, a, 2.+1j)
    with pytest.raises(ValueError, match='positions'):
        ex.project(a, a, dipolar=True)
    with pytest.raises(ValueError, match='distinct'):
        b = _site(position=[0., 0., 0.])
        ex.project(b, b, dipolar=True)
    with pytest.raises(ValueError, match='rank'):
        ex.project(a, a).stevens_cm(2, 1)
    with pytest.raises(ValueError, match='max_states'):
        ex.project(a, a).operator_cm(max_states=3)


def test_native_doublet_covariance_without_electronic_replay():
    # These SO(3) matrices follow directly from U^dagger sigma_a U.
    rotation = {'phase': np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]),
                'rotate': np.array([[-.28, 0., .96], [0., 1., 0.], [-.96, 0., -.28]])}
    rows = json.loads(DATA.read_text())['cases']
    for name, (base, site, change) in CHANGES.items():
        if base == 'eight':
            continue
        a, b = rows[base], rows[name]
        assert a['g_axes'] == b['g_axes']
        assert a['energy'] == b['energy']
        for key, table in a['terms'].items():
            k = np.array(table['matrices'][0])
            ref = k @ rotation[change] if site else rotation[change].T @ k
            actual = np.array(b['terms'][key]['matrices'][0])
            assert_allclose(actual, ref, atol=7.e-12, rtol=0.)
            assert np.max(abs(abs(k)-abs(actual))) > 1.e-3
