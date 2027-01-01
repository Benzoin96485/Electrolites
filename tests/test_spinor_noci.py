"""Projected-space determinant and Kramers covariance controls."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import spinor_noci as ref
from electrolites import spinor_noci as ci, x2c_spinor as sp, spinor_doublet as sd


ROT = [[0., np.pi/2., 0.], [-np.pi/2., 0., 0.]]


@pytest.fixture(scope='module')
def state():
    return sp.solve(ref.spinor_london.system('h3'), light_speed=12.)


@pytest.mark.parametrize('projector', ['mean_field', 'core'])
def test_variational_limit(state, projector):
    full = ref.full(state, projector)
    probes = ref.determinants(full)
    assert probes['count'] == full.rank == 20
    for key in ('energy', 'overlap', 'hamiltonian', 'zeeman', 'doublet', 'hyperfine',
                'variational_gap'):
        assert abs(probes[key]) < 5.e-13
    y = ci.solve(state, rotations=ROT, projector=projector)
    pair = ci.solve(state, projector=projector)
    assert full.energies[0] < y.energies[0] < pair.energies[0]
    assert_allclose(y.energies[::2], y.energies[1::2], rtol=0., atol=0.)
    assert y.rank == 6 and pair.rank == 2
    assert y.projected_residual < 1.e-11 and y.orthogonality_error < 1.e-11
    assert_allclose(pair.energies[0], pair.hamiltonian[0, 0], rtol=0., atol=1.e-13)


@pytest.mark.parametrize('label', ['p', 'li', 'b'])
def test_explicit_fermions(label):
    row = ref.check(label)
    assert row['overlap'] < 5.e-14
    assert row['hamiltonian'] < 2.e-12
    assert row['energy'] < 1.e-9
    assert max(row[x] for x in ['zeeman', 'hyperfine', 'doublet']) < 3.e-11


def test_raw_density_and_time_reversal(state):
    y = ci.solve(state, rotations=ROT)
    s = sd._metric(state._system)
    assert_allclose(y.operator(s), 3*np.eye(y.rank), atol=3.e-12, rtol=0.)
    rng = np.random.default_rng(3309)
    raw = rng.normal(size=s.shape)+1j*rng.normal(size=s.shape)
    op = y.operator(raw)
    c = y.coefficients
    assert_allclose(c.conj().T@y.overlap@c, np.eye(y.rank), atol=2.e-12)
    assert_allclose(y.hamiltonian@c, (y.overlap@c)*y.energies, atol=2.e-12)
    for i in range(y.rank):
        for j in range(y.rank):
            d = y.density(i, j)
            assert_allclose(np.trace(raw@d), op[i, j], rtol=0., atol=4.e-12)
            reverse = y.density(i ^ 1, j ^ 1)
            assert_allclose((-1)**(i+j)*sp.time_reversal(d, components=4), reverse,
                            atol=1.e-12, rtol=0.)
    # Pull a single pair from the larger model without re-pairing roots.
    z = y.zeeman()
    for i in range(y.rank//2):
        select = slice(2*i, 2*i+2)
        pair = y.doublet(i, frame='pair')
        assert pair.overlap_singular_values is None
        assert_allclose(pair.zeeman, z[:, select, select], atol=2.e-12)
        assert_allclose(pair.densities[0, 1], y.density(2*i, 2*i+1), atol=2.e-12)


def test_time_reversed_and_dependent_generators(state):
    a = ci.solve(state, rotations=ROT)
    b = ci.solve(state, [state], rotations=ROT+[[0., 0., 0.]], batch_size=1)
    assert b.rank == a.rank and len(b.overlap) == 16
    assert max(abs(b.overlap_eigenvalues[:-b.rank])) < 1.e-12
    assert_allclose(a.energies, b.energies, atol=5.e-12, rtol=0.)
    assert_allclose(a.doublet().g, b.doublet().g, atol=5.e-12, rtol=0.)
    x = ci.solve(state, rotations=[[0., .001, 0.]], cutoff=.001)
    assert x.rank == 2 and x.full_residual > x.projected_residual
    z = a.rediagonalize(.01)
    other = ci.solve(state, rotations=ROT, cutoff=.01)
    assert z.rank == other.rank == 2
    assert_allclose(z.energies, other.energies, atol=2.e-12, rtol=0.)
    assert_allclose(z.rediagonalize(a.cutoff).energies, a.energies, atol=2.e-12, rtol=0.)
    with pytest.raises(ValueError, match='cutoff'):
        z.rediagonalize(0.)


def test_unitary_covariance_and_magnetism(state):
    opts = dict(rotations=ROT)
    a = ci.solve(state, **opts)
    c = state.mo_coeff.copy()
    rng = np.random.default_rng(1111)
    c[:, :3] = c[:, :3]@np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    b = ci.solve(replace(state, mo_coeff=c), **opts)
    assert_allclose(a.energies, b.energies, atol=5.e-12, rtol=0.)
    x = a.doublet(atoms=[1], magnetization=2.3)
    y = b.doublet(atoms=[1], magnetization=2.3)
    assert_allclose(x.g, y.g, rtol=0., atol=5.e-12)
    assert_allclose(x.hyperfine[0].A, y.hyperfine[0].A, atol=2.e-9, rtol=0.)
    z = a.magnetic_response(4., [.1, -.31, .25])
    q = b.magnetic_response(4., [.1, -.31, .25])
    assert_allclose(z.moment_mu_b, q.moment_mu_b, rtol=0., atol=2.e-10)
    assert_allclose(z.susceptibility_cm3_mol, q.susceptibility_cm3_mol,
                    rtol=0., atol=3.e-11)


def test_single_electron_and_temperature():
    m = gto.M(atom='H 0 0 0; H .5 .1 -.6', spin=1, charge=1, basis='sto-3g', verbose=0)
    y = ci.solve(sp.solve(m, light_speed=12.), projector='core', rotations=ROT)
    z = sd.one_electron(m, light_speed=12., gauge='common', balance='rkb')
    assert_allclose(y.energies[0], z.energy, rtol=0., atol=2.e-12)
    assert_allclose(y.doublet().g, z.g, rtol=0., atol=1.e-11)
    assert y.rank == 2
    a, b = [r.magnetic_response(22., (.17, -.2, .3)) for r in (y, z)]
    assert_allclose(a.moment_mu_b, b.moment_mu_b, rtol=0., atol=1.e-12)


def test_stationary_axes():
    data = ref.scan('water', basis='sto-3g')
    a, b, _, d = data['results']
    assert a['rank'] == 2 and b['rank'] == 6
    assert d['rank'] >= 6
    assert b['energy'] < a['energy'] and min(b['g']) > min(a['g'])
    assert_allclose(b['shift_ppm'], [-222.6, 1883.5, 9524.1], atol=.5, rtol=0.)


def test_rank_and_input_guards(state):
    for option in ({'min_projection': 0.}, {'cutoff': 1.}, {'batch_size': 0},
                   {'projector': 'uhf'}, {'rotations': [[np.inf, 0., 0.]]}):
        with pytest.raises(ValueError):
            ci.solve(state, **option)
    with pytest.raises(TypeError):
        ci.solve(state, states=[None])
    with pytest.raises(ValueError, match='incompatible'):
        ci.solve(state, states=[sp.solve(state.mol)])
    with pytest.raises(ValueError, match='poorly'):
        ci.solve(state, projector='core', min_projection=1.)
    m = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='odd'):
        ci.solve(sp.solve(m))
    model = ci.solve(state, rotations=ROT)
    with pytest.raises(ValueError, match='isolated'):
        model.doublet(0, min_gap=10.)
    with pytest.raises(ValueError):
        model.density(-1)
    with pytest.raises(ValueError):
        model.operator(np.eye(2))
    with pytest.raises(ValueError):
        model.doublet(3)
    with pytest.raises(MemoryError):
        ci._limits(state._system, 10000, 10)
