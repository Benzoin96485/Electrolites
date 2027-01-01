"""Ewald checks independent of the splitting, phase convention and spin model."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.spatial.transform import Rotation

from benchmarks import aniso_dipolar_lattice as bench
from electrolites import aniso, aniso_dipolar_lattice as dl, aniso_weiss as aw

PARAMS = [4.1, 6.7, 7.2, 68., 75., 54.]
SITES = np.array([[.23, -.07, .11], [.83, .29, .63], [.04, .62, .81]])
Q = np.array([.27, -.15, .07])


def _matrix(blocks):
    return np.block([[block for block in row] for row in blocks])


@pytest.mark.parametrize('q,expected', [
    (dl.GAMMA, [0., 0., 0.]), ([.5, 0., 0.], [-9.6874, 4.8437, 4.8437]),
    ([.5, .5, 0.], [-2.6767, -2.6767, 5.3535]), ([.5, .5, .5], [0., 0., 0.])])
def test_simple_cubic_johnston_table_ii(q, expected):
    a = 3.72
    cell = bench.tetragonal(a, a)
    s = dl.DipolarLattice(cell, [[0., 0., 0.]])
    assert_allclose(-s.tensor(q)[0, 0]*a**3, np.diag(expected), atol=1.e-4, rtol=0.)


def test_mn12_sphere_needle_plate_and_measurement():
    moments = [[0., 0., 20.]]*2
    sphere = bench.mn12()
    needle = bench.mn12(bench.NEEDLE)
    plate = bench.mn12(bench.PLATE)
    vol = sphere.cell.volume_angstrom3
    zz = [-vol*x.tensor()[0, :, 2, 2].sum() for x in (sphere, needle, plate)]
    assert_allclose(zz[:2], [2.155, 10.53], atol=.004)
    assert_allclose(np.array(zz)-zz[0], [0., 8*np.pi/3, -16*np.pi/3], atol=1.e-11)
    # Direct bare dipolar sum. Its shell errors can be nonmonotone.
    assert abs(bench.mn12_sphere([2000.])[0]-zz[0]) < 7.e-5
    bz_mt = needle.uniform(moments).field_t[:, 2]*1000
    assert_allclose(bz_mt, 52.6, atol=.03)
    assert np.all(abs(bz_mt-51.5) < 8.5)
    assert np.all(plate.uniform(moments).field_t[:, 2] < 0.)


def test_antiferromagnetic_mnf2_and_dipolar_critical_mode():
    s = bench.mnf2()
    d = -4.8734**3*s.tensor()
    assert_allclose(d[0, 0]+d[0, 1], np.diag([-2.1609, -2.1609, 4.3219]), atol=.0003)
    assert_allclose(d[0, 0]-d[0, 1], np.diag([-6.9319, -6.9319, 13.8639]), atol=.0007)
    n = np.array([[0., 0., 1.], [0., 0., -1.]])
    m = 5*n
    field = s.uniform(m)
    assert_allclose(field.field_t, n*.55540089, atol=1.e-8)
    alt = bench.mnf2(demagnetization=bench.PLATE)
    assert_allclose(alt.uniform(m).field_t, field.field_t, atol=1.e-13)
    tc = s.critical_temperature(.05, 10.)
    # Susceptibility of a spin 5/2 with isotropic g=2.
    expect = 2**2*2.5*3.5/3 * field.field_t[0, 2]*aniso.MUB_CM/(5*aniso.KB_CM)
    assert_allclose(tc.temperature, expect, atol=1.e-11)
    assert_allclose(tc.projector, np.outer(n, n)/2, atol=1.e-11)
    assert_allclose(s.weiss().critical_temperature(.05, 10.).temperature, expect, atol=1.e-11)
    ordered = s.weiss().stationary(.2, spin=m)
    assert ordered.stability == 'stable'
    assert_allclose(ordered.spin, ordered.local_moment_mu_b, atol=1.e-12)
    assert_allclose(ordered.moment_mu_b, 0., atol=1.e-10)
    assert_allclose(ordered.internal_energy_cm, s.uniform(ordered.spin).energy_cm, atol=1.e-11)


def test_low_symmetry_supercell_zone_folding():
    # Fold a genuinely complex q onto Gamma in a 3 x 2 x 1 supercell.
    # With the cell-translation convention only the integer shifts carry phase.
    cell = aniso.CrystalCell(PARAMS)
    s = dl.DipolarLattice(cell, SITES)
    scale = np.array([3, 2, 1])
    q = np.array([1./3, .5, 0.])
    shifts = np.array(list(product(*(range(i) for i in scale))))
    expanded = (shifts[:, None, :]+SITES)/scale
    supercell = aniso.CrystalCell([*(scale*PARAMS[:3]), *PARAMS[3:]])
    crystal = dl.DipolarLattice(supercell, expanded.reshape(-1, 3), demagnetization=bench.PLATE)
    blocks = crystal.tensor()[:3].reshape(3, len(shifts), 3, 3, 3)
    folded = np.einsum('j,ijkab->ikab', np.exp(2j*np.pi*(shifts @ q)), blocks)
    assert abs(folded.imag).max() > .001
    assert_allclose(s.tensor(q), folded, atol=2.e-13, rtol=0.)


def test_ewald_splitting_gauge_and_time_reversal():
    cell = aniso.CrystalCell(PARAMS)
    s = dl.DipolarLattice(cell, SITES)
    d = s.tensor(Q)
    assert_allclose(d.conj(), s.tensor(-Q), atol=1.e-14)
    assert_allclose(_matrix(d), _matrix(d).conj().T, atol=1.e-14)
    assert_allclose(d, s.tensor(Q+[1., -2., 3.]), atol=1.e-14)
    assert_allclose(np.trace(d, axis1=2, axis2=3), 0., atol=1.e-13)
    for scale in [.43, 2.1]:
        alt = dl.DipolarLattice(cell, SITES, eta_inv_angstrom=scale*s.eta_inv_angstrom, cutoff=7.)
        assert_allclose(d, alt.tensor(Q), atol=2.e-13, rtol=0.)
        assert_allclose(s.tensor(), alt.tensor(), atol=2.e-13, rtol=0.)
    shifts = np.array([[1, -2, 0], [2, 0, 0], [1, 1, -3]])
    phase = np.exp(2j*np.pi*(shifts @ Q))
    changed = dl.DipolarLattice(cell, SITES+shifts+.1).tensor(Q)
    assert_allclose(changed, d*np.outer(phase, phase.conj())[:, :, None, None], atol=1.e-14)


def test_directional_limit_and_shape():
    cell = aniso.CrystalCell(PARAMS)
    ref = dl.DipolarLattice(cell, SITES, demagnetization='periodic')
    eta = 4*np.pi/cell.volume_angstrom3
    v = np.linalg.solve(cell.matrix_angstrom.T, Q)
    v /= np.linalg.norm(v)
    n = np.outer(v, v)
    limit = dl.DipolarLattice(cell, SITES, demagnetization=n)
    assert_allclose(limit.tensor(), ref.tensor()+eta*n, atol=1.e-14)
    assert_allclose(ref.tensor(1.e-10*Q), limit.tensor(), atol=8.e-11)
    assert_allclose(ref.tensor(Q), limit.tensor(Q), atol=1.e-14)
    assert_allclose(np.trace(ref.tensor(), axis1=2, axis2=3), -eta, atol=1.e-13)
    rot = Rotation.from_rotvec([-.18, .53, .1]).as_matrix()
    other = dl.DipolarLattice(aniso.CrystalCell(PARAMS, rotation=rot), SITES,
                              demagnetization=rot @ n @ rot.T)
    for q in [Q, dl.GAMMA]:
        assert_allclose(other.tensor(q), rot @ limit.tensor(q) @ rot.T, atol=2.e-13)


def test_uniform_energy_gradient_and_finite_pair():
    s = dl.DipolarLattice(aniso.CrystalCell(PARAMS), SITES)
    m = np.random.default_rng(9).normal(size=(3, 3))
    result = s.uniform(m)
    grad = []
    for step in np.eye(9).reshape(9, 3, 3)*1.e-4:
        grad.append((s.uniform(m+step).energy_cm-s.uniform(m-step).energy_cm)/2.e-4)
    assert_allclose(np.reshape(grad, m.shape), -aniso.MUB_CM*result.field_t, atol=1.e-12)
    model = bench.spin_only(.5)
    a = aniso.Center(model, 2, [0., 0., 0.])
    b = aniso.Center(model, 2, [2., 3., -6.])
    # Dilute lattice reduces to the POLY pair, including the bohr conversion.
    isolated = dl.DipolarLattice.from_centers(bench.tetragonal(5000., 5000.), [a, b])
    assert_allclose(isolated.couplings_cm()[0, 1], aniso._dipolar_tensor(a, b),
                    atol=2.e-15, rtol=1.e-11)


def test_degenerate_and_complex_mode_projectors():
    cell = bench.tetragonal(4., 4.)
    site = bench.spin_only(.5)
    s = dl.DipolarLattice(cell, [[0., 0., 0.]], models=[site])
    a = s.instability(.1, [.5, 0., 0.])
    assert_allclose(a.projector, np.diag([0., 1., 1.]), atol=1.e-12)
    c = s.instability(.1, [.5, .5, 0.])
    assert_allclose(c.projector, np.diag([0., 0., 1.]), atol=1.e-12)
    assert c.largest_eigenvalue > a.largest_eigenvalue
    crystal = dl.DipolarLattice(aniso.CrystalCell(PARAMS), SITES, models=[site]*3)
    modes = crystal.instability(.3, Q)
    p = modes.projector
    assert_allclose(p @ p, p, atol=1.e-13)
    assert_allclose(crystal.instability(.3, -Q).projector, p.conj(), atol=1.e-13)
    # Spin 1/2, g=2 gives unit moment variance in every direction.
    assert_allclose(-_matrix(crystal.couplings_cm(Q)) @ p,
                    modes.largest_eigenvalue*aniso.KB_CM*.3*p, atol=1.e-12)


def test_cas_amidogen_moments_and_nonlinear_response():
    s = bench.radical()
    assert len(s.models) == 2
    feedback = s.instability(.05, Q)
    assert feedback.largest_eigenvalue > .1
    w = s.weiss()
    assert w.operator == 'moment'
    assert_allclose(s.instability(.05).projector, w.instability(.05).projector, atol=1.e-10)
    b = np.array([.001, -.002, .005])
    state = w.stationary(.5, b)
    effective = b+s.uniform(state.local_moment_mu_b).field_t
    for m, field, obs in zip(s.models, effective, state.local_moment_mu_b, strict=True):
        ham = np.diag(m.energies_cm)+aniso.MUB_CM*np.einsum('a,aij->ij', field, m.moment)
        values, vecs = np.linalg.eigh(ham)
        weights = np.exp(-values/(aniso.KB_CM*.5))
        rho = (vecs*(weights/weights.sum())) @ vecs.conj().T
        assert_allclose(obs, -np.einsum('aij,ji->a', m.moment, rho).real, atol=1.e-11)
    eps = 1.e-6
    numeric = np.stack([(w.stationary(.5, b+h).moment_mu_b-w.stationary(.5, b-h).moment_mu_b)
                        /(2*eps) for h in eps*np.eye(3)], axis=1)
    assert_allclose(state.susceptibility_cm3_mol, numeric*aniso.MOLAR, atol=1.e-9)


def test_input_boundaries():
    cell = aniso.CrystalCell(PARAMS)
    for shape in [-1., [0., 0., 0.], [1., .2, -.2], np.eye(3), 'unknown']:
        with pytest.raises(ValueError):
            dl.DipolarLattice(cell, SITES, demagnetization=shape)
    for opts in [dict(eta_inv_angstrom=0.), dict(cutoff=-1.), dict(max_points=50),
                 dict(models=[]), dict(models=[1, 2, 3])]:
        with pytest.raises(ValueError):
            dl.DipolarLattice(cell, SITES, **opts)
    for pos in [[], [SITES[0], SITES[0]+1.], [.1, .2], [[0., 1., np.nan]]]:
        with pytest.raises(ValueError):
            dl.DipolarLattice(cell, pos)
    s = dl.DipolarLattice(cell, SITES)
    with pytest.raises(ValueError, match='local models'):
        s.weiss()
    with pytest.raises(ValueError, match='reciprocal'):
        s.tensor([0., 1.])
    with pytest.raises(ValueError, match='moment'):
        s.uniform([0., 0., 1.])
    with pytest.raises(ValueError, match='wavevector'):
        s.tensor([1.e-200, 0., 0.])
    site = bench.spin_only(1.)
    one = dl.DipolarLattice(cell, [[0., 0., 0.]], models=[site])
    assert one.uniform([0., 0., 1.]).energy_cm == one.uniform([[0., 0., 1.]]).energy_cm
    w = aw.Weiss.from_pairs([site], [(0, 0, -one.couplings_cm()[0, 0])], operator='moment')
    assert_allclose(w.instability(.1).largest_eigenvalue, one.instability(.1).largest_eigenvalue)
    with pytest.raises(ValueError, match='degenerate'):
        dl.DipolarLattice.from_centers(cell, [aniso.Center(site, 2, np.zeros(3))])
    with pytest.raises(ValueError, match='spin or moment'):
        aw.Weiss(site, 1., operator='orbital')
