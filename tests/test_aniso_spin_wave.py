"""Spin-wave spectra, polarized intensities and phase/gauge checks."""
from functools import reduce

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.spatial.transform import Rotation

from benchmarks import aniso_spin_wave as bench
from benchmarks.aniso_dipolar_lattice import spin_only, tetragonal
from benchmarks.aniso_eseem import amidogen
from electrolites import aniso, aniso_dipolar_lattice as dl, aniso_ins as ins
from electrolites.aniso_spin_wave import SpinWave

X, Y, Z = np.eye(3)
Q = np.array([.37, -.14, 1.23])
FIELD = np.array([.2, -.35, .71])
AF = np.array([Z, -Z])


def single(m=None):
    return dl.DipolarLattice(tetragonal(4., 4.), [[0., 0., 0.]],
                             models=[spin_only(.5) if m is None else m])


def check_bosons(sw, q):
    spec = sw.modes(q)
    h = sw.harmonic_cm(q)
    assert_allclose(h, h.conj().T, atol=1.e-12)
    h1 = sw.harmonic_cm(-np.asarray(q))
    n = len(h)//2
    assert_allclose(h, np.roll(h1.conj(), (n, n), axis=(0, 1)), atol=1.e-12)
    v = spec.vectors
    eta = np.diag(np.repeat([1, -1], n))
    assert_allclose(eta @ h @ v, v*spec.energies_cm, atol=2.e-10)
    assert_allclose(v.conj().T @ eta @ v, np.eye(v.shape[1]), atol=2.e-10)
    return spec


def test_simple_cubic_ferromagnet_and_neutron_selection():
    j, b, g, s = .34, .82, 2.2, .5
    sw = SpinWave(single(spin_only(s, g)), [(0, 0, r, j) for r in (X, Y, Z)],
                  field_t=b*Z, order=[Z], order_by='moment')
    assert_allclose(sw.moment_mu_b, [g*s*Z])
    assert_allclose(sw.product_energy_cm, -3*j*s*s-g*s*b*aniso.MUB_CM)
    for q in [Z, .41*Z, .41*X, Q]:
        w = g*b*aniso.MUB_CM+2*j*s*np.sum(1-np.cos(2*np.pi*q))
        assert_allclose(check_bosons(sw, q).energies_cm, [w])
        lines = sw.neutron(q)
        proj = q[2]/np.linalg.norm(q)
        assert_allclose(lines.intensity_mu_b2, g*g*s*(1+proj**2)/2)
        assert_allclose(lines.chiral_mu_b2, [g*g*s*proj*q/np.linalg.norm(q)], atol=1.e-14)
    assert_allclose(sw.neutron(Z).polarized(Z), 2*g*g*s)
    assert_allclose(sw.neutron(Z).polarized(-Z), 0., atol=1.e-14)
    assert_allclose(sw.neutron(X).polarized(Z), g*g*s/2)
    assert_allclose(sw.neutron(X, form_factors=.4).intensity_mu_b2, .4**2*g*g*s/2)


def test_antiferromagnetic_chain_and_goldstone():
    j = 1.329
    lat = dl.DipolarLattice(tetragonal(8., 5.), [[0., 0., 0.], .5*X], models=[spin_only(.5)]*2)
    sw = SpinWave(lat, [(0, 1, 0*X, -j), (0, 1, -X, -j)], order=AF)
    assert_allclose(sw.product_energy_cm, -.5*j)
    assert check_bosons(sw, X).zero_count == 2
    with pytest.raises(ValueError, match='zero or unresolved'):
        sw.neutron(X)
    for x in [-.17, .31, .5, 1.31]:
        expected = j*abs(np.sin(x*np.pi))
        spec = check_bosons(sw, x*X)
        assert_allclose(spec.energies_cm, [expected]*2)
        lines = sw.neutron(x*X)
        assert_allclose(lines.multiplicity, [2])
        # Two spins, g=2 and one transverse spin component visible.
        assert_allclose(lines.intensity_mu_b2, 2*abs(np.tan(x*np.pi/2)))
        assert_allclose(lines.chiral_mu_b2, 0., atol=1.e-13)
    ferro = SpinWave(single(), [(0, 0, X, j)], order=[Z])
    assert check_bosons(ferro, Z).zero_count == 1


def test_nonreciprocal_bond_vs_five_spin_ring_and_detailed_balance():
    # Compare with an exact finite periodic spin-1/2 Hamiltonian, projecting
    # the momentum eigenstates generated from its fully polarized vacuum.
    j, d, b, n = .81, .23, .9, 5
    tensor = np.array([[j, d, 0.], [-d, j, 0.], [0., 0., j]])
    sw = SpinWave(single(), [(0, 0, X, tensor)], field_t=b*Z)
    s = aniso._spin(.5)
    operators = np.array([[reduce(np.kron, [v if i == k else np.eye(2)
                                             for k in range(n)]) for v in s] for i in range(n)])
    h = 2*b*aniso.MUB_CM*operators[:, 2].sum(axis=0)
    for site in range(n):
        h -= np.einsum('ab,aij,bjk->ik', tensor, operators[site], operators[(site+1) % n])
    levels, u = np.linalg.eigh(h)
    transitions = operators[:, 0] @ u[:, 0]
    t = 1.3
    for x in [1/n, 2/n]:
        lines = sw.neutron(x*X, t)
        assert abs(lines.transfer_cm.sum()) > .05
        for sign in [-1, 1]:
            psi = np.exp(2j*np.pi*sign*x*np.arange(n)) @ transitions
            psi /= np.linalg.norm(psi)
            e = sw.modes(sign*x*X).energies_cm[0]
            assert_allclose(h @ psi, (levels[0]+e)*psi, atol=1.e-13)
        opposite = sw.neutron(-x*X, t)
        assert_allclose(lines.transfer_cm, -opposite.transfer_cm[::-1])
        ratio = np.exp(lines.transfer_cm[0]/(aniso.KB_CM*t))
        assert_allclose(lines.tensor_mu_b2[0], ratio*opposite.tensor_mu_b2[1].T, atol=1.e-14)


def test_mnf2_dispersion_and_polarized_splitting():
    sw = bench.mnf2()
    assert len(sw.bonds) == 36
    assert_allclose(sw.moment_mu_b, -5*AF, atol=1.e-13)
    q = [.5, .5, 1.]
    spec = check_bosons(sw, q)
    assert len(spec.energies_cm) == 10
    lines = sw.neutron(q, form_factors=bench.manganese)
    es = lines.transfer_mev[lines.intensity_mu_b2 > 1.e-8]
    assert_allclose(es, [6.19035817, 6.36977723], atol=1.e-7)
    # Measured at SNS HYSPEC. Faure et al., arXiv:2509.07087, p. 7.
    assert abs(1000*(es[1]-es[0])-178.) < 3.
    assert_allclose(lines.chiral_mu_b2, 0., atol=1.e-10)
    assert_allclose(sw.modes(Z).energies_mev[:2], 1.07017444, atol=1.e-7)
    strong = sw.neutron(Z, form_factors=bench.manganese)
    weak = sw.neutron(X+Y, form_factors=bench.manganese)
    assert strong.intensity_mu_b2.sum() > 200*weak.intensity_mu_b2.sum()
    assert strong.multiplicity[0] == 2
    no_dipole = bench.mnf2(dipolar=False)
    assert no_dipole.modes(Z).zero_count == 2
    assert_allclose(no_dipole.modes(q).energies_mev[:2], [6.18, 6.18])
    assert_allclose(np.diff(no_dipole.modes([.25, .25, 1.]).energies_mev[:2]), .04)


def test_mnf2_domain_and_seventh_neighbor_contrast():
    j = bench.J_MEV
    q = [.35, .35, 1.]
    mono = bench.mnf2().neutron(q)
    axis = mono.q_inv_angstrom/np.linalg.norm(mono.q_inv_angstrom)
    contrast = (mono.chiral_mu_b2[:2] @ axis)/mono.intensity_mu_b2[:2]
    assert_allclose(contrast, [.17393037, -.15673766], atol=1.e-7)
    # Reversing the domain or interchanging the two diagonals reverses chirality.
    for alt in [bench.mnf2(domain=-1), bench.mnf2(parameters=(*j[:6], j[7], j[6]))]:
        rev = alt.neutron(q)
        assert_allclose(mono.transfer_mev, rev.transfer_mev, atol=1.e-11)
        assert_allclose(mono.intensity_mu_b2, rev.intensity_mu_b2, atol=1.e-10)
        assert_allclose(mono.chiral_mu_b2, -rev.chiral_mu_b2, atol=1.e-10)
    sym = bench.mnf2(parameters=(*j[:6], -.004, -.004))
    assert_allclose(sym.neutron(q).chiral_mu_b2, 0., atol=1.e-10)
    assert np.diff(sym.modes(q).energies_mev[:2])[0] > .15


def finite_comparison(sw, cluster, factors):
    """Check loss, transverse intensity and both incident polarization channels."""
    p = FIELD/np.linalg.norm(FIELD)
    for q in [Q, -Q]:
        ww = sw.neutron(q, form_factors=factors)
        ex = cluster.crystal(ww.q_inv_angstrom, 0., factors=factors, polarization=p)
        k = ex.intensity_mu_b2[0] > 1.e-14
        bright = ww.intensity_mu_b2 > 1.e-14
        assert k.sum() > 0
        assert_allclose(ww.transfer_mev[bright], ex.transfer_mev[k], atol=1.e-10)
        assert_allclose(ww.intensity_mu_b2[bright], ex.intensity_mu_b2[0, k], atol=1.e-10)
        for sign, flip in [(1, ex.plus_minus_mu_b2), (-1, ex.minus_plus_mu_b2)]:
            assert_allclose(ww.polarized(sign*p)[bright], (flip+ex.nonflip_mu_b2)[0, k], atol=1.e-10)


def test_asymmetric_bond_phase_and_custom_exchange_from_centers():
    cell = aniso.CrystalCell([7., 6., 8., 74., 73., 77.])
    m = spin_only(.5)
    c1 = aniso.Center(m, 2, [1., 2., .35], exchange=1.4*m.spin)
    c2 = aniso.Center(spin_only(.5, 2.47), 2, [2.33, -1.5, 1.8])
    j = np.array([[.4, -.12, 0.], [.12, .4, 0.], [0., 0., .5]])
    sw = SpinWave.from_centers(cell, [c1, c2], [(0, 1, 0*Z, j)], field_t=Z)
    ex = ins.Scattering.from_centers([c1, c2], [(0, 1, j)], field=Z)
    finite_comparison(sw, ex, [.65, .82])
    reverse = SpinWave.from_centers(cell, [c1, c2], [(1, 0, 0*Z, j.T)], field_t=Z)
    assert_allclose(sw.neutron(Q).tensor_mu_b2, reverse.neutron(Q).tensor_mu_b2)


def test_wavefunction_nh2_all_local_excitations_and_periodic_projection():
    model = aniso.SpinOrbitModel.from_qdpt(amidogen())
    sw = SpinWave(single(model), field_t=FIELD)
    assert len(sw.modes(Q).energies_cm) == len(model.energies_cm)-1 == 9
    finite_comparison(sw, ins.Scattering.from_model(model, field=FIELD), .8)
    projected = bench.molecular()
    lines = projected.neutron([1./3, .5, 0.])
    assert_allclose(lines.transfer_cm, [.57540264, .58624788], atol=2.e-6)
    assert_allclose(lines.intensity_mu_b2, [.03306369, 2.2082265], atol=2.e-5)


def test_canted_antiferromagnet():
    # One classical AFM bond per site in a transverse field. Its two spins
    # have the same projection along x and opposite projections along z.
    j, b = 1.74, .52
    lat = dl.DipolarLattice(tetragonal(8., 5.), [[0., 0., 0.], .5*X], models=[spin_only(.5)]*2)
    sw = SpinWave(lat, [(0, 1, 0*X, -j)], order=AF, field_t=b*X)
    c = 2*aniso.MUB_CM*b/j
    expected = .5*(np.sqrt(1.-c*c)*AF-c*X)
    assert_allclose(sw.exchange_mean, expected, atol=2.e-11)
    assert_allclose(sw.product_energy_cm, -j*(1.+2*c*c)/4, atol=1.e-11)
    spec = check_bosons(sw, Q)
    assert spec.zero_count == 1
    assert_allclose(spec.energies_cm, [2*aniso.MUB_CM*b])


def test_gauge_origin_and_active_rotation_including_dipolar():
    pars = [8., 6., 7., 68., 85., 62.]
    sites = np.array([[.24, -.33, .72], [.61, .35, .5]])
    bonds = [(0, 1, Z, np.array([[.06, -.025, .01], [.02, .03, 0.], [-.03, .02, .03]])),
             (1, 1, X, np.diag([.03, .05, .07]))]

    def changed(r, shifts, q=Q):
        cell = aniso.CrystalCell(pars, rotation=r)
        models = [spin_only(.5, g).rotated(r) for g in (2., 2.34)]
        lat = dl.DipolarLattice(cell, sites+shifts, models=models)
        edges = [(i, j, n+shifts[i]-shifts[j], r @ val @ r.T) for i, j, n, val in bonds]
        sw = SpinWave(lat, edges, dipolar=True, field_t=r @ FIELD)
        check_bosons(sw, Q)
        return sw.neutron(q, 1.7)

    lines = changed(np.eye(3), np.zeros((2, 3)))
    shifts = np.array([[2, -3, 1], [-1, 1, 0]])+[.35, -.29, .1]
    for r in [np.eye(3), Rotation.from_rotvec([.21, .72, -.23]).as_matrix()]:
        other = changed(r, shifts)
        assert_allclose(other.transfer_cm, lines.transfer_cm, atol=1.e-12)
        assert_allclose(other.q_inv_angstrom, r @ lines.q_inv_angstrom, atol=1.e-12)
        assert_allclose(other.tensor_mu_b2, r @ lines.tensor_mu_b2 @ r.T, atol=1.e-11)
        assert_allclose(other.chiral_mu_b2, lines.chiral_mu_b2 @ r.T, atol=1.e-11)
    # Tensor detailed balance uses -Q, transposition and the Bose ratio.
    # Reversal of Q alone need not preserve either line energy or intensity.
    weights = np.exp(-lines.transfer_cm[2:]/(aniso.KB_CM*1.7))
    alt = changed(np.eye(3), np.zeros((2, 3)), -Q)
    assert_allclose(alt.transfer_cm, -lines.transfer_cm[::-1])
    assert_allclose(alt.tensor_mu_b2[1::-1], lines.tensor_mu_b2[2:].transpose(0, 2, 1)
                    * weights[:, None, None], atol=1.e-12)


def test_gaps_instabilities_and_validation():
    with pytest.raises(ValueError, match='unresolved local'):
        SpinWave(single())
    with pytest.raises(RuntimeError, match='iteration'):
        SpinWave(single(), field_t=Z, max_cycle=1)
    # A self-consistent solution can be a saddle at another momentum.
    sw = SpinWave(single(), [(0, 0, X, -1.)], field_t=1.5*Z, order=[-Z])
    assert sw.modes(Z).energies_cm[0] > 0.
    with pytest.raises(ValueError, match='unstable reference'):
        sw.modes(.5*X)
    for bonds in [[(0, 0, .5*X, .1)], [(1, 0, X, .1)], [(0, 0, 0*X, .1)],
                  [(0, 0, X, .1), (0, 0, -X, .1)], [(0, 0, X, .1j)]]:
        with pytest.raises(ValueError):
            SpinWave(single(), bonds, field_t=Z)
    for bad in [dict(order=[0*Z]), dict(order=[1.]), dict(order_by='abc'), dict(mixing=1.1),
                dict(tolerance=-1.), dict(max_cycle=False), dict(exchange_operators=[]),
                dict(threshold_cm=0.), dict(field_t=1.), dict(dipolar='yes')]:
        with pytest.raises(ValueError):
            SpinWave(single(), **bad)
    with pytest.raises(ValueError, match='at least two'):
        SpinWave(single(spin_only(0.)))
    sw = SpinWave(single(), field_t=Z)
    for q in [Z*0, [1., 2.], [0., 0., np.nan]]:
        with pytest.raises(ValueError):
            sw.neutron(q)
    with pytest.raises(ValueError):
        sw.neutron(Z).polarized(2*Z)
    with pytest.raises(ValueError):
        sw.neutron(Z, temperature=-1.)


def test_singlet_ground_state_doublet_excitation_and_softening():
    # S=1 with D Sz^2. The two Cartesian oscillators are degenerate and
    # independent. Each has kinetic coefficient D and potential D-4J cos k.
    s = aniso._spin(1.)
    d, j = 1.17, .24
    m = aniso.SpinOrbitModel.from_hamiltonian(d*s[2] @ s[2], s, (2.-aniso.GE)*s)
    a = np.eye(3, dtype=complex)
    a[1:, 1:] = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2)
    equiv = aniso.SpinOrbitModel(m.energies_cm, a.conj().T @ m.spin @ a,
                                a.conj().T @ m.orbital @ a)
    for model in (m, equiv):
        sw = SpinWave(single(model), [(0, 0, X, j)])
        assert_allclose(sw.moment_mu_b, 0., atol=1.e-14)
        for x in (.1, .3, 1.):
            w = np.sqrt(d*(d-4*j*np.cos(2*np.pi*x)))
            lines = sw.neutron(x*X)
            assert_allclose(lines.transfer_cm, [w])
            assert_allclose(lines.multiplicity, [2])
            assert_allclose(lines.tensor_mu_b2, [4*d/w*np.outer(Y, Y)], atol=1.e-12)
    critical = SpinWave(single(m), [(0, 0, X, d/4.)])
    assert critical.modes(Z).zero_count == 2
    unstable = SpinWave(single(m), [(0, 0, X, d/4.+.001)])
    with pytest.raises(ValueError, match='unstable'):
        unstable.modes(Z)
