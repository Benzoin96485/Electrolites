"""Spin-phonon projection, independent determinants and molecular derivatives."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.magrelax import molecule
from electrolites import aniso, magrelax as mr, qdpt

CM = nist.HARTREE2WAVENUMBER
B = np.array([.123, .056, .31])


def test_diatomic_zero_point_cartesian():
    axis = np.array([1., 2., -1.]) / np.sqrt(6)
    m = gto.M(atom=[("H", -axis), ("H", axis)], basis="sto-3g", unit="Bohr", verbose=0)
    grad = np.stack([-axis, axis])
    h = .42 * np.outer(grad, grad)
    mass = np.array([1.006, 2.014])
    nu, z = mr.displacements(m, h, mass=mass)
    mu = mass.prod()/mass.sum()*nist.AMU2AU
    w = np.sqrt(.42 / mu)
    assert_allclose(nu, [w*CM], rtol=1e-13)
    assert_allclose(np.einsum("i,aij->aj", mass, z), 0., atol=2e-16)
    amp = 1/np.sqrt(2*mu*w)
    assert_allclose(abs(np.vdot(grad, z)), amp, rtol=2e-13)
    el = aniso.SpinOrbitModel(np.array([0., 26.]), aniso._spin(.5), np.zeros((3, 2, 2)))
    op = np.array([[1., 1j], [-1j, -1.]])
    dh = grad[:, :, None, None] * op
    dm = grad[:, :, None, None, None] * el.moment
    model = mr.SpinPhononModel.from_cartesian(el, m, h, dh, moment_derivative=dm, mass=mass)
    assert_allclose(model.frequency_cm, nu)
    assert_allclose(model.coupling_cm[0], CM * op * np.vdot(grad, z))
    assert_allclose(model.moment_derivative[0], el.moment * np.vdot(grad, z))
    with pytest.raises(ValueError, match="positive vibrational"):
        mr.displacements(m, -h)


def _all_determinants(a, b):
    # Use the complete alpha x beta expansions for every M, including
    # the inactive rows and columns in every determinant explicitly.
    k, n = a.core.shape[1], a.active.shape[1]
    cross = gto.intor_cross("int1e_ovlp", a.mol, b.mol)
    m = np.hstack((a.core, a.active)).T @ cross @ np.hstack((b.core, b.active))

    def minors(count):
        strings = [tuple(range(k)) + tail for tail in combinations(range(k, k+n), count)]
        # Two active orbitals here, so lexicographic = FCI address order.
        return np.array([[np.linalg.det(m[np.ix_(row, col)]) for col in strings]
                         for row in strings])

    def vectors(q):
        return [x for st in q.states for x in st.components]

    block = np.zeros((len(a.labels), len(b.labels)), complex)
    for i, (ma, ca, (na, nb)) in enumerate(vectors(a)):
        for j, (mb, cb, _) in enumerate(vectors(b)):
            if ma == mb:
                block[i, j] = np.vdot(ca, minors(na) @ cb @ minors(nb).T)
    return a.vectors.conj().T @ block @ b.vectors


def test_exact_overlap_rotations_and_rejections():
    m = gto.M(atom="H 0 0 .1; H 0 0 1; H .85 .2 -.3; H .9 -.2 .91",
              verbose=0, basis="sto-3g")

    def solve(mol):
        mf = scf.RHF(mol).run(conv_tol=1e-13)
        return qdpt.casci(mf, 2, 2, {1: 1, 0: 3})

    a = solve(m)
    xyz = m.atom_coords()
    xyz[1, 0] -= .014
    b = solve(m.set_geom_(xyz, unit="Bohr", inplace=False))
    ov = mr.wavefunction_overlap(a, b)
    assert_allclose(ov, _all_determinants(a, b), atol=3e-14)
    assert_allclose(ov, mr.wavefunction_overlap(b, a).conj().T, atol=3e-14)
    assert_allclose(mr.wavefunction_overlap(a, a), np.eye(6), atol=2e-13)
    p = mr.project_qdpt(a, b)
    assert p.singular_values[-1] > .999
    assert_allclose(p.rotation.conj().T @ p.rotation, np.eye(6), atol=5e-15)
    phases = np.exp(1j*np.arange(6))
    q = mr.project_qdpt(a, replace(b, vectors=b.vectors * phases))
    assert_allclose(q.hamiltonian_cm, p.hamiltonian_cm, atol=1e-9)
    assert_allclose(q.moment, p.moment, atol=1e-14)
    with pytest.raises(ValueError, match="lost spin-orbit"):
        mr.project_qdpt(a, b, minimum_overlap=.999999999)
    with pytest.raises(ValueError, match="core overlap"):
        mr.wavefunction_overlap(a, replace(a, core=a.active[:, :1]))
    with pytest.raises(ValueError, match="orbital"):
        mr.wavefunction_overlap(a, replace(b, core=None))
    with pytest.raises(ValueError, match="different dimensions"):
        mr.wavefunction_overlap(a, replace(b, active=b.active[:, :1]))


def test_o2_zeeman_derivative_and_gauge():
    ref, h, solve = molecule("O2")
    results = []

    def callback(m):
        trial = solve(m)
        # Independent finite-field levels, before any transport.
        mu = trial.zeeman()[:, :3, :3]
        hb = np.diag(trial.levels_cm[:3]) + aniso.MUB_CM*np.einsum("a,aij->ij", B, mu)
        w = np.linalg.eigvalsh(hb)
        results.append(w - w.mean())
        return trial

    out = mr.qdpt_derivatives(ref, h, callback, levels=3, step=.02, extrapolate=True)
    m = out.model
    assert out.overlaps.shape == (1, 4, 3) and out.overlaps.min() > .9999
    assert_allclose(out.samples, [.02, -.02, .04, -.04])
    deriv = ((results[0] - results[1])*8 - results[2] + results[3]) / (.02*12)
    h0 = np.diag(m.energies_cm) + aniso.MUB_CM*np.einsum("a,aij->ij", B, m.moment)
    v = m.coupling_cm[0] + aniso.MUB_CM*np.einsum("a,aij->ij", B, m.moment_derivative[0])
    u = np.linalg.eigh(h0)[1]
    hf = np.diag(u.conj().T @ v @ u).real
    assert_allclose(hf-hf.mean(), deriv, atol=2e-8)
    r = m.rates(20., field=B)
    assert_allclose(r.gap_rate, 134.056, rtol=5e-5)
    assert r.channels().fraction(minimum=10.) == pytest.approx(1.)
    assert r.magnetic_correlation().integral_time < r.gap_time
    # A rotation in the degenerate block must cancel in the transport.
    angle = .43
    rot = np.eye(3, dtype=complex)
    rot[1:, 1:] = [[np.cos(angle), 1j*np.sin(angle)], [1j*np.sin(angle), np.cos(angle)]]
    vec = ref.vectors.copy()
    vec[:, :3] = vec[:, :3] @ rot
    p = mr.project_qdpt(ref, replace(ref, vectors=vec), levels=3)
    assert_allclose(p.moment, ref.zeeman()[:, :3, :3], atol=4e-13)
    with pytest.raises(ValueError, match="degenerate"):
        mr.project_qdpt(ref, ref, levels=2)
    with pytest.raises(ValueError, match="geometries"):
        mr.qdpt_derivatives(ref, h, lambda mol: ref, levels=3)
    with pytest.raises(ValueError, match="mode indices"):
        mr.qdpt_derivatives(ref, h, solve, levels=3, modes=[0, 0])


def test_nh2_kramers_doublet():
    ref, h, solve = molecule("NH2")
    out = mr.qdpt_derivatives(ref, h, solve, levels=2, modes=[1, 0])
    m = out.model
    assert out.overlaps.min() > .99999
    assert m.frequency_cm[0] > m.frequency_cm[1]
    assert_allclose(m.energies_cm, 0., atol=1e-14)
    assert_allclose(m.coupling_cm, 0., atol=1e-14)
    assert np.linalg.norm(m.moment_derivative) > 1.e-4
    assert m.rates(20.).gap_rate == 0
    r = m.rates(20., field=B)
    assert r.gap_rate > 1.e-3
    assert_allclose(r.gap_rate, m.rates(20., field=-B).gap_rate, rtol=1e-9)
    assert_allclose(r.magnetic_correlation().integral_time, r.gap_time)
