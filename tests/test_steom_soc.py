"""Spin-orbit coupling of STEOM-CCSD states against determinants and exact limits."""
import numpy as np
import pytest
from pyscf import gto
from test_steom import WATER, ccsd, fock_space  # noqa: F401

from electrolites import somf, steom, steom_soc


@pytest.fixture(scope='module')
def water():
    m = steom.prepare(ccsd(WATER, '6-31g', frozen=1), active=(3, 2))
    return m, m.solve(3), m.solve(3, triplet=True)


@pytest.mark.parametrize('method', ['steom', 'ih-fsmr'])
def test_against_determinants(fock_space, method):  # noqa: F811
    """Every SOC and dipole element from second-quantized operators in the Fock space."""
    c, a, _, ref = fock_space
    no, nv = c.t1.shape
    m = steom.prepare(c, active=(1, 1), min_singles=0)
    s, t = m.solve(3, method=method), m.solve(3, triplet=True, method=method)
    o = steom_soc.mix(m, s, t, scale=50.)
    mol, mo = c.mol, c.mo_coeff
    z = 50 * np.einsum('pi,xpq,qj->xij', mo, somf.somf_integrals(mol, c._scf.make_rdm1()), mo)
    r = np.einsum('pi,xpq,qj->xij', mo, mol.intor('int1e_r'), mo)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2

    def one(f):         # sum f[p s, q t] a+_ps a_qt
        return sum(f[p, q] * (a[p].T @ a[q]) for p, q in np.argwhere(abs(f) > 1e-14))

    hso = one(sum(np.kron(1j * z[k], pauli[k]) for k in range(3)))
    dip = [one(-np.kron(x, np.eye(2))) for x in r]
    assert np.allclose(hso, hso.conj().T, atol=1e-12)

    def excite(v, spins):
        return sum(v[i, b] * w * (a[2*(no+b)+x].T @ a[2*i+y] @ ref)
                   for i in range(no) for b in range(nv) for x, y, w in spins)

    h = 2**-.5
    states = [ref] + [excite(v, ((0, 0, h), (1, 1, h))) for v in s.vectors]
    for v in t.vectors:         # M = 1, 0, -1
        states += [excite(v, x) for x in (((0, 1, 1.),), ((1, 1, h), (0, 0, -h)), ((1, 0, -1.),))]
    b = np.array(states).T
    assert np.max(abs(b.T @ hso @ b - o.soc)) < 1e-10
    ovlp = b.T @ b
    for d, mu in zip(dip, o.vectors @ o.dipoles @ o.vectors.conj().T):
        # right vectors overlap slightly: remove the reference moment consistently
        want = b.T @ d @ b - (ref @ d @ ref) * ovlp
        assert np.max(abs(want - mu)) < 1e-10
    w = np.linalg.eigvalsh(np.diag(o.spin_free) + b.T @ hso @ b)
    assert np.allclose(w, o.energies, atol=1e-10, rtol=0)


def test_neon_intermediate_coupling():
    """2p -> 3s of Ne: one constant A describes all levels of 1P and 3P."""
    basis = gto.basis.load('6-31g', 'Ne') + [[0, [.04, 1]]]       # adds 3s
    m = steom.prepare(ccsd('Ne 0 0 0', {'Ne': basis}, frozen=1), active=(3, 1))
    s, t = m.solve(3), m.solve(3, triplet=True)
    assert np.ptp(s.energies) < 1e-9 and np.ptp(t.energies) < 1e-9
    o = steom_soc.mix(m, s, t)
    e = o.energies - o.energies[0]
    es, et = s.energies[0], t.energies[0]
    groups = np.split(e, np.flatnonzero(np.diff(e) > 1e-8) + 1)
    assert sorted(len(g) for g in groups) == [1, 1, 3, 3, 5]
    a = next(g for g in groups if len(g) == 5)[0] - et
    one = np.sort([g[0] for g in groups if len(g) == 3])
    zero = [g[0] for g in groups if len(g) == 1][1]
    # 2p^5: inverted multiplet, A < 0, |A| = zeta/2
    assert a < 0 and abs(zero - (et - 2*a)) < 1e-9
    assert np.allclose(one, np.linalg.eigvalsh([[et - a, 2**.5*a], [2**.5*a, es]]), atol=1e-9)
    c = m._cc
    z = somf.somf_integrals(c.mol, c._scf.make_rdm1())
    p = np.einsum('pi,xpq,qj->xij', c.mo_coeff[:, 2:5], z, c.mo_coeff[:, 2:5])
    # 2s -> np of the same symmetry has a weight of 2e-4 and changes A slightly
    assert abs(np.sqrt((p**2).sum() / 6) / 2 / -a - 1) < 1e-3


def test_limits_and_invariance(water):
    m, s, t = water
    o = steom_soc.mix(m, s, t)
    assert abs(o.hamiltonian - o.hamiltonian.conj().T).max() < 1e-14
    zero = steom_soc.mix(m, s, t, scale=0.)
    assert np.allclose(np.sort(zero.spin_free), zero.energies, atol=1e-13)
    f = steom.oscillator_strengths(m._cc, s)
    pick = [np.argmin(abs(zero.energies[1:] - e)) for e in s.energies]
    assert np.allclose(zero.oscillator_strengths[pick], f, atol=1e-10)
    # Second-order stabilization of the ground state. The mean over both signs of
    # the operator removes the third order, the rest falls with the square of the scale.
    want = -np.sum(abs(o.soc[0, 1:])**2 / o.spin_free[1:])
    rest = []
    for k in (2., 4.):
        x = [steom_soc.mix(m, s, t, scale=f).energies[0] for f in (k, -k)]
        rest.append(np.mean(x) / k**2 / want - 1)
    assert abs(rest[0]) < 1e-4 and abs(rest[1] / rest[0] - 4) < .1
    u = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    u *= np.sign(np.linalg.det(u))
    xyz = gto.M(atom=WATER, verbose=0).atom_coords() @ u.T + [1., -2., .5]
    c = ccsd([(a, x) for a, x in zip('OHH', xyz)], '6-31g', frozen=1, unit='B')
    q = steom_soc.run(steom.prepare(c, active=(3, 2)), 3)
    assert np.allclose(q.energies, o.energies, atol=1e-8)
    assert np.allclose(q.oscillator_strengths, o.oscillator_strengths, atol=1e-7)


def test_input_checks(water):
    m, s, t = water
    with pytest.raises(ValueError):
        steom_soc.mix(m, t, s)
    with pytest.raises(ValueError):
        steom_soc.mix(m, s, m.solve(2, triplet=True, method='ih-fsmr'))
    for kw in (dict(method='x'), dict(origin=(0, 0)), dict(scale=np.nan)):
        with pytest.raises(ValueError):
            steom_soc.mix(m, s, t, **kw)
