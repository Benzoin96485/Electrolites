"""Kramers-doublet g and hyperfine matrices and field levels of DCD-CAS(2)
states against an explicit second-quantized Fock space."""
from dataclasses import replace

import numpy as np
import pytest
from pyscf import dft, fci, gto, mcscf, scf
from pyscf.data import nist
from pyscf.fci import cistring

from electrolites import aniso, somf
from electrolites.dcdcas import dcdcas2
from electrolites.kramers import _decompose, hyperfine_integrals, kramers_tensors

GE = nist.G_ELECTRON
UNIT = (nist.ALPHA**2 * .5 * nist.E_MASS / nist.PROTON_MASS
        * nist.HARTREE2J / nist.PLANCK * 1e-6)
SCALE = 400.                                     # enlarged SOC mixes S = 1/2 and 3/2


@pytest.fixture(scope='module')
def radical():
    mol = gto.M(atom='N 0 0 0.1; H 0.1 1.6 -0.9; H 0 -1.4 -1.0', unit='B', spin=1,
                basis='6-31g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    mc = mcscf.CASCI(mf, 3, 3)
    mc.kernel(mf.mo_coeff)
    res = dcdcas2(mc, [.5, 1.5], dm_active=mc.fcisolver.make_rdm1(mc.ci, 3, (2, 1)))
    act = res.mo_coeff[:, res.ncore:res.ncore + 3]
    z = SCALE * act.T @ somf.somf_integrals(mol, res.density) @ act
    return res, act, z, res.spin_orbit(z)


class Fock:
    """Jordan-Wigner operators, alpha orbitals first."""

    def __init__(self, n):
        self.n = n
        lower, sign = np.array([[0., 1], [0, 0]]), np.diag([1., -1])
        self.a = []
        for k in range(2 * n):
            m = np.eye(1)
            for j in range(2 * n):
                m = np.kron(m, sign if j < k else lower if j == k else np.eye(2))
            self.a.append(m)
        self.vacuum = np.eye(4**n)[0]

    def one(self, h):
        """sum h[s, p, t, q] a^+_ps a_qt with alpha = 0 and beta = 1."""
        n, a = self.n, self.a
        h = np.asarray(h).reshape(2 * n, 2 * n)
        return sum(h[i, j] * a[i].T @ a[j] for i in range(2*n) for j in range(2*n))

    def spin(self, v):
        """sum_k V[k, p, q] s^k_pq."""
        s = .5 * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
        return self.one(np.einsum('kpq,kst->sptq', v, s))

    def space(self, x):
        return self.one(np.einsum('pq,st->sptq', x, np.eye(2)))

    def vector(self, ci, nelec):
        out = np.zeros(4**self.n)
        strings = [cistring.make_strings(range(self.n), k) for k in nelec]
        ci = np.asarray(ci).reshape([len(s) for s in strings])
        for i, sa in enumerate(strings[0]):
            for j, sb in enumerate(strings[1]):
                v = self.vacuum
                for p in range(self.n):
                    if sb >> p & 1:
                        v = self.a[self.n + p].T @ v
                for p in range(self.n):
                    if sa >> p & 1:
                        v = self.a[p].T @ v
                out += ci[i, j] * v
        return out


@pytest.fixture(scope='module')
def explicit(radical):
    """Orthonormal states of all M_S, H (hartree), L + g_e S and nuclear fields."""
    res, act, z, _ = radical
    f, one = Fock(3), np.eye(3)
    basis, energy = [], []
    lower = f.spin(np.einsum('k,pq->kpq', [1, 0, 0], one)) - 1j * f.spin(
        np.einsum('k,pq->kpq', [0, 1, 0], one))
    for s in res.blocks:
        ne = int(1.5 + s), int(1.5 - s)
        for st in [x for x in res.spin_states() if x.s == s]:
            vec = f.vector(st.ci, ne)
            for _ in range(int(2 * s) + 1):
                basis.append(vec / np.linalg.norm(vec))
                energy.append(st.energy)
                vec = lower @ vec
    c = np.array(basis).T
    assert abs(c.conj().T @ c - np.eye(20)).max() < 1e-9
    mol = res.mol

    def down(x):
        return c.conj().T @ x @ c
    with mol.with_common_orig((.3, -.2, .5)):
        ang = act.T @ mol.intor('int1e_cg_irxp', comp=3, hermi=2) @ act
    zeeman = np.array([down(f.space(-1j * ang[k]) + GE * f.spin(
        np.einsum('l,pq->lpq', np.eye(3)[k], one))) for k in range(3)])
    nuclear = {}
    for atom, gn in ((0, .403761), (1, 5.58569468)):
        pso, dip, con = hyperfine_integrals(mol, atom, act)
        nuclear[atom] = UNIT * gn * np.array([down(
            f.space(-1j * pso[k]) + .5 * GE * f.spin(
                dip[k] + 8*np.pi/3 * np.einsum('l,pq->lpq', np.eye(3)[k], con)))
            for k in range(3)])
    h = np.diag(energy) + down(f.spin(1j * z))
    return h - min(energy) * np.eye(20), zeeman, nuclear


def test_nuclear_integrals():
    """Second derivatives of the nuclear attraction, and quadrature for l / r^3."""
    mol = gto.M(atom='N 0 0 0; H 0.2 0 1.9', unit='B', basis='6-31g*', verbose=0)
    c = np.eye(mol.nao)
    pso, dip, con = hyperfine_integrals(mol, 1, c)
    r0 = mol.atom_coord(1)

    def attraction(r):
        with mol.with_rinv_origin(r):
            return mol.intor('int1e_rinv')
    e, errors = np.eye(3), []
    for h in (.01, .005):
        second = np.array([[(attraction(r0 + h*(a+b)) - attraction(r0 + h*(a-b))
                             - attraction(r0 - h*(a-b)) + attraction(r0 - h*(a+b))) / (4*h*h)
                            for b in e] for a in e])
        trace = np.einsum('kkpq->pq', second)
        errors.append((second - np.einsum('kl,pq->klpq', e, trace) / 3 - dip, trace + 4*np.pi*con))
    for x, y in zip(*errors):                        # Richardson extrapolation
        assert abs(x).max() == pytest.approx(4 * abs(y).max(), rel=.02)
        assert abs((4 * y - x) / 3).max() < 2e-5
    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid, grid.prune = (120, 974), None
    grid.build()
    ao = mol.eval_gto('GTOval_sph_deriv1', grid.coords)
    r = grid.coords - r0
    w = grid.weights / np.linalg.norm(r, axis=1)**3
    for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        # l = -i r x grad = -i X
        x = np.einsum('g,gp,gq->pq', w * r[:, a], ao[0], ao[1 + b])
        x -= np.einsum('g,gp,gq->pq', w * r[:, b], ao[0], ao[1 + a])
        assert abs(x - pso[k]).max() < 1e-5


def test_fock_space(radical, explicit):
    """Levels in a field, g g^T, A A^T, A g^T and sign(det g) for mixed spins."""
    so = radical[3]
    h, zeeman, nuclear = explicit
    e, u = np.linalg.eigh(h)
    assert abs(e - e[0] - so.relative_energies + so.relative_energies[0]).max() < 1e-10
    assert so.weights[:, 0].min() < .999
    field = np.array([3., -5., 8.])
    mub = nist.BOHR_MAGNETON / nist.HARTREE2J
    dense = np.linalg.eigvalsh(h + mub * np.einsum('k,kij->ij', field, zeeman))
    x = aniso.SpinOrbitModel.from_qdpt(so, origin=(.3, -.2, .5)).levels(field)
    assert abs((dense - e[0]) * nist.HARTREE2WAVENUMBER - x).max() < 1e-5
    for first in (0, 2):
        k = kramers_tensors(so, first, atoms=[0, 1], origin=(.3, -.2, .5))
        p = u[:, first:first + 2]
        o = p.conj().T @ zeeman @ p
        # tr(Ox Oy Oz) = i det(g) / 4
        assert np.trace(o[0] @ o[1] @ o[2]).imag * 4 == pytest.approx(
            np.linalg.det(k.g.matrix), abs=1e-7)
        assert np.sign(k.g.values).tolist() == [np.sign(np.linalg.det(k.g.matrix))] * 3
        for a, b in nuclear.items():
            m = p.conj().T @ b @ p
            mine = k.hyperfine[a].matrix
            for left, right, ref in ((o, o, k.g.matrix @ k.g.matrix.T),
                                     (m, m, mine @ mine.T), (m, o, mine @ k.g.matrix.T)):
                x = 2 * np.einsum('kij,lji->kl', left, right).real
                assert abs(x - ref).max() < 1e-7 * max(1, abs(ref).max())


def test_finite_differences(radical, explicit):
    """Splitting of the doublet under a Zeeman plus nuclear perturbation, two steps."""
    so = radical[3]
    h, zeeman, nuclear = explicit
    k = kramers_tensors(so, atoms=[0], origin=(.3, -.2, .5))
    b, m = np.array([.3, -.8, .5]), np.array([.6, .1, -.7])
    pert = np.einsum('k,kij->ij', b, zeeman) + np.einsum('k,kij->ij', m, nuclear[0]) / 100
    exact = np.linalg.norm(b @ k.g.matrix + m @ k.hyperfine[0].matrix / 100)
    err = []
    for step in (2e-6, 1e-6):
        split = 0.
        for t in (step, -step):
            e = np.linalg.eigvalsh(h + t * pert)
            split += (e[1] - e[0]) / 2 / step
        err.append(abs(split - exact))
    assert max(err) < 1e-6


def test_signs_and_invariance(radical):
    so = radical[3]
    k = kramers_tensors(so, atoms=[0, 1])
    rng = np.random.default_rng(1)
    u = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
    v = so.vectors.copy()
    v[:, :2] = v[:, :2] @ u
    x = kramers_tensors(replace(so, vectors=v), atoms=[0, 1])
    assert abs(x.g.values - k.g.values).max() < 1e-10
    for a in (0, 1):
        assert abs(x.hyperfine[a].values - k.hyperfine[a].values).max() < 1e-8
        assert sum(k.hyperfine[a].parts_diagonal.values()) == pytest.approx(k.hyperfine[a].values)
    assert np.sort(abs(k.g.values)) == pytest.approx(np.sort(so.kramers_g()[0]), abs=1e-9)
    m = np.diag([2., -3., 1.])
    d = _decompose({'x': m})
    assert d.values == pytest.approx([-1, -2, -3])
    for r in (d.axes, d.pseudospin):
        assert np.linalg.det(r) == pytest.approx(1)
    assert d.axes @ np.diag(d.values) @ d.pseudospin.T == pytest.approx(m)


def test_spin_only_limit(radical):
    """Without SOC: g_e and the spin density of the ground doublet."""
    res, act, z, _ = radical
    so = res.spin_orbit(0 * z)
    k = kramers_tensors(so, atoms=[0], g_factors={'N': 1.})
    assert k.g.values == pytest.approx([GE] * 3, abs=1e-9)
    a, b = fci.direct_spin1.make_rdm1s(so.states[0].ci, 3, (2, 1))
    _, dip, con = hyperfine_integrals(res.mol, 0, act)
    ref = UNIT * .5 * GE * (np.einsum('klpq,pq->kl', dip, a - b)
                            + 8*np.pi/3 * np.eye(3) * np.sum(con * (a - b)))
    mine = k.hyperfine[0].matrix @ k.g.matrix.T / GE
    assert abs(mine - ref).max() < 1e-8


def test_input_checks(radical):
    so = radical[3]
    with pytest.raises(ValueError):
        kramers_tensors(so, 1)
    with pytest.raises(ValueError):
        kramers_tensors(so, atoms=[7])
