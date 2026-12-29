"""Trust-region augmented-Hessian SCF: derivatives, minima and constraints."""
import numpy as np
import pytest
from pyscf import dft, gto, lib, scf

from electrolites import trah

WATER = 'O 0 0 0; H 0 .8 .6; H .1 -.75 .62'


def molecule(atom=WATER, basis='6-31g', **kw):
    return gto.M(atom=atom, basis=basis, verbose=0, **kw)


def mean_field(kind, xc=None, pcm=False, fit=False, mol=None, **kw):
    if mol is None:
        mol = molecule(**(kw or (dict(charge=1, spin=1) if kind[0] != 'R' or kind[:2] == 'RO' else {})))
    if xc:
        mf = getattr(dft, kind)(mol, xc=xc)
        mf.grids.level = 1
        mf.nlcgrids.level = 0
    else:
        mf = getattr(scf, kind)(mol)
    if fit:
        mf = mf.density_fit()
    if pcm:
        mf = mf.PCM()
        mf.with_solvent.method, mf.with_solvent.eps, mf.with_solvent.lebedev_order = 'C-PCM', 78.4, 17
    return mf


# ----------------------------------------------------------- derivatives
@pytest.mark.parametrize('kind, xc, options', [
    ('RHF', None, {}), ('UHF', None, dict(fit=True)), ('ROHF', None, {}),
    ('RKS', 'wb97x', {}), ('UKS', 'wb97x', {}), ('ROKS', 'b3lyp', {}), ('UKS', 'tpss', {}),
    ('RKS', 'wb97m-v', {}), ('RHF', None, dict(pcm=True)), ('UKS', 'pbe0', dict(pcm=True)),
    ('ROHF', None, dict(pcm=True)), ('ROKS', 'pbe', dict(pcm=True)),
])
def test_gradient_and_hessian_product(kind, xc, options):
    """Central differences of the energy and gradient away from stationarity."""
    mf = mean_field(kind, xc, **options)
    c, occ = trah._guess(mf, None)
    e, g, product, rotate = trah.gradient_hessian(mf, c, occ)
    x = np.random.default_rng(2).normal(size=(2, g.size))
    x /= np.linalg.norm(x, axis=1)[:, None]
    hx = product(x)
    assert abs(x[0] @ hx[1] - x[1] @ hx[0]) < 1e-12
    first, second = [], []
    for h in (4e-3, 2e-3):
        plus, minus = (mf.energy_tot(mf.make_rdm1(rotate(s*h*x[0]), occ)) for s in (1, -1))
        first.append((plus - minus) / (2*h))
        second.append((plus + minus - 2*e) / h**2)
    for values, exact in ((first, 2*g @ x[0]), (second, 2*x[0] @ hx[0])):
        assert abs(values[1] - exact) < 2e-5
        assert abs((4*values[1] - values[0])/3 - exact) < 2e-7   # the h^2 error cancels


def test_rohf_hessian_finds_the_saddle_point_of_o2():
    """The PySCF ROHF product omits the coupling of closed-open with
    open-virtual rotations and calls this stationary point stable."""
    mol = molecule('O 0 0 0; O 0 0 1.2', 'def2-svp', spin=2)
    mf = scf.ROHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    assert mf.stability(return_status=True)[2]
    _, g, product, rotate = trah.gradient_hessian(mf)
    assert np.linalg.norm(g) < 1e-7
    w, v = np.linalg.eigh(2*product(np.eye(g.size)))
    assert -.013 < w[0] < -.011
    h = .01
    e = [mf.energy_tot(mf.make_rdm1(rotate(s*v[:, 0]), mf.mo_occ)) for s in (2*h, h, 0, -h, -2*h)]
    assert e[1] < e[2] - 5e-7 and e[3] < e[2] - 5e-7
    assert abs((-e[0] + 16*e[1] - 30*e[2] + 16*e[3] - e[4]) / (12*h*h) - w[0]) < 1e-6
    old = mf.e_tot
    r = trah.kernel(mf, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
    assert r['saddles'] == 1 and r['stable'] and r['e_tot'] < old - 1e-5


def test_restricted_step():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6))
    h, g = a + a.T, rng.normal(size=6)
    x, mu = trah._restricted_step(h, g, .3)
    w = np.linalg.eigvalsh(h)
    assert abs(np.linalg.norm(x) - .3) < 1e-9 and mu < min(w[0], 0)
    np.testing.assert_allclose((h - mu*np.eye(6)) @ x, -g, atol=1e-9)
    alpha = np.sqrt(mu / (g @ x))                       # scaled augmented Hessian
    e, v = np.linalg.eigh(np.block([[np.zeros((1, 1)), alpha*g[None]], [alpha*g[:, None], h]]))
    assert abs(e[0] - mu) < 1e-9
    np.testing.assert_allclose(v[1:, 0]/v[0, 0]/alpha, x, atol=1e-8)
    trial = rng.normal(size=(2000, 6))
    trial *= .3/np.linalg.norm(trial, axis=1)[:, None]
    assert (trial @ g + .5*np.einsum('ti,ij,tj->t', trial, h, trial)).min() >= g @ x + .5*x @ h @ x
    x, mu = trah._restricted_step(np.diag([-1., 1.]), np.array([0., .1]), .4)   # hard case
    assert abs(np.linalg.norm(x) - .4) < 1e-6 and abs(abs(x[0]) - .3969) < 1e-3


# ---------------------------------------------------------------- minima
@pytest.mark.parametrize('kind, xc, options', [
    ('RHF', None, {}), ('UHF', None, {}), ('ROHF', None, dict(fit=True)),
    ('RKS', 'pbe0', {}), ('UKS', 'pbe', {}), ('ROKS', 'pbe0', {}), ('UHF', None, dict(pcm=True)),
])
def test_easy_cases_equal_tight_diis(kind, xc, options):
    reference = mean_field(kind, xc, **options)
    reference.conv_tol, reference.conv_tol_grad = 1e-12, 1e-8
    reference.kernel()
    mf = mean_field(kind, xc, **options)
    r = trah.kernel(mf, conv_tol=1e-11, conv_tol_grad=1e-7)
    assert reference.converged and mf.converged and r['stable']
    assert abs(mf.e_tot - reference.e_tot) < 1e-9
    assert abs(mf.energy_tot() - r['e_tot']) < 1e-9
    np.testing.assert_allclose(np.sort(np.ravel(mf.mo_energy)), np.sort(np.ravel(reference.mo_energy)), atol=1e-5)


@pytest.mark.parametrize('atom, spin, kind', [
    ('H 0 0 0; H 0 0 2.5', 0, 'UHF'), ('N 0 0 0; N 0 0 2.2', 0, 'UHF'),
    ('Cr 0 0 0; Cr 0 0 1.7', 0, 'UHF'), ('Fe 0 0 0; O 0 0 1.62', 4, 'UHF'), ('Fe 0 0 0; O 0 0 1.62', 4, 'ROHF'),
])
def test_descent_to_a_stable_minimum(atom, spin, kind):
    mf = mean_field(kind, mol=molecule(atom, 'def2-svp', spin=spin))
    r = trah.kernel(mf, conv_tol=1e-9, conv_tol_grad=1e-5)
    assert r['converged'] and r['stable'] and r['eigenvalues'][0] > -1e-5
    energy = np.array([h['energy'] for h in r['history']])
    assert (np.diff(energy) < r['energy_floor']).all()
    if kind == 'UHF':
        assert mf.stability(return_status=True)[2]      # PySCF's own analysis


def test_leaves_a_saddle_point():
    mol = molecule('H 0 0 0; H 0 0 2.5')
    closed = scf.RHF(mol).run(conv_tol=1e-12)
    c, occ = np.array([closed.mo_coeff]*2), np.array([closed.mo_occ/2]*2)
    mf = scf.UHF(mol)
    r = trah.kernel(mf, mo_coeff=c, mo_occ=occ)
    fci = -2*0.4982329107                               # two 6-31G hydrogen atoms
    assert r['saddles'] == 1 and r['stable'] and r['e_tot'] < closed.e_tot - .1
    assert fci - 1e-3 < r['e_tot'] < fci + 1e-3


def test_degenerate_radical_in_a_cavity():
    """OH in C-PCM: the energy hardly depends on the direction of the hole."""
    mol = molecule('O 0 0 0; H 0 0 .97', spin=1)
    mf = mean_field('UKS', 'b3lyp', pcm=True, mol=mol)
    r = trah.kernel(mf, conv_tol=1e-9, conv_tol_grad=1e-6)
    assert r['stable'] and r['gradient_norm'] < 1e-6 and r['eigenvalues'][0] < 1e-2


def test_automatic_switch():
    assert trah.stagnated(np.full(10, 1e-3)) and not trah.stagnated(.5**np.arange(10))
    assert not trah.stagnated([1.]*5)
    mol = molecule('Fe 0 0 0; O 0 0 1.62', 'def2-svp', spin=4)
    mf = scf.UHF(mol)
    r = trah.kernel(mf, start='auto')
    assert r['diis_reason'] == 'stagnation' and r['diis_cycles'] >= 20
    assert r['stable'] and r['e_tot'] <= r['diis_energy'] and mf.callback is None
    mf = scf.RHF(molecule())
    r = trah.kernel(mf, start='auto')
    assert r['diis_reason'] == 'converged' and r['macro'] <= 1 and r['stable']


# ----------------------------------------------------------- constraints
def _projected_scf(mol, frozen, nocc):
    """UHF in the orthogonal complement of the frozen orbitals (Roothaan
    iterations with DIIS), written without the module under test."""
    s = mol.intor('int1e_ovlp')
    h = scf.hf.get_hcore(mol)
    mf = scf.UHF(mol)
    bases, fixed = [], []
    for orbitals, occupied in frozen:
        q = np.eye(len(s)) - orbitals @ orbitals.T @ s
        w, u = np.linalg.eigh(q @ np.linalg.inv(s) @ q.T)
        x = u[:, w > 1e-9] * np.sqrt(w[w > 1e-9])
        w, u = np.linalg.eigh(x.T @ s @ x)
        bases.append(x @ u / np.sqrt(w))
        fixed.append(orbitals[:, occupied])
    d = np.array(mf.get_init_guess())
    diis = lib.diis.DIIS()
    last = 0
    for _ in range(200):
        f = h + mf.get_veff(mol, d)
        small = diis.update(np.array([b.T @ a @ b for a, b in zip(f, bases)]))
        new = []
        for a, b, core in zip(small, bases, fixed):
            c = np.hstack([core, b @ np.linalg.eigh(a)[1][:, :nocc - core.shape[1]]])
            new.append(c @ c.T)
        d = np.array(new)
        e = mf.energy_tot(d)
        if abs(e - last) < 1e-12:
            break
        last = e
    return e


def test_frozen_orbitals_and_window():
    neutral, cation = molecule(), molecule(charge=1, spin=1)
    ref = scf.UHF(cation).run(conv_tol=1e-12)
    n = neutral.nao
    occ = np.zeros((2, n))
    occ[:, :5] = 1
    free = scf.RHF(neutral).run(conv_tol=1e-12).e_tot
    for options, frozen in ((dict(frozen=([0, 6], [0, 1])), ([0, 6], [0, 1])),
                            (dict(window=(1, n-3)), ([0, n-2, n-1],)*2)):
        mf = scf.UHF(neutral)
        r = trah.kernel(mf, mo_coeff=ref.mo_coeff, mo_occ=occ, conv_tol=1e-11, conv_tol_grad=1e-7, **options)
        exact = _projected_scf(neutral, [(c[:, f], np.array(f) < 5) for c, f in zip(ref.mo_coeff, frozen)], 5)
        assert r['constrained'] and r['stable'] and r['e_tot'] > free + 1e-6
        assert abs(r['e_tot'] - exact) < 1e-8
        for c, c0, f in zip(mf.mo_coeff, ref.mo_coeff, frozen):
            np.testing.assert_allclose(c[:, f], c0[:, f], atol=1e-10)
    assert trah.intervals([0, 1, 4, 4, 10, 12]) == [0, 1, 4, 10, 11, 12]


def test_everything_frozen():
    mf = scf.RHF(molecule()).run()
    r = trah.kernel(mf, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, frozen=range(mf.mol.nao))
    assert r['converged'] and r['macro'] == 0


def test_rejects_unsupported_input():
    mol = molecule()
    mf = scf.RHF(mol)
    with pytest.raises(ValueError, match='integer'):
        trah.kernel(mf, mo_coeff=np.eye(mol.nao), mo_occ=np.full(mol.nao, .5))
    with pytest.raises(ValueError, match='frozen'):
        trah.kernel(mf, frozen=[99])
    with pytest.raises(ValueError, match='UHF'):
        trah.kernel(mf, frozen=([0], [1]))
    with pytest.raises(ValueError, match='window'):
        trah.kernel(mf, window=(3, 1))
    with pytest.raises(ValueError, match="start='trah'"):
        trah.kernel(mf, start='auto', frozen=[0])
    with pytest.raises(ValueError, match='molecular'):
        trah.kernel(scf.GHF(mol))
    with pytest.raises(ValueError, match='symmetry'):
        trah.kernel(scf.RHF(molecule(symmetry=True)))
    frozen = mean_field('RHF', pcm=True)
    frozen.with_solvent.frozen = True
    with pytest.raises(ValueError, match='solvent'):
        trah.kernel(frozen)
    for bad in ([0], [2, 1], [0, 1.5]):
        with pytest.raises(ValueError, match='interval'):
            trah.intervals(bad)
