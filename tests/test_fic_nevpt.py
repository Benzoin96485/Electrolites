"""FIC-NEVPT3, NEVPT4(SD), NEVPTX(SD): determinants, MP, limits, ORCA 7.

    python -m pytest tests/test_fic_nevpt.py
"""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
from pyscf import ao2mo, gto, mcscf, mrpt, scf
from pyscf.fci import cistring

from electrolites import fic_mrci, mrpt2_ref
from electrolites.fic_nevpt import _series, fic_nevpt

BEH2 = 'Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4'
NH2 = 'N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45'
WATER = 'O 0 0 0; H 0 .76 -.5; H 0 -.8 -.45'
DATA = Path(__file__).parents[1] / 'benchmarks' / 'data' / 'fic_nevpt_orca7.json'


def casci(atom, ncas, nelecas, spin=0, charge=0, nroots=1):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, charge=charge, verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), ncas, nelecas)
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.fcisolver.conv_tol = 1e-13
    mc.fcisolver.nroots = nroots
    mc.kernel()
    return mc


def taylor(energy, order, radius=.25, n=32):
    """Taylor coefficients of an analytic function from a circle."""
    z = radius * np.exp(2j * np.pi * np.arange(n) / n)
    c = np.fft.fft([energy(x) for x in z]) / n
    return c[:order + 1].real / radius ** np.arange(order + 1)


def explicit(mc, res):
    """Metric, H and Dyall's H0 of the contracted functions as determinant
    vectors: (H0 - E0, V, <P|H|0>, basis, reference)."""
    nf, data = res.nfrozen, res._space.data
    c0 = data.string._half[()]
    ref = mrpt2_ref.Reference(mc.mol, res.mo_coeff, c0, data.dims['c'],
                              data.dims['a'], data.string.sp.nelec, nfrozen=nf)
    sp, basis = ref.full_space(), []
    for v in ref.vectors().values():
        if len(v):
            w, u = np.linalg.eigh(v @ v.T)
            basis.append((u[:, w > 1e-6] / np.sqrt(w[w > 1e-6])).T @ v)
    b, zero = np.concatenate(basis), ref.c0.ravel()

    def ham(x):
        return sp.apply_2e(ref.h1, ref.eri, x.reshape(-1, sp.na, sp.nb)).reshape(x.shape)
    h0 = ham(zero[None])[0]
    d = b @ ref.h0_dyall(b)[0].T
    a = b @ ham(b).T - zero @ h0 * np.eye(len(b))
    return .5 * (d + d.T), a - d, b @ h0, b, ref


@pytest.mark.parametrize('atom,ncas,ne,spin,charge,nf,root,renormalize', [
    (BEH2, 2, 2, 0, 0, 0, 0, False), (BEH2, 3, 3, 1, 1, 0, 0, True),
    (NH2, 2, 3, 1, 0, 1, 0, False), (WATER, 3, 4, 0, 0, 0, 1, True),
    (WATER, 1, 2, 0, 0, 0, 0, False)])
def test_explicit_determinants(atom, ncas, ne, spin, charge, nf, root, renormalize):
    """Energies are Taylor coefficients of E(l) of H0 + l V."""
    mc = casci(atom, ncas, ne, spin, charge, root + 1)
    res = fic_nevpt(mc, 7, renormalize=renormalize, nfrozen=nf, root=root)
    d, w, v, b, ref = explicit(mc, res)
    one = np.eye(len(d))

    def energy(x):
        e = 0.
        for _ in range(200 if renormalize else 1):
            e = -x * x * v @ np.linalg.solve(d + x * w - e * one, v)
        return e
    assert abs(res.e_ref - np.atleast_1d(mc.e_tot)[root]) < 1e-9
    assert abs(res.energies - taylor(energy, 7)).max() < 1e-12
    # density of |0> + Psi_1 + Psi_2 + Psi_3
    x1 = -np.linalg.solve(d, v)
    x2 = -np.linalg.solve(d, w @ x1)
    x3 = -np.linalg.solve(d, w @ x2 - (res.energies[2] * x1 if renormalize else 0.))
    x = x1 + x2 + x3
    sp, zero, r = ref.full_space(), ref.c0.ravel(), range(ref.norb)

    def rdm(psi):
        psi = psi.reshape(sp.na, sp.nb)
        return np.array([[np.vdot(psi, sp.apply(p, q, psi)) for q in r] for p in r])
    n = x @ x
    dm = rdm(zero + x @ b) / (1 + n)
    assert abs(res.c0 - 1 / (1 + n)) < 1e-9
    assert abs(res.make_rdm1()[nf:, nf:] - dm).max() < 1e-7
    assert abs(res.natural_orbitals()[0].sum() - mc.mol.nelectron) < 1e-9


def test_hylleraas():
    """E2 and E4 are the minima of their functionals, errors are quadratic."""
    mc = casci(BEH2, 2, 2)
    res = fic_nevpt(mc, 4)
    d, w, v, _, _ = explicit(mc, res)
    x1 = -np.linalg.solve(d, v)
    y = np.random.default_rng(1).normal(size=len(v))
    for e, rhs in ((res.energies[2], v), (res.energies[4], w @ x1)):
        x = -scipy.linalg.solve(d, rhs, assume_a='pos')
        errors = [(z @ d @ z + 2 * rhs @ z - e) for z in (x, x + 1e-2 * y, x + 2e-2 * y)]
        assert abs(errors[0]) < 1e-11 and errors[1] > 0
        assert abs(errors[2] / errors[1] - 4) < 1e-5


def test_strong_and_full_internal_contraction():
    """Angeli et al. SC perturbation vectors from determinant occupations."""
    mc = casci(BEH2, 2, 2)
    res = fic_nevpt(mc, 3)
    d, w, v, _, ref = explicit(mc, res)
    first = -np.linalg.solve(d, v)
    np.testing.assert_allclose([v @ first, first @ w @ first], res.energies[2:],
                               rtol=0., atol=1.e-12)
    # One normalized P_g H|0> per external spatial occupation pattern g.
    # Group both spins together and exclude the complete CAS determinant block.
    sp = ref.full_space()
    source = sp.apply_2e(ref.h1, ref.eri, ref.c0).ravel()
    ext = np.r_[0:ref.ncore, ref.ncore+ref.ncas:ref.norb]
    oa, ob = [(cistring.make_strings(range(ref.norb), n)[:, None] >> ext) & 1
              for n in ref.nelec]
    occupations = (oa[:, None, :]+ob[None, :, :]).reshape(len(source), -1)
    groups = np.unique(occupations, axis=0, return_inverse=True)[1].ravel()
    cas = groups[np.argmax(abs(ref.c0))]
    rows = []
    for g in np.unique(groups):
        z = np.where(groups == g, source, 0.)
        norm = np.linalg.norm(z)
        if g != cas and norm > 1.e-11:
            rows.append(z/norm)
    b = np.stack(rows)
    assert len(b) == 41 and res.dimension == 124
    dyall = b @ ref.h0_dyall(b)[0].T
    np.testing.assert_allclose(dyall, np.diag(dyall.diagonal()), atol=1.e-11)
    x = -((b @ source)/dyall.diagonal()) @ b
    wx = sp.apply_2e(ref.h1, ref.eri, x.reshape(ref.c0.shape)).ravel()
    wx -= (source @ ref.c0.ravel())*x + ref.h0_dyall(x)[0]
    pt = mrpt.NEVPT(mc)
    pt.mo_coeff, pt.mo_energy = res.mo_coeff.copy(), ref.fock.diagonal().copy()
    pt.canonicalized = True
    assert abs(source @ x - pt.kernel()) < 1.e-11
    assert source @ x - res.energies[2] > 5.e-8
    assert abs(x @ wx - res.energies[3]) > 1.e-6

    # The active one-body operator cannot be subsumed in a scalar shift.
    assert np.linalg.norm(ref.h0_dyall(ref.c0)[0]) < 1.e-11
    h = np.zeros_like(ref.h1)
    active = slice(ref.ncore, ref.ncore + ref.ncas)
    h[active, active] = mc.get_h1eff(res.mo_coeff)[0]
    hx = sp.apply_1e(h, ref.c0)
    assert np.linalg.norm(hx - np.vdot(ref.c0, hx)*ref.c0) > .01


def test_renormalization_through_fifth_order():
    """Intermediate normalization, one fixed FIC space and an isolated root."""
    mc = casci(BEH2, 2, 2)
    res = fic_nevpt(mc, 5, renormalize=True)
    d, w, v, _, _ = explicit(mc, res)
    x1 = -np.linalg.solve(d, v)
    x2 = -np.linalg.solve(d, w @ x1)
    norm1, e2, e3 = x1 @ x1, v @ x1, x1 @ w @ x1
    e4 = x1 @ w @ x2 - e2*norm1
    cross = -2*e2*(x1 @ x2)
    assert abs(cross) > 1.e-4
    e5 = x2 @ w @ x2 - e3*norm1 + cross
    np.testing.assert_allclose(res.energies[2:], [e2, e3, e4, e5], rtol=0., atol=1.e-12)

    # Exact eigenvalue of the projected Hamiltonian D + z V on a complex
    # circle. No amplitude recursion and no iteration for the energy.
    def eigenvalue(z):
        h = np.block([[np.zeros((1, 1)), z*v[None, :]], [z*v[:, None], d+z*w]])
        values = np.linalg.eigvals(h)
        return values[np.argmin(abs(values))]

    for radius in (.25, .4):
        np.testing.assert_allclose(taylor(eigenvalue, 5, radius), res.energies,
                                   rtol=0., atol=1.e-10)


def test_two_level_series():
    """Exact lower eigenvalue of [[0,z],[z,2+z]] versus fixed-energy resolvent."""
    for renormalize in (True, False):
        e, _ = _series(np.ones(1), np.array([2.]), lambda x: x, 7, renormalize)

        def exact(z):
            if renormalize:
                return (2 + z - np.sqrt((2 + z)**2 + 4*z*z))/2
            return -z*z/(2 + z)

        np.testing.assert_allclose(e, taylor(exact, 7), atol=1.e-11, rtol=0.)
        assert e[5] == (-1/8 if renormalize else 1/16)


def test_moller_plesset():
    """A distant H atom holds the active orbital. The rest is MPn of water
    with singles and doubles, here from determinants."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    c, norb, nocc = mf.mo_coeff, 7, 5
    both = gto.M(atom=WATER + '; H 0 0 5000', basis='sto-3g', spin=1, verbose=0)
    mo = np.zeros((8, 8))
    mo[:7, :5], mo[7, 5], mo[:7, 6:] = c[:, :5], 1., c[:, 5:]
    mc = mcscf.CASCI(scf.ROHF(both), 1, (1, 0))
    mc.kernel(mo)
    res = fic_nevpt(mc, 6)

    sp = mrpt2_ref.FullSpace(norb, (nocc, nocc))
    h1 = c.T @ mf.get_hcore() @ c
    eri = ao2mo.restore(1, ao2mo.full(mol, c), norb)
    strings = cistring.make_strings(range(norb), nocc)
    occ = np.array([[(int(s) >> p) & 1 for p in range(norb)] for s in strings])
    level, eps = occ[:, nocc:].sum(1), occ @ mf.mo_energy
    level, gap = level[:, None] + level, eps[:, None] + eps - 2 * eps[0]
    space = (level > 0) & (level < 3)
    ref = np.zeros((sp.na, sp.nb))
    ref[0, 0] = 1.

    def ham(x):
        return sp.apply_2e(h1, eri, x)
    v = ham(ref)
    e0, v = v[0, 0], np.where(space, v, 0.)
    x, energies = -v / np.where(space, gap, 1.), [0., 0.]
    for _ in range(5):
        energies.append(np.vdot(v, x))
        wx = np.where(space, ham(x) - (e0 + gap) * x, 0.)
        x = -wx / np.where(space, gap, 1.)
    assert abs(energies[2] - mf.MP2().run().e_corr) < 1e-10
    assert abs(res.energies - energies).max() < 1e-9


@pytest.mark.parametrize('renormalize,method', [(False, 'cepa0'), (True, 'mrci')])
def test_infinite_order(renormalize, method):
    mc = casci(BEH2, 2, 2)
    res = fic_nevpt(mc, 30, renormalize=renormalize)
    assert abs(res.e_tot - fic_mrci.fic_mrci(mc, method, conv_tol=1e-6).e_tot) < 1e-8


def test_size_consistency():
    """LiH + H2 with two active orbitals on each: additive with CASSCF
    orbitals, and not with the renormalization terms."""
    parts, orbitals = [], []
    for atom in ('Li 0 0 0; H 0 0 1.8', 'H 0 0 5000; H 0 .2 5001.1'):
        mol = gto.M(atom=atom, basis='6-31g', verbose=0)
        mc = mcscf.CASSCF(scf.RHF(mol).run(), 2, 2)
        mc.conv_tol, mc.conv_tol_grad = 1e-12, 1e-7
        mc.kernel()
        parts.append(mc)
        orbitals.append(mc.mo_coeff)
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.8; H 0 0 5000; H 0 .2 5001.1', basis='6-31g', verbose=0)
    mo = scipy.linalg.block_diag(*orbitals)
    n = orbitals[0].shape[1]
    order = [0, 1, 2, n, n + 1] + list(range(3, n)) + list(range(n + 2, mo.shape[1]))
    mc = mcscf.CASCI(scf.RHF(mol), 4, 4)
    mc.fix_spin_(ss=0)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel(mo[:, order])
    for renormalize in (False, True):
        a, b, ab = (fic_nevpt(m, 4, renormalize=renormalize).energies for m in (*parts, mc))
        error = abs(ab - a - b)
        assert error[:4].max() < 1e-8
        assert error[4] > 1e-6 if renormalize else error[4] < 1e-8


def test_orbital_rotation():
    """Rotations within the core, active and virtual orbitals."""
    mc = casci(WATER, 3, 4)
    e = fic_nevpt(mc, 5).energies
    mo, rng = mc.mo_coeff.copy(), np.random.default_rng(2)
    for s in (slice(0, 3), slice(3, 6)):
        mo[:, s] = mo[:, s] @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    mc.kernel(mo)
    assert abs(fic_nevpt(mc, 5).energies - e).max() < 1e-9


def test_archived_cas_references():
    """Check each stored E0 before comparing higher-order increments."""
    for case in json.loads(DATA.read_text()).values():
        mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], spin=case['spin'],
                    verbose=0)
        mc = mcscf.CASCI(scf.ROHF(mol), case['ncas'], case['nelecas'])
        s = case['spin'] / 2
        mc.fix_spin_(ss=s*(s+1))
        mc.fcisolver.nroots, mc.fcisolver.conv_tol = case['nroots'], 1.e-13
        mc.kernel(np.array(case['mo']))
        for calc in case['calculations']:
            assert abs(np.atleast_1d(mc.e_tot)[calc['root']] - calc['e_ref']) < 1.e-9


def test_orca():
    case = json.loads(DATA.read_text())['CH2 STO-3G']
    mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol), 2, 2)
    mc.fix_spin_(ss=0)
    mc.kernel(np.array(case['mo']))
    for calc in case['calculations']:
        r = fic_nevpt(mc, len(calc['energies']) + 1, nfrozen=calc['nfrozen'])
        assert abs(r.energies[2:] - calc['energies']).max() < 2e-9
        assert abs(np.sqrt(r.c0) - calc['c0']) < 2e-8
        if 'occupations' in calc:
            assert abs(r.natural_orbitals()[0] - calc['occupations']).max() < 2e-8


def test_input_checks():
    mc = casci(BEH2, 2, 2)
    for args, kw in (((1,), {}), ((3.5,), {}), ((), dict(max_cas=1)), ((), dict(nfrozen=9)),
                     ((), dict(root=3)), ((), dict(backend='x')), ((), dict(thresh=0.))):
        with pytest.raises(ValueError):
            fic_nevpt(mc, *args, **kw)
    assert np.allclose(fic_nevpt(mc, 3).cumulative, np.cumsum(fic_nevpt(mc, 4).energies)[:4])
