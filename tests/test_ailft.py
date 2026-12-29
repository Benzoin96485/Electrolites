"""AILFT against synthetic Hamiltonians, term formulas and invariances.

Run from the repository root. The stored ORCA 7.0.0 comparison is
benchmarks/ailft.py. See docs/M4_AILFT.md.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_raises
from pyscf import ao2mo, fci, gto, mcscf, scf
from pyscf.data import nist
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from electrolites import ailft

CM = nist.HARTREE2WAVENUMBER
ORCA = json.loads((Path(__file__).resolve().parents[1]/'benchmarks/data/ailft_orca7.json').read_text())
VF3 = 'V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12'
F_D = {0: .9, 2: .4, 4: .25}
F_F = {0: .9, 2: .4, 4: .25, 6: .18}


def close(x, y, tol=1e-10):
    assert_allclose(x, y, rtol=0, atol=tol)


def model(ell, n, f, seed=3, spins=None):
    rng = np.random.default_rng(seed)
    m = 2*ell + 1
    v = .05*rng.normal(size=(m, m))
    v = v + v.T - 3*np.eye(m)
    spins = ailft.multiplicities(m, n) if spins is None else spins
    return v, {s: ailft.ligand_field_matrix(v, f, n, s) for s in spins}


def test_spherical_shell():
    for ell in (2, 3):
        # The integrals of a single radial function have this exact form
        mol = gto.M(atom='He 0 0 0', basis={'He': [[ell, [1.3, 1.]]]}, verbose=0)
        eri = mol.intor('int2e')
        t = ailft.slater_tensors(ell)
        a = np.array([x.ravel() for x in t.values()]).T
        x, res = np.linalg.lstsq(a, eri.ravel(), rcond=None)[:2]
        assert res[0] < 1e-24 and np.all(np.diff(x) < 0)
        close(x[0], np.einsum('ppqq', eri)/(2*ell + 1)**2, 1e-13)
        lx, ly, lz = 1j*ailft.angular_momentum(ell)
        close(lx@ly - ly@lx, 1j*lz)
        close(lx@lx + ly@ly + lz@lz, ell*(ell + 1)*np.eye(2*ell + 1))


def test_term_energies():
    # d2 terms in Racah parameters (Condon and Shortley)
    r = ailft.racah(F_D)
    a, b, c = (r[k] for k in 'ABC')
    terms = {1.: [(a - 8*b, 7), (a + 7*b, 3)],
             0.: [(a + 14*b + 7*c, 1), (a - 3*b + 2*c, 5), (a + 4*b + 2*c, 9)]}
    for s, t in terms.items():
        e = np.linalg.eigvalsh(ailft.ligand_field_matrix(np.zeros((5, 5)), F_D, 2, s))
        close(e, np.sort(np.concatenate([[x]*g for x, g in t])))
    # f2 triplets: 3H = E0 - 9 E3, 3F = E0, 3P = E0 + 33 E3
    r = ailft.racah(F_F)
    e = np.linalg.eigvalsh(ailft.ligand_field_matrix(np.zeros((7, 7)), F_F, 2, 1.))
    close(e, np.sort([r['E0'] - 9*r['E3']]*11 + [r['E0']]*7 + [r['E0'] + 33*r['E3']]*3))
    # 6S of d5: 10 A - 35 B
    r = ailft.racah(F_D)
    close(ailft.ligand_field_matrix(np.zeros((5, 5)), F_D, 5, 2.5), 10*r['A'] - 35*r['B'])


def test_synthetic_recovery():
    cases = [(2, n, F_D) for n in range(2, 9)] + [(3, 2, F_F), (3, 3, F_F), (3, 12, F_F)]
    for ell, n, f in cases:
        v, h = model(ell, n, f)
        r = ailft.fit(h, n, f[0], shell='df'[ell - 2])
        assert r.rank == r.nparameter and not r.undetermined
        close(r.v, v)
        close([r.slater[k] for k in f], list(f.values()))
        assert max(r.residual, r.matrix_rms, r.energy_rms) < 1e-10
        close(r.orbital_vectors @ np.diag(r.orbital_energies) @ r.orbital_vectors.T,
              v - np.trace(v)*np.eye(2*ell + 1)/(2*ell + 1))


def test_undetermined_parameters():
    # One electron: only V. One hole: only the splitting.
    v, h = model(2, 1, F_D)
    r = ailft.fit(h, 1, .9)
    close(r.v, v)
    assert r.undetermined == ('F2', 'F4') and np.isnan([*r.racah.values()]).all()
    v, h = model(2, 9, F_D)
    r = ailft.fit(h, 9, .9)
    close(r.orbital_energies, np.linalg.eigvalsh(v) - np.trace(v)/5)
    assert np.isnan(np.diag(r.v)).all() and not np.isnan(r.v[1, 0])
    # High spin d2: B but neither F2, F4 nor C
    v, h = model(2, 2, F_D, spins=(1.,))
    r = ailft.fit(h, 2, .9)
    close(r.racah['B'], ailft.racah(F_D)['B'])
    assert np.isnan([r.slater[2], r.slater[4], r.racah['C']]).all()


def test_fit_is_least_squares():
    # Stationary and minimal for a Hamiltonian outside the model
    v, h = model(2, 3, F_D)
    rng = np.random.default_rng(5)
    for s in h:
        x = 1e-3*rng.normal(size=h[s].shape)
        h[s] = h[s] + x + x.T
    r = ailft.fit(h, 3, .9)

    def error(v, f2, f4):
        return sum(np.sum((h[s] - ailft.ligand_field_matrix(v, {0: .9, 2: f2, 4: f4}, 3, s))**2)
                   for s in h)
    ref = error(r.v, r.slater[2], r.slater[4])
    close(r.matrix_rms, np.sqrt(ref/sum(x.size for x in h.values())))
    for _ in range(4):
        dv = rng.normal(size=(5, 5))
        dv, d2, d4 = dv + dv.T, *rng.normal(size=2)
        up, down = (error(r.v + t*dv, r.slater[2] + t*d2, r.slater[4] + t*d4) for t in (.1, -.1))
        assert min(up, down) > ref
        close(up, down, 1e-9)


def test_average_density():
    # Averages of all explicit eigenvectors
    rng = np.random.default_rng(2)
    h1 = rng.normal(size=(5, 5))
    h1 += h1.T
    h2 = ao2mo.restore(1, rng.normal(size=120), 5)
    for n in (2, 3, 5, 8):
        spins = ailft.multiplicities(5, n)
        w = rng.random(len(spins))
        w /= w.sum()
        solver = ailft.ManifoldSolver(5, n, spins, w)
        d1, d2, e = np.zeros((5, 5)), np.zeros((5,)*4), 0.
        for s, x in zip(spins, w):
            ne = ailft._strings(5, n, s)
            u = ailft._spin_basis(5, ne)
            shape = [fci.cistring.num_strings(5, k) for k in ne]
            for c in u.T:
                a, b = fci.direct_spin1.make_rdm12(np.ascontiguousarray(c.reshape(shape)), 5, ne)
                d1 += x*a/u.shape[1]
                d2 += x*b/u.shape[1]
            e += x*np.trace(ailft._matrix(h1, h2, 5, ne))/u.shape[1]
        close(solver.dm1, d1)
        close(solver.dm2, d2)
        close(solver.kernel(h1, h2, 5, ne)[0], e, 1e-9)


def test_free_ions():
    # The CASCI of a free ion lies in the model. V is a multiple of one.
    # With common orbitals the repulsion does not depend on n.
    ref = None
    for n in (8, 2, 3, 7):
        mol = gto.M(atom='Ni 0 0 0', basis='def2-svp', charge=10 - n,
                    spin={8: 2, 2: 2, 3: 3, 7: 3}[n], verbose=0)
        if ref is None:
            mf = scf.ROHF(mol).run(conv_tol=1e-11)
            r = ref = ailft.ailft(mf, n, soc='exact')
            mo = np.hstack([r.core, r.active])
            # 3P - 3F = 15 B
            e = r.casscf.energies[1.]
            close(e[7] - e[0], 15*r.casscf.racah['B'], 1e-8)
            assert r.zeta > 0 and r.zeta_rms < 1e-9
            ion = ORCA['Ni2+']
            close(r.zeta*CM, ion['zeta'], .01)
            close(r.e_average, ion['energy'], 2e-8)
            close(r.casscf.slater[0], ion['F0'], 2e-6)
            for k in (2, 4):
                close(r.casscf.slater[k], ion['casscf'][f'F{k}'], 6e-6)
        else:
            r = ailft.ailft(scf.ROHF(mol), n, mo_coeff=mo, optimize=False)
        lf = r.casscf
        assert lf.energy_rms < 1e-8 and lf.residual < 1e-8
        close(lf.v, lf.v[0, 0]*np.eye(5), 1e-7)
        for k in 'ABC':
            close(lf.racah[k], ref.casscf.racah[k], 1e-8)
        close(lf.v[0, 0], np.trace(r.h1)/5, 1e-7)


def rotated(mol, rot):
    out = mol.copy()
    out.set_geom_(mol.atom_coords() @ rot.T, unit='Bohr')
    return out


def test_molecule():
    mol = gto.M(atom=VF3, basis='def2-svp', spin=2, verbose=0)
    mf = scf.ROHF(mol).newton().run(conv_tol=1e-11)
    assert mf.converged
    r = ailft.ailft(mf, 2, soc='1e', conv_tol=1e-11)
    lf = r.casscf
    # Independently optimized active spaces need not have the same axes.
    ref = ORCA['VF3']
    close(r.e_average, ref['energy'], 2e-8)
    other = np.linalg.eigvalsh(ref['casscf']['V'])
    close((lf.orbital_energies - lf.orbital_energies[0])*CM, (other - other[0])*CM, .3)
    # Independent CASCI with Davidson roots and PySCF's state average
    mc = mcscf.CASCI(mf, 5, (2, 0))
    mc.fcisolver.nroots = 10
    mo = np.hstack([r.core, r.active])
    e = mc.kernel(mo)[0]
    close(np.sort(e), lf.energies[1.] + r.ecore, 1e-8)
    close(sum(x.mean() for x in lf.energies.values())/2 + r.ecore, r.e_average, 1e-9)
    # The orbital-optimized average energy is stationary
    s = mol.intor('int1e_ovlp')
    occ = mo @ mo.T @ s
    rng = np.random.default_rng(4)
    vir = np.linalg.svd(np.eye(mol.nao) - occ)[0][:, :mol.nao - mo.shape[1]]
    w, u = np.linalg.eigh(vir.T @ s @ vir)
    full = np.hstack([mo, vir @ u / np.sqrt(w)])
    k = rng.normal(size=(mol.nao,)*2)
    k = (k - k.T)/np.linalg.norm(k - k.T)
    solver, energies = ailft.ManifoldSolver(5, 2, (1., 0.), [.5, .5]), []
    for t in (1e-3, -1e-3):
        c = full @ (np.eye(mol.nao) + t*k + t*t/2*k@k)
        c = c @ np.linalg.inv(np.linalg.cholesky(c.T @ s @ c)).T
        h1, ecore = mc.get_h1eff(c)
        energies.append(solver.kernel(h1, mc.get_h2eff(c), 5, (2, 0), ecore=ecore)[0])
    assert min(energies) > r.e_average
    assert abs(energies[0] - energies[1])/2e-3 < 1e-5
    # The fitted Hamiltonian is the model Hamiltonian, and the metal functions
    # have positive overlap with the active orbitals
    for spin, x in lf.fitted_energies.items():
        close(np.linalg.eigvalsh(ailft.ligand_field_matrix(lf.v, lf.slater, 2, spin)), x)
    assert .9 < r.metal_overlap[-1] < 1 and .001 < lf.energy_rms < .003
    close(r.ligand_field_orbitals().T @ s @ r.ligand_field_orbitals(), np.eye(5), 1e-8)

    # Rotation of the molecule and of the input active orbitals
    rot = Rotation.from_rotvec([.4, -.7, .9]).as_matrix()
    mol2 = rotated(mol, rot)
    mf2 = scf.ROHF(mol2).newton().run(conv_tol=1e-11)
    r2 = ailft.ailft(mf2, 2, soc='1e', conv_tol=1e-11)
    grid = rng.normal(size=(20, 3))
    y, y2 = ailft._ylm(grid, 2), ailft._ylm(grid @ rot.T, 2)
    d = np.linalg.lstsq(y, y2, rcond=None)[0]       # Y(R x) = Y(x) d
    close(d.T @ d, np.eye(5))
    close(r2.casscf.v, d.T @ lf.v @ d, 1e-6)
    close(r2.casscf.orbital_energies, lf.orbital_energies, 1e-7)
    close([*r2.casscf.racah.values()], [*lf.racah.values()], 1e-7)
    close([r2.casscf.energy_rms, r2.zeta], [lf.energy_rms, r.zeta], 1e-7)
    q = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    r3 = ailft.ailft(mf, 2, mo_coeff=np.hstack([r.core, r.active @ q]), optimize=False)
    close(r3.active, r.active, 1e-9)
    close(r3.casscf.v, lf.v, 1e-9)


def test_nevpt2():
    mol = gto.M(atom='Ti 0 0 0; F 1.7 .1 .2; F -.8 1.5 .1', basis={
        'Ti': 'def2-svp', 'F': '6-31g'}, charge=0, spin=2, verbose=0)
    mf = scf.ROHF(mol).newton().run(conv_tol=1e-11)
    r = ailft.ailft(mf, 2, pt2='sc-nevpt2')
    for s, e in r.casscf.energies.items():
        assert np.all(r.shifts[s] < 0) and len(r.shifts[s]) == len(e)
        close(np.sort(e + r.shifts[s]), r.nevpt2.energies[s], 1e-10)
    assert r.nevpt2.slater[0] == r.casscf.slater[0]
    # A common shift of all states only moves the trace of V
    x = {s: ailft._matrix(r.h1, r.h2, 5, ailft._strings(5, 2, s)) for s in (1., 0.)}
    moved = ailft.fit({s: h - .3*np.eye(len(h)) for s, h in x.items()}, 2, r.casscf.slater[0])
    close(moved.v, r.casscf.v - .15*np.eye(5))
    close(moved.slater[2], r.casscf.slater[2])


def test_input_errors():
    mol = gto.M(atom='Ti 0 0 0', basis='sto-3g', charge=2, spin=2, verbose=0)
    mf = scf.ROHF(mol).run()
    for kw in ({'shell': 'p'}, {'atom': 1}, {'spins': (2.,)}, {'spins': (.5,)}, {'spins': ()},
               {'weights': [1.]}, {'pt2': 'caspt2'}, {'soc': 'x'}, {'backend': 'x'},
               {'pt2': 'sc-nevpt2', 'pt2_single_cutoff': -1e-6},
               {'pt2_single_cutoff': 1e-6}, {'mo_coeff': np.eye(3)}):
        assert_raises(ValueError, ailft.ailft, mf, 2, **kw)
    for n in (0, 3, 10):
        assert_raises(ValueError, ailft.ailft, mf, n)
    assert_raises(ValueError, ailft.fit, {}, 2, .9)
    assert_raises(ValueError, ailft.fit, {1.: np.eye(9)}, 2, .9)
    assert_raises(ValueError, ailft.ligand_field_matrix, np.eye(4), F_D, 2, 1.)
    assert_raises(ValueError, ailft.ligand_field_matrix, np.eye(5), {3: 1.}, 2, 1.)
    assert_raises(ValueError, ailft.fit_zeta, np.ones((3, 5, 5)))
    # An sp active space is not a d shell
    mo = mf.mo_coeff[:, ::-1]
    assert_raises(ValueError, ailft.ailft, mf, 2, mo_coeff=mo, optimize=False)


def test_real_model():
    v, blocks = model(2, 2, F_D)
    r = ailft.fit({s: h.tolist() for s, h in blocks.items()}, 2, F_D[0])
    close(r.v, v)
    with pytest.raises(NotImplementedError, match="real"):
        ailft.fit({1.: blocks[1.] + 1j*np.eye(10)}, 2, F_D[0])
    with pytest.raises(NotImplementedError, match="real"):
        ailft.ligand_field_matrix(v + 1j*np.eye(5), F_D, 2, 1.)
    with pytest.raises(ValueError, match="finite"):
        ailft.ligand_field_matrix(v, {2: np.inf}, 2, 1.)
    with pytest.raises(ValueError, match="positive"):
        ailft.fit_zeta(np.zeros((3, 1, 1)), 0)


def _tetrahedral_d2(parameters):
    """Triplet and singlet terms in the row order of Atanasov et al., Table 8."""
    dq, b, c = parameters
    f4 = 63*c/5
    v = np.diag([dq, dq, 0., dq, 0.])       # xy, yz, z2, xz, x2-y2
    t, s = (np.linalg.eigvalsh(ailft.ligand_field_matrix(v, {2: 49*b+5*f4/9, 4: f4}, 2, k))
            for k in (1, 0))
    # Ordering by energy alone fails when A1 crosses a T level. The two T2
    # branches bracket T1 in these fields. Their trace is also known exactly.
    start = np.flatnonzero(np.r_[True, np.diff(s) > 1e-3])
    mult = np.diff(np.r_[start, len(s)])
    (a1, a2), (e1, e2), (lo, mid, hi) = (s[start[mult == n]] for n in (1, 2, 3))
    return np.r_[t[1::3], e1, a1, lo, mid, e2, hi, a2] - t[0]


@pytest.mark.parametrize('observed,printed', [
    ((11459, 18301, 30361, 15226, 25663, 26096, 30225, 38060, 40414, 64245), (11076, 1019, 3649, 544)),
    ((14455, 22002, 31909, 13408, 23707, 27021, 30725, 41156, 42588, 59720), (13548, 925, 2786, 1072)),
    ((9066, 14936, 25129, 13825, 22958, 21696, 25243, 31266, 33191, 53574), (8581, 931, 3016, 733)),
    ((15015, 22286, 30458, 12294, 22018, 26015, 28664, 38610, 39548, 51779), (13135, 921, 1850, 1866)),
    ((8057, 13635, 23310, 13631, 22403, 20168, 23625, 28986, 30795, 50510), (7608, 910, 2887, 854)),
    ((16226, 23690, 31158, 12288, 22342, 26852, 29233, 38734, 39906, 50168), (13507, 971, 1450, 2480)),
    ((6606, 11955, 20884, 13404, 21676, 17961, 21154, 25995, 27684, 46302), (6344, 875, 2706, 1099)),
    ((19836, 27424, 34219, 12492, 23585, 29836, 31813, 40860, 42095, 48257), (14991, 1027, 980, 3994)),
], ids=[f'Cr{x}4-{m}' for x in ('F', 'Cl', 'Br', 'I') for m in ('CASSCF', 'NEVPT2')])
def test_published_d2_energy_fits(observed, printed):
    """Multiplet fits in cm^-1, separate from the matrix objective in Eq. (9)."""
    dq, b, c, sigma = printed
    lines = _tetrahedral_d2((dq, b, c))
    close(lines[5] + lines[8], 3*dq + 17*b + 4*c, 1e-8)
    close(np.sqrt(np.mean((lines-observed)**2)), sigma, 1.)
    r = least_squares(lambda p: _tetrahedral_d2(p) - observed, (10000., 900., 3000.),
                      x_scale=(1e4, 1e3, 1e3))
    assert r.success
    rms = np.sqrt(np.mean(r.fun**2))
    if printed == (14991, 1027, 980, 3994):    # CrI4 NEVPT2, see M4_AILFT.md
        close(r.x, (14927.6, 1115.4, 586.3), .2)
        close(rms, 3968.28, .02)
    else:
        close(r.x, printed[:3], 1.)
        close(rms, sigma, 1.)
