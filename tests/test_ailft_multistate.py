"""AILFT from QD-NEVPT2 and DCD-CAS(2) effective Hamiltonians.

The stored ORCA 7.0.0 comparison is benchmarks/ailft_multistate.py. See
docs/M4_AILFT_MULTISTATE.md.
"""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, scf

from electrolites import ailft, ailft_multistate as am

N = 2


def close(x, y, tol=1e-10):
    assert_allclose(x, y, rtol=0, atol=tol)


def determinants(r, vectors):
    return {s: ailft._spin_basis(5, ailft._strings(5, N, s)) @ c for s, c in vectors.items()}


def vf3():
    """Distorted VF3, d2, in a minimal basis, without degenerate roots."""
    mol = gto.M(atom='V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
                basis='sto-3g', spin=2, verbose=0)
    return scf.ROHF(mol).newton().run(conv_tol=1e-11)


@pytest.fixture(scope='module')
def ref():
    mf = vf3()
    return mf, ailft.ailft(mf, N, pt2='sc-nevpt2', conv_tol=1e-10, conv_tol_grad=1e-6)


@pytest.fixture(scope='module')
def qd(ref):
    return am.multistate(*ref)


def test_synthetic_recovery():
    """A known ligand field comes back through roots of another Hamiltonian."""
    rng = np.random.default_rng(4)
    for ell, n in ((2, 2), (2, 7), (3, 2)):
        m = 2*ell + 1
        v0, v1 = (x + x.T for x in .03*rng.normal(size=(2, m, m)))
        f0, f1 = ({0: .9} | {k: x*(1 + .1*rng.random()) for k, x in zip((2, 4, 6)[:ell], row)}
                  for row in ((.40, .25, .18), (.36, .22, .15)))
        full = {}
        for s in ailft.multiplicities(m, n)[:2]:
            c = np.linalg.eigh(ailft.ligand_field_matrix(v0, f0, n, s))[1]
            # arbitrary order and phases, as from an external CI program
            c = c[:, rng.permutation(len(c))] * rng.choice([-1, 1], size=len(c))
            target = ailft.ligand_field_matrix(v1, f1, n, s)
            full[s] = am.to_spin_functions(c.T @ target @ c, c)
            close(full[s], target)
        lf = ailft.fit(full, n, f0[0], shell='df'[ell - 2])
        close(lf.v, v1, 1e-9)
        for k in f1:
            close(lf.slater[k], f1[k], 1e-9)
        assert lf.energy_rms < 1e-9


def test_without_correction():
    """No core and no virtual orbitals: the PT2 correction vanishes."""
    mol = gto.M(atom='Ti 0 0 0', charge=20, spin=0, verbose=0,
                basis={'Ti': [[2, [1.5, 1.]]]})
    mf = scf.RHF(mol)
    r = ailft.ailft(mf, N, mo_coeff=np.linalg.inv(np.linalg.cholesky(
        mol.intor('int1e_ovlp')).T), optimize=False)
    for model in am.MODELS:
        q = am.multistate(mf, r, model=model)
        close(q.fit.v, r.casscf.v)
        for k in (2, 4):
            close(q.fit.slater[k], r.casscf.slater[k])


def test_limits(ref, qd):
    _, r = ref
    # Without the couplings: the existing fit with PySCF's SC-NEVPT2
    close(qd.diagonal.v, r.nevpt2.v, 1e-8)
    for k in (2, 4):
        close(qd.diagonal.slater[k], r.nevpt2.slater[k], 1e-8)
    for s, h in qd.heff.items():
        close(np.diag(h) - qd.e_cas[s], r.shifts[s], 1e-8)
        # the fitted matrix has the multistate energies
        close(np.linalg.eigvalsh(qd.hamiltonian[s]) + r.ecore, qd.energies[s], 1e-10)
        close(qd.fit.energies[s] + r.ecore, qd.energies[s], 1e-10)
    coupling = max(abs(h - np.diag(np.diag(h))).max() for h in qd.heff.values())
    assert coupling > 1e-3
    assert abs(qd.fit.racah['B'] - qd.diagonal.racah['B']) > 1e-5


def test_active_rotation(ref, qd):
    """The operator does not depend on active orbitals, root phases and order."""
    mf, r = ref
    rng = np.random.default_rng(6)
    u = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    h2 = np.einsum('pqrs,pi,qj,rk,sl->ijkl', r.h2, u, u, u, u, optimize=True)
    rotated = replace(r, active=r.active @ u, h1=u.T @ r.h1 @ u, h2=h2)
    for model, old in (('qd-nevpt2', qd), ('dcd-cas2', am.multistate(mf, r, model='dcd-cas2'))):
        c = {s: np.linalg.eigh(ailft._matrix(rotated.h1, h2, 5, ailft._strings(5, N, s)))[1]
             for s in old.hamiltonian}
        c = {s: x[:, rng.permutation(len(x))] * rng.choice([-1, 1], size=len(x))
             for s, x in c.items()}
        q = am.multistate(mf, rotated, model=model, roots=determinants(r, c))
        for s, h in q.hamiltonian.items():
            ne = ailft._strings(5, N, s)
            b = ailft._spin_basis(5, ne)
            back = np.array([fci.addons.transform_ci_for_orbital_rotation(
                x.reshape([ailft.comb(5, k) for k in ne]), 5, ne, u.T).ravel() for x in b.T]).T
            t = b.T @ back
            close(t @ h @ t.T, old.hamiltonian[s], 1e-8)


def test_degenerate_roots():
    """Free Ti2+: DCD-CAS(2) is invariant, the contracted methods are not."""
    mol = gto.M(atom='Ti 0 0 0', basis='sto-3g', charge=4, spin=0, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    bare = scf.RHF(gto.M(atom='Ti 0 0 0', basis='sto-3g', charge=2, spin=2, verbose=0))
    order = np.r_[:9, [i for i in range(9, 18) if abs(mf.mo_coeff[-5:, i]).max() > .5]]
    order = np.r_[order, np.setdiff1d(range(18), order)]
    r = ailft.ailft(bare, N, mo_coeff=mf.mo_coeff[:, order], optimize=False,
                    spins=(1.,))
    rng = np.random.default_rng(7)
    for model in am.MODELS:
        a = am.multistate(bare, r, model=model)
        c = determinants(r, am.rotate_degenerate(a.vectors, a.e_cas, rng))
        b = am.multistate(bare, r, model=model, roots=c)
        change = max(abs(a.hamiltonian[s] - b.hamiltonian[s]).max() for s in c)
        if model == 'dcd-cas2':
            assert change < 1e-9 and max(a.splitting, b.splitting) < 1e-9
            assert np.ptp(b.fit.orbital_energies) < 1e-9
        else:
            assert 1e-9 < change < 1e-2


def test_input_errors(ref, qd):
    mf, r = ref
    c = determinants(r, qd.vectors)
    for bad, text in (({1.: c[1.]}, 'every spin'),
                      (c | {1.: c[1.][:, :5]}, 'incomplete'),
                      (c | {1.: c[1.][:, ::-1] @ np.linalg.qr(np.ones((10, 10)) + np.eye(10))[0]},
                       'eigenvectors'),
                      (c | {0.: np.eye(25)[:, :15]}, 'orthonormal')):
        with pytest.raises(ValueError, match=text):
            am.multistate(mf, r, roots=bad)
    with pytest.raises(ValueError, match='incomplete'):
        am.to_spin_functions(np.eye(5), np.eye(10)[:, :5])
    for kw in ({'model': 'sc-nevpt2'}, {'order': 2}, {'backend': 'tpu'}, {'nfrozen': 99},
               {'model': 'dcd-cas2', 'backend': 'gpu'}):
        with pytest.raises(ValueError):
            am.multistate(mf, r, **kw)
    with pytest.raises(ValueError, match='reference'):
        am.multistate(mf, replace(r, h1=r.h1 + .1))
    with pytest.raises(ValueError, match='reference'):
        am.multistate(mf.density_fit(), r)


@pytest.mark.parametrize('contraction', ['sc', 'fic'])
def test_device(contraction):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    mf = vf3()
    r = ailft.ailft(mf, N, spins=(1.,), conv_tol=1e-10, conv_tol_grad=1e-6)
    a, b = (am.multistate(mf, r, contraction=contraction, backend=x) for x in ('cpu', 'gpu'))
    for s in a.hamiltonian:
        close(a.hamiltonian[s], b.hamiltonian[s], 1e-9)
