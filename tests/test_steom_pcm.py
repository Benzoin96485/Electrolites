"""STEOM-CCSD in a polarizable continuum: explicit fields, limits and the sphere."""
import numpy as np
import pytest
from pyscf import cc, gto, scf
from pyscf.solvent import pcm
from test_steom import WATER

from electrolites import cc_pcm, steom, steom_pcm


def solvated(atom=WATER, basis='6-31g', eps=78.3553, scheme='pte', frozen=1, **kw):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    p = pcm.PCM(mol)
    p.eps, p.lebedev_order = eps, 17
    for k, v in kw.items():
        setattr(p, k, v)
    mf = scf.RHF(mol).PCM(p)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    mf.run()
    c = steom_pcm.CCSD(mf, scheme, frozen=frozen)
    c.conv_tol, c.conv_tol_normt = 1e-12, 1e-9
    c.run()
    assert mf.converged and c.converged
    return mf, c


@pytest.fixture(scope='module')
def water():
    mf, c = solvated()
    return mf, c, steom_pcm.prepare(c, active=(3, 2))


def plain(mf):
    c = cc.CCSD(mf, frozen=1)
    c.conv_tol, c.conv_tol_normt = 1e-12, 1e-9
    c.run()
    return steom.prepare(c, active=(3, 2))


@pytest.mark.parametrize('method', ['steom', 'ih-fsmr'])
def test_field_as_external_operator(water, method):
    """A vacuum calculation with the converged reaction field added to the core Hamiltonian."""
    mf, _, m = water
    h = mf.get_hcore() + mf.with_solvent._get_vind(mf.make_rdm1())[1]
    new = scf.RHF(mf.mol)
    new.get_hcore = lambda *args: h
    new.conv_tol, new.conv_tol_grad = 1e-13, 1e-9
    ref = plain(new.run(mf.make_rdm1()))
    for triplet in (False, True):
        kw = dict(triplet=triplet, method=method)
        assert np.allclose(m.solve(4, **kw).energies, ref.solve(4, **kw).energies, atol=1e-8)


def test_shift_is_the_quadratic_part(water):
    """G[D0 + P] - G[D0] - Tr V[D0] P, with P of an explicit determinant expansion."""
    mf, c, m = water
    r = m.solve(3)
    mo = mf.mo_coeff[:, 1:]
    no = m._cc.t1.shape[0]
    static, fast = steom_pcm.shifts(m, r), steom_pcm.shifts(m, r, 1.776)
    d0 = mf.make_rdm1()
    e0, v0 = mf.with_solvent._get_vind(d0)
    for v, x in zip(r.vectors, static):
        p = np.zeros((mo.shape[1],)*2)
        for (i, a), y in np.ndenumerate(v):
            for (j, b), w in np.ndenumerate(v):
                p[no+a, no+b] += y * w * (i == j)
                p[i, j] -= y * w * (a == b)
        p = mo @ p @ mo.T
        assert abs(np.trace(p @ mf.get_ovlp())) < 1e-10
        e = mf.with_solvent._get_vind(d0 + p)[0] - e0 - np.sum(v0 * p)
        assert abs(e - x) < 1e-10
    # C-PCM: only the factor (eps - 1)/eps changes, and nothing is left at eps = 1
    assert np.allclose(fast / static, (.776/1.776) / (77.3553/78.3553), atol=1e-9)
    assert np.all(static < 0) and np.allclose(steom_pcm.shifts(m, r, 1.), 0, atol=1e-14)


@pytest.mark.parametrize('scheme', steom_pcm.SCHEMES)
def test_amplitude_equations_against_spin_orbitals(scheme):
    """Energy, solvent term and singles of the independent Newton solver of cc_pcm."""
    mf, c = solvated(scheme=scheme)
    full = cc_pcm.CCSD(mf, frozen=1, tol=1e-11)
    ref = full.kernel(scheme)
    assert abs(c.e_corr - ref.e_corr) < 2e-9 and abs(c.e_solvent - ref.e_field) < 2e-9
    w = full.base.work
    assert abs(np.linalg.norm(cc_pcm._right(w, full.react, steom_pcm.SCHEMES[scheme]).t1)
               - 2**.5*np.linalg.norm(c.cc.t1)) < 1e-8


def test_vacuum_limit():
    _, c = solvated(eps=1., scheme='ptes')
    m = steom_pcm.prepare(c, active=(3, 2))
    mf = scf.RHF(c.mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    assert np.allclose(m.solve(4).energies, plain(mf.run()).solve(4).energies, atol=1e-8)


def test_dipole_in_a_sphere():
    """One sphere of radius a: the shift tends to -f(eps) |dmu|^2 / (2 a^3)."""
    err = []
    for a in (20., 40.):
        radii = np.full(120, .1)
        radii[9] = a
        _, c = solvated('F 0 0 0; H 0 0 .92', radii_table=radii)
        m = steom_pcm.prepare(c, active=(3, 1))
        r = m.solve(3)
        k = 2                                       # not degenerate
        assert r.energies[k] - r.energies[k-1] > 1e-3
        mo, no = m._cc.mo_coeff[:, 1:], m._cc.t1.shape[0]
        z = mo.T @ c.mol.intor('int1e_r')[2] @ mo
        v = r.vectors[k]
        mu = np.sum((v.T @ v) * z[no:, no:]) - np.sum((v @ v.T) * z[:no, :no])
        want = -.5 * (1 - 1/2.) * mu**2 / a**3
        err.append(steom_pcm.shifts(m, r, 2.)[k] / want - 1)
    print('relative deviation from the point dipole', err)
    assert abs(err[1]) < 2e-3


def test_input_checks(water):
    mf, _, m = water
    with pytest.raises(TypeError):
        steom_pcm.prepare(cc.CCSD(mf))
    with pytest.raises(ValueError):
        steom_pcm.CCSD(mf, 'pted')
    with pytest.raises(NotImplementedError):
        steom_pcm.CCSD(scf.UHF(mf.mol).PCM().run())
    with pytest.raises(ValueError):
        steom_pcm.shifts(m, m.solve(1), .5)
    with pytest.raises(ValueError):
        steom_pcm.shifts(steom.prepare(m._cc, active=(3, 2)), m.solve(1))
