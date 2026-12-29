"""Independent determinant and orbital perturbation checks on valence SCF."""
import json
from math import comb

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import fci, gto

from benchmarks.ndo import ARCHIVE, reference
from electrolites.nddo import NDDO
from electrolites.ndo import NDO
from electrolites._ndo_integrals import one_center
from electrolites.ndo_post import _position

DATA = json.loads(ARCHIVE.read_text())


def dense(mf):
    """Independently place the compressed Hamiltonian in the full AO tensor."""
    v = np.zeros((mf.nao,)*4)
    if isinstance(mf, NDO):
        for p, q in np.ndindex(mf.nao, mf.nao):
            v[p, p, q, q] = mf._eri[p, q]
        for atom, sl in zip(mf._atoms, mf._slices):
            local = one_center(atom)[1]
            if local is not None:
                v[sl, sl, sl, sl] += local
    else:
        for i, p in enumerate(mf._active):
            for j, q in enumerate(mf._active):
                for k, r in enumerate(mf._active):
                    for m, s in enumerate(mf._active):
                        if p//4 == q//4 and r//4 == s//4:
                            v[i, j, k, m] = mf._eri[p//4, r//4, p%4, q%4, r%4, s%4]
    return v


def determinant_action(mf):
    """Apply a full direct-CI Hamiltonian to the reference and spin singles."""
    n = mf.nao
    na, nb = mf.nelec
    eri = dense(mf)
    ca, cb = mf.mo_coeff if mf.unrestricted else (mf.mo_coeff,)*2
    hh = [c.T @ mf.get_hcore() @ c for c in (ca, cb)]
    vv = [np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, a, a, b, b, optimize=True)
          for a, b in ((ca, ca), (ca, cb), (cb, cb))]
    h = fci.direct_uhf.absorb_h1e(hh, vv, n, mf.nelec, .5)
    ref = np.zeros((comb(n, na), comb(n, nb)))
    ref[0, 0] = 1.
    columns = []
    for spin, (des, cre) in enumerate(((fci.addons.des_a, fci.addons.cre_a),
                                       (fci.addons.des_b, fci.addons.cre_b))):
        ne = mf.nelec[spin]
        minus = list(mf.nelec)
        minus[spin] -= 1
        for i in range(ne):
            tmp = des(ref, n, mf.nelec, i)
            for a in range(ne, n):
                columns.append(cre(tmp, n, minus, a))
    singles = np.array(columns).reshape(len(columns), -1)

    def apply(vec):
        return fci.direct_uhf.contract_2e(h, vec, n, mf.nelec).reshape(ref.shape)

    h0 = apply(ref)
    assert_allclose(h0[0, 0]+mf.energy_nuc(), mf.e_tot, atol=2.e-11, rtol=0)
    assert_allclose(singles @ h0.ravel(), 0., atol=1.e-9)
    hc = singles @ np.array([apply(x).ravel() for x in columns]).T
    hc -= h0[0, 0]*np.eye(len(columns))
    ea, eb = mf.mo_energy if mf.unrestricted else (mf.mo_energy,)*2
    denom = np.zeros_like(ref)
    for spin, (ne, eps) in enumerate(zip(mf.nelec, (ea, eb))):
        strings = fci.cistring.make_strings(range(n), ne)
        bits = (strings[:, None] >> np.arange(n)) & 1
        de = bits @ eps-eps[:ne].sum()
        denom += de[:, None] if spin == 0 else de[None, :]
    corr = -np.sum(h0.ravel()[1:]**2/denom.ravel()[1:])
    return corr, hc, singles, ref.shape


@pytest.mark.parametrize('label', ['INDO_2', 'CNDO_S', 'ZINDO_S', 'PM3'])
@pytest.mark.parametrize('key', ['water', 'nh2'])
def test_cis_mp2_and_spin_against_fci(label, key):
    mol = reference(DATA['pre/INDO_2_'+key]['deck']).mol
    mf = (NDDO(mol, label) if label == 'PM3' else NDO(mol, label)).run()
    corr, h, vectors, shape = determinant_action(mf)
    mp = mf.mp2()
    assert_allclose(mp.e_corr, corr, atol=1.e-11)
    assert_allclose(mp.e_tot-mf.e_tot, mp.e_corr_ss+mp.e_corr_os, atol=1.e-12)
    if mf.unrestricted:
        roots = mf.cis()
        assert roots.multiplicity is None
        u = np.hstack([a.reshape(len(roots.energies), -1) for a in roots.amplitudes])
        assert_allclose(u @ h @ u.T, np.diag(roots.energies), atol=1.e-10)
        for row, spin in zip(u, roots.spin_square):
            psi = (row @ vectors).reshape(shape)
            value, _ = fci.spin_op.spin_square(psi, mf.nao, mf.nelec, mo_coeff=mf.mo_coeff)
            assert_allclose(spin, value, atol=2.e-11)
    else:
        for sign in (1, -1):
            roots = mf.cis(singlet=sign == 1)
            x = roots.amplitudes[0].reshape(len(roots.energies), -1)
            u = np.hstack((x, sign*x))/np.sqrt(2)
            assert_allclose(u @ h @ u.T, np.diag(roots.energies), atol=1.e-10)
            assert_allclose(roots.spin_square, 1-sign, atol=1.e-12)
            if sign == -1:
                assert_allclose(roots.oscillator_strengths, 0.)


@pytest.mark.parametrize('key', ['water', 'nh2'])
def test_cis_frozen_subspace(key):
    mf = reference(DATA['pre/INDO_2_'+key]['deck']).run()
    root = mf.cis(frozen=1, nvir=1, dipole='ndo')
    corr, h, vectors, shape = determinant_action(mf)
    idx = []
    for count in mf.nelec:
        idx.extend([i > 0 and a == count for i in range(count) for a in range(count, mf.nao)])
    if mf.unrestricted:
        u = np.hstack([a[:, :, 0] for a in root.amplitudes])
    else:
        u = np.tile(root.amplitudes[0][:, :, 0], (1, 2))/np.sqrt(2)
    assert_allclose(u @ h[np.ix_(idx, idx)] @ u.T, np.diag(root.energies), atol=1.e-10)
    if mf.unrestricted:
        for row, spin in zip(u, root.spin_square):
            psi = (row @ vectors[idx]).reshape(shape)
            value, _ = fci.spin_op.spin_square(psi, mf.nao, mf.nelec, mo_coeff=mf.mo_coeff)
            assert_allclose(spin, value, atol=2.e-11)


@pytest.mark.parametrize('key', ['ZINDO_1_cucl', 'ZINDO_S_water', 'INDO_2_nh2'])
@pytest.mark.parametrize('mode', ['ndo', 'gaussian', 'lowdin'])
def test_transition_strengths_independent_of_geometry_origin(key, mode):
    mf = reference(DATA['pre/'+key]['deck']).run()
    mol = mf.mol
    d = _position(mf, mode)
    other = mol.set_geom_(mol.atom_coords()+np.array([11., -7., 1.2]), unit='Bohr', inplace=False)
    m2 = NDO(other, mf.method).run(dm0=mf.make_rdm1())
    assert_allclose(_position(m2, mode), d, atol=3.e-13)
    a, b = mf.cis(dipole=mode), m2.cis(dipole=mode)
    assert_allclose(a.energies, b.energies, atol=4.e-9)
    assert_allclose(a.oscillator_strengths.sum(), b.oscillator_strengths.sum(), atol=4.e-9)


@pytest.mark.parametrize('key', ['INDO_2_nh2', 'ZINDO_S_water', 'INDO_2_cuh'])
def test_internal_hessian(key):
    mf = reference(DATA['pre/'+key]['deck']).run()
    response = mf.stability()
    h = .001
    coeff = [mf.energy_tot(response.perturbed_density(mf, i*h)) for i in (-2, -1, 1, 2)]
    fd = (np.dot(coeff, [-1., 16., 16., -1.])-30*mf.e_tot)/(12*h*h)
    assert_allclose(response.curvature, fd, atol=8.e-8)


def test_rhf_spin_instability_and_broken_symmetry():
    mol = gto.M(atom='H 0 0 0; H 0 0 4', unit='Bohr', basis='sto-3g', verbose=0)
    r = NDO(mol, 'INDO/2').run()
    assert r.stability().stable
    external = r.stability(spin_breaking=True)
    assert not external.stable
    u = NDO(mol, r.method, unrestricted=True)
    h = .0002
    fd = (u.energy_tot(external.perturbed_density(r, h))
          + u.energy_tot(external.perturbed_density(r, -h))-2*r.e_tot)/h**2
    assert_allclose(fd, external.curvature, atol=1.e-7)
    # A small seed can converge back to the unstable restricted point.
    # The finite displacement and a damped SCF both lower the energy.
    seed = external.perturbed_density(r)
    assert u.energy_tot(seed) < r.e_tot
    u.damp = .6
    assert u.kernel(seed) < r.e_tot-.01
    assert u.stability().stable
    assert u.spin_square()[0] > .5


def test_single_occupied_spin_and_fully_occupied_orbitals():
    h2p = gto.M(atom='H 0 0 0; H 0 0 1', basis='sto-3g', charge=1, spin=1, verbose=0)
    mf = NDO(h2p).run()
    assert_allclose(mf.cis().spin_square, .75)
    assert_allclose(mf.mp2().e_corr, 0., atol=1.e-13)
    h = reference(DATA['pre/INDO_2_h']['deck']).run()
    with pytest.raises(ValueError, match='no occupied'):
        h.cis()
    with pytest.raises(ValueError, match='rotations'):
        h.stability()


def test_density_and_window_guards():
    mf = reference(DATA['pre/INDO_2_nh2']['deck'])
    with pytest.raises(ValueError, match='converge'):
        mf.cis()
    mf.kernel()
    for kw in ({'frozen': -1}, {'nvir': 4}, {'frozen': True}, {'nroots': 0}, {'nroots': 999},
               {'dipole': 'wrong'}, {'singlet': True}):
        with pytest.raises(ValueError):
            mf.cis(**kw)
    with pytest.raises(ValueError):
        mf.stability(spin_breaking=True)
    mf.max_memory = 0
    for task in (mf.cis, mf.mp2, mf.stability):
        with pytest.raises(MemoryError):
            task()
