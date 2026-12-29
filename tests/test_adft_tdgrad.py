"""Response, symmetry and independent displacement tests for adiabatic ADFT."""
import numpy as np
import pytest
from pyscf import gto

from electrolites import adft


def water(spin=0):
    return gto.M(atom='O 0 0 0;H .1 0 .96;H .73 .57 -.33', basis='6-31g',
                 charge=spin, spin=spin, verbose=0)


def solve(mol, **kw):
    mf = adft.ADFT(mol, fit_tol=3e-13, **kw)
    mf.run(conv_tol=1e-13, conv_tol_grad=6e-10, max_cycle=150)
    assert mf.converged
    return mf


@pytest.mark.parametrize('spin', [0, 1])
def test_kernel_derivatives(spin):
    mf = solve(water(spin), alpha={1: .72, 8: .68})
    p = mf._spins(mf.make_rdm1())
    raw = np.random.default_rng(120).normal(size=p.shape)
    raw += raw.swapaxes(1, 2).copy()
    t = raw / np.linalg.norm(raw)
    fit = mf.fit
    gx, third = fit.x_kernel_gradient(p, mf._solve(p), t)

    def tangent(d):
        x = mf._solve(d)
        da = np.array([s.response(q) for s, q in zip(x, fit.q(t))])
        return fit.x_gradient(d, x, t), fit.vx(da)

    # Independent first derivatives at perturbed densities. Keep the AO
    # basis fixed to isolate the fitted kernel and its third derivative.
    h = 2e-5
    plus, minus = tangent(p+h*t), tangent(p-h*t)
    for calc, a, b in zip((gx, third), plus, minus):
        np.testing.assert_allclose(calc, (a-b)/(2*h), atol=5e-8, rtol=0)
    dms = mf._fac * np.stack([t, p], axis=1)
    np.testing.assert_allclose(mf._adft_kxc(dms)[0, 0, 1],
                               mf._fac * (p*third).sum(), atol=3e-11, rtol=0)


@pytest.mark.parametrize('spin,tda,triplet,frozen,state', [
    (0, True, False, None, 2), (0, False, False, [0, 11], 2),
    (0, True, True, [0, 11], 1), (0, False, True, 1, 3),
    (1, True, False, ([0, 11], [0, 12]), 2),
    (1, False, False, ([0], [0, 11]), 1),
])
def test_directional_gradient(spin, tda, triplet, frozen, state):
    mol = water(spin)

    def solution(geometry):
        mf = solve(geometry, alpha={1: .72, 8: .68})
        td = (mf.TDA if tda else mf.TDDFT)(frozen=frozen)
        if not spin:
            td.singlet = not triplet
        td.dense_kernel(nstates=state)
        return td, np.array([mf.e_tot+td.e[-1], td.e[-1]])

    td, _ = solution(mol)
    if spin and len(frozen[0]) != len(frozen[1]):
        with pytest.raises(NotImplementedError, match='unequal spin window'):
            td.copy().kernel(nstates=state)
    calc = td.Gradients()
    g = calc.kernel(state=state)
    assert calc.scf_residual < 1e-7 and calc.td_residual < 1e-11
    assert calc.orbital_residual < 1e-11
    assert calc.min_curvature > 1e-4 and calc.root_gap > 1e-4
    np.testing.assert_allclose(g.sum(axis=0), 0., atol=2e-10)
    torque = np.cross(mol.atom_coords(), g).sum(axis=0)
    np.testing.assert_allclose(torque, 0., atol=2e-8)
    direction = np.random.default_rng(215).normal(size=g.shape)
    direction /= np.linalg.norm(direction)
    projection = np.einsum('sij,ij->s', [g, calc.excitation_gradient], direction)
    energies = []
    h = .0008
    for i in (-2, -1, 1, 2):
        xyz = mol.atom_coords() + i*h*direction
        _, values = solution(mol.set_geom_(xyz, unit='Bohr', inplace=False))
        energies.append(values)
    fd = np.array([1., -8, 8, -1]) @ energies / (12*h)
    np.testing.assert_allclose(projection, fd, atol=1.5e-7, rtol=0)


@pytest.mark.parametrize('tda', [True, False])
def test_restricted_spin_sectors(tda):
    mol = gto.M(atom='H .12 0 0; H 0 .15 .74', basis='6-31g', verbose=0)
    r, u = (solve(mol, unrestricted=v) for v in (False, True))
    rtd = r.TDA if tda else r.TDDFT
    utd = u.TDA() if tda else u.TDDFT()
    utd.dense_kernel(4)
    for singlet in (True, False):
        td = rtd().set(singlet=singlet)
        e = td.dense_kernel(1)[0][0]
        index = np.argmin(abs(utd.e-e))
        assert abs(utd.e[index]-e) < 1.e-8
        g = td.Gradients().kernel()
        gu = utd.Gradients().kernel(state=index+1)
        np.testing.assert_allclose(g, gu, atol=2e-8, rtol=0)


def test_gradient_guards_and_ground_state():
    mf = solve(gto.M(atom='H 0 0 0;H 0 0 .75', basis='def2-svp', verbose=0))
    td = mf.TDDFT()
    calc = td.Gradients()
    with pytest.raises(ValueError, match='solve for'):
        calc.kernel()
    with pytest.raises(ValueError, match='state'):
        calc.kernel(state=-1)
    g0 = calc.kernel(state=0, atmlst=[1])
    np.testing.assert_allclose(g0, mf.Gradients().kernel()[[1]], atol=1e-10)
    td.dense_kernel(4)
    # The next root is degenerate with the last requested one. A sparse
    # returned root list by itself cannot detect the omitted partner.
    with pytest.raises(ValueError, match='degenerate excitation'):
        calc.kernel(state=4)
    td.converged[0] = False
    with pytest.raises(ValueError, match='unconverged'):
        calc.kernel(state=1)
    td.converged[0] = True
    td.e[0] += .01
    with pytest.raises(ValueError, match='ordered dense'):
        calc.kernel()
    td.e[0] -= .01
    td.xy[0][0][0, 0] += .1
    with pytest.raises(ValueError, match='amplitudes'):
        calc.kernel()
    # Fix all amplitudes, then disturb the canonical SCF eigenvalues.
    td.dense_kernel(2)
    mf.mo_energy[0] += .001
    with pytest.raises(ValueError, match='canonical SCF'):
        calc.kernel()
    assert calc.de is None


def test_frozen_degeneracy():
    mf = solve(gto.M(atom='H 0 0 0;H 0 0 .75', basis='def2-svp', verbose=0))
    virtual = np.flatnonzero(mf.mo_occ == 0)
    pair = np.flatnonzero(abs(np.diff(mf.mo_energy[virtual])) < 1e-8)[0]
    td = mf.TDA(frozen=[int(virtual[pair])])
    td.dense_kernel(1)
    with pytest.raises(ValueError, match='frozen boundary'):
        td.Gradients().kernel()


def test_empty_beta_channel_and_triplet_instability():
    neutral = gto.M(atom='H 0 0 0;H 0 0 1.7', basis='6-31g', verbose=0)
    mf = solve(neutral)
    with pytest.raises(ValueError, match='unstable excitation'):
        mf.TDDFT().set(singlet=False).dense_kernel(1)
    mol = gto.M(atom=neutral.atom, basis=neutral.basis, charge=1, spin=1, verbose=0)
    td = solve(mol).TDDFT()
    td.dense_kernel(1)
    assert td.xy[0][0][1].shape == (0, mol.nao)
    gradient = td.Gradients().kernel(atmlst=[1])[0, 2]
    step = 1e-4

    def total(sign):
        pos = mol.atom_coords()
        pos[1, 2] += sign*step
        trial = solve(mol.set_geom_(pos, unit='Bohr', inplace=False))
        return trial.e_tot + trial.TDDFT().dense_kernel(1)[0][0]

    assert abs((total(1)-total(-1))/(2*step)-gradient) < 1e-7


def test_external_numgrad_records():
    import json
    from benchmarks import adft_numgrad as bench

    rows = list(bench.collect(json.loads(bench.DATA.read_text())))
    assert len(rows) == 8
    for name, row, g1, g2, fourth in rows:
        assert abs(g1-g2).max() < 5e-6
        assert .15 < abs(fourth-row['gradient']).max() < .40
        np.testing.assert_allclose(fourth.sum(axis=0), 0., atol=1e-10)
        if name == 'cation_td':
            mf = bench.reference(row['input'], 'cpu')
            td = mf.TDDFT(frozen=1)
            td.dense_kernel(1)
            np.testing.assert_allclose(td.Gradients().kernel(), fourth, atol=5e-7, rtol=0)
