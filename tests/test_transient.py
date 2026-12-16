"""Localized donor projections and CIS transition densities between roots."""
from copy import copy

import numpy as np
import pytest
from pyscf import dft, fci, gto, scf, tdscf
from pyscf.data.nist import ALPHA

from benchmarks.transient import CASES, build_reference, calculate, deviations, response
from electrolites import ops, xas


@pytest.mark.parametrize('name', [
    'water-rhf-tda-2', 'h2co-pbe0-tda', 'peroxide-rhf-tda-loc0',
    'peroxide-rhf-td-both', 'peroxide-pbe-tda-loc1', 'n2-rhf-tda-loc0',
    'waters-rhf-tda-loc2', 'tiocl2-rhf-td-loc1',
])
def test_orca(name):
    ref = CASES[name]
    result = calculate(build_reference(ref), ref)
    err = deviations(result, ref)
    assert err['energy'] < 1e-5
    assert max(err['f_length'], err['f_velocity']) < 2e-5
    if 'xasloc' in ref:
        assert err['core_population'] <= 5.1e-7
        assert result['core_fock'] == 'orbital'
    if 'transient' in ref:
        assert err['transient_energy'] < 1e-6
        assert err['transient_f_length'] < 3e-6
        assert err['transient_f_velocity'] < 2e-5
        assert err['transient_R_length_cgs'] < .01
        assert err['transient_R_velocity_cgs'] < .01
        if 'transient_f_semiclassical' in err:
            assert err['transient_f_semiclassical'] < 4e-6
    if name.startswith('n2'):
        t = result['transient']
        assert len(t['energy']) == 13
        assert {tuple(sorted(pair)) for pair in t['skipped_pairs']} == {(1, 2), (5, 6)}
        assert np.all(t['energy'] > 1e-8)


@pytest.mark.parametrize('tda', [True, False])
def test_independent_localized_projection(tda):
    ref = CASES['peroxide-rhf-tda-loc0']
    mf = build_reference(ref)
    c = mf.mo_coeff.copy()
    td = (mf.TDA() if tda else mf.TDHF()).set(nstates=4, conv_tol=1e-10)
    win = (1, 1, 10, 15)
    r = xas.analyze(td, win, xasloc=(0, 1))
    assert r['core_fock'] == 'projected'
    assert td.xy is None and np.array_equal(c, mf.mo_coeff)
    # By symmetry either O 1s is a +/- combination of the two lowest MOs.
    # Fix the sign by the larger localized value at the second nucleus.
    at = mf.mol.atom_coords()
    vals = mf.mol.eval_gto('GTOval_sph', at[1:2])[0] @ c[:, :2]
    u = np.sign(vals)/np.sqrt(2.)
    np.testing.assert_allclose(abs(u @ r['core_rotation'][:, 1]), 1., rtol=0, atol=1e-12)
    a, b = tdscf.rhf.get_ab(mf)
    no = a.shape[0]
    v = slice(10-no, 16-no)
    a, b = [np.einsum('iajb,i,j->ab', m[:2, v, :2, v], u, u) for m in (a, b)]
    if tda:
        b *= 0
    w, z = np.linalg.eig(np.block([[a, b], [-b, -a]]))
    idx = np.argsort(w)[6:10]
    np.testing.assert_allclose(r['energy'], w[idx], atol=1e-10, rtol=0)
    # Lift the two components of each eigenvector independently.
    xy = []
    for vec in z[:, idx].T:
        x, y = np.split(vec, 2)
        pair = np.zeros((2, no, len(c)-no))
        pair[:, :2, v] = np.array([x, y])[:, None]*u[:, None]/np.sqrt(2*(x@x-y@y))
        xy.append(tuple(pair))
    for gauge in ('length', 'velocity'):
        ref_f = td.oscillator_strength(e=w[idx], xy=xy, gauge=gauge)
        np.testing.assert_allclose(r['f_'+gauge], ref_f, atol=1e-10, rtol=0)
    # A full shell is invariant to the donor rotation, including its
    # off-diagonal Fock block. A single oxygen agrees with its partner.
    a = xas.analyze(td, (0, 1, 10, 15), xasloc=(0, 1))
    b = xas.analyze(td, (0, 1, 10, 15))
    other = xas.analyze(td, (0, 0, 10, 15), xasloc=(0, 1))
    assert abs(a['projected_fock'][0, 1]) > 8e-5
    for key in ('energy', 'f_length', 'f_velocity'):
        np.testing.assert_allclose(a[key], b[key], atol=2e-10, rtol=0)
        np.testing.assert_allclose(r[key], other[key], atol=2e-10, rtol=0)


def _h4(singlet):
    mol = gto.M(atom='H 0 0 0; H .71 .13 .16; H 1.2 1.12 1.2; H 1.35 1.52 1.81',
                basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    return mf.TDA().set(nstates=4, singlet=singlet, conv_tol=1e-10, lindep=1e-18).run()


def _determinants(td):
    # Expand both spin channels explicitly in the 4e/4o determinant basis.
    ref = np.zeros((6, 6))
    ref[0, 0] = 1.
    states = []
    for x, _ in td.xy:
        state = np.zeros_like(ref)
        for i, a in np.ndindex(2, 2):
            alpha = fci.addons.des_a(ref, 4, (2, 2), i)
            beta = fci.addons.des_b(ref, 4, (2, 2), i)
            state += x[i, a]*fci.addons.cre_a(alpha, 4, (1, 2), a+2)
            state += (1 if td.singlet else -1)*x[i, a]*fci.addons.cre_b(beta, 4, (2, 1), a+2)
        states.append(state)
    return states


@pytest.mark.parametrize('singlet', [True, False])
def test_transition_density(singlet):
    td = _h4(singlet)
    mol, c = td.mol, td._scf.mo_coeff
    states = _determinants(td)
    r = ops.transient(td, 'all', origin=[.3, -1., .7], multipoles=True, semiclassical=True)
    assert len(r['energy']) == 6 and r['singlet'] == singlet
    assert np.all(np.diff(r['energy']) >= 0)
    with mol.with_common_orig(r['origin']):
        operators = dict(dipole=mol.intor_symmetric('int1e_r', comp=3),
                         velocity=-mol.intor('int1e_ipovlp', comp=3),
                         angular_momentum=mol.intor('int1e_cg_irxp', comp=3, hermi=2))
    for k, (i, j) in enumerate(zip(r['initial'], r['final'])):
        dm = fci.direct_spin1.trans_rdm1(states[i-1], states[j-1], 4, (2, 2))
        ao = c @ dm @ c.T
        assert r['energy'][k] == pytest.approx(td.e[j-1]-td.e[i-1], abs=1e-12)
        for name, op in operators.items():
            np.testing.assert_allclose(r[name][k], np.einsum('xij,ji->x', op, ao),
                                       rtol=0, atol=1e-11)
    # Compare the last line to the Fourier transform of the real-space
    # current from the determinant transition density. Average both
    # polarizations using independent product quadrature on the sphere.
    grid = dft.gen_grid.Grids(mol).set(level=4).build()
    basis = dft.numint.eval_ao(mol, grid.coords, deriv=1)
    current = np.einsum('pi,xpi->px', basis[0] @ ((ao.T-ao)*.5), basis[1:])
    current *= grid.weights[:, None]
    omega = r['energy'][-1]
    total = 0.
    for u, w in zip(*np.polynomial.legendre.leggauss(5)):
        phi = np.pi*np.arange(10)/5
        s = np.sqrt(1-u*u)
        n = np.column_stack((s*np.cos(phi), s*np.sin(phi), np.full(10, u)))
        wave = np.exp(1j*omega*ALPHA*(n @ grid.coords.T)) @ current
        total += w*np.sum(abs(np.cross(n, wave))**2)
    assert r['f_semiclassical'][-1] == pytest.approx(total/(20*omega), abs=1e-9)


def test_transient_selection_and_phase():
    td = _h4(True)
    r = ops.transient(td, 'all', multipoles=True, semiclassical=True)
    other = copy(td)
    other.xy = [(-x if k == 1 else x, y) for k, (x, y) in enumerate(td.xy)]
    a = ops.transient(other, 2, origin=[.1, 2., 3.], multipoles=True, semiclassical=True)
    selected = r['initial'] == 2
    assert np.all(a['initial'] == 2)
    np.testing.assert_array_equal(a['final'], r['final'][selected])
    for k in ('energy', 'f_length', 'f_velocity', 'R_velocity', 'f_second_velocity',
              'f_adjusted', 'f_semiclassical'):
        np.testing.assert_allclose(r[k][selected], a[k], rtol=0, atol=1e-11)
    grid = np.linspace(min(a['energy_ev'])-5, max(a['energy_ev'])+5, 2001)
    y = ops.spectrum(a, grid, model='semiclassical')
    assert np.trapezoid(y, grid) == pytest.approx(sum(a['f_semiclassical']), abs=1e-11)
    for bad in (True, 0, -1, 1.5, '2', 5, 4):
        with pytest.raises(ValueError):
            ops.transient(td, bad)
    other.converged = [True, True, False, True]
    with pytest.raises(ValueError, match='converged'):
        ops.transient(other, 2)


def test_invalid_windows_and_full_response():
    ref = CASES['water-rhf-tda']
    td = response(build_reference(ref), ref)
    for bounds in ((0, 0), (-1, 1), (1, 2), (0, 5), (0, 1, 2), (False, 2), (0, 1)):
        with pytest.raises(ValueError, match='xasloc'):
            xas.analyze(td, (0, 0, -1, -1), xasloc=bounds)
    for mode in ('orbital', 'invalid'):
        with pytest.raises(ValueError, match='core_fock'):
            xas.analyze(td, (0, 0, -1, -1), core_fock=mode)
    full = td._scf.TDHF().set(nstates=2, lindep=1e-18, conv_tol=1e-8)
    with pytest.raises(NotImplementedError, match='CIS/TDA'):
        xas.analyze(full, (0, 0, -1, -1), transient=1)
    with pytest.raises(NotImplementedError, match='CIS/TDA'):
        ops.transient(full.run())
