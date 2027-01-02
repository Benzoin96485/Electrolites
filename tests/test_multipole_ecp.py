"""Scalar valence multipoles, canonical momentum and nonlocal velocity."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import multipole_ecp as native
from benchmarks.triplet_grad import _polish
from electrolites import multipole as mp
from electrolites._ecp_current import uniform
from test_magnetic_ecp import CHANNELS, LOCAL, N, RICH, field_ecp, molecule, _run
from test_multipole import ORIGIN, PAIRS, _explicit, _matrix, _moments


@pytest.mark.parametrize('cart,spin', [(False, 0), (True, 1)])
def test_constant_vector_potential(cart, spin):
    """Independent angular projection and complex, reoptimized total energies."""
    mol = molecule(cart=cart, spin=spin)
    mf = _run(mol)
    dm = mf.make_rdm1()
    summed = dm.sum(axis=0) if spin else dm
    env = mol._env.copy()
    v, c = uniform(mol, summed)
    np.testing.assert_array_equal(mol._env, env)
    assert_allclose(uniform(mol)[0], v, atol=2.e-13, rtol=0.)
    assert_allclose(v+v.swapaxes(-1, -2), 0., atol=1.e-12, rtol=0.)
    assert_allclose(c, c.T, atol=1.e-15, rtol=0.)
    p = np.einsum('x,xij->ij', N, mol.intor('int1e_ipovlp'))
    s = mol.intor_symmetric('int1e_ovlp')
    h = scf.hf.get_hcore(mol)
    v0 = mol.intor('ECPscalar')
    results = []
    for t in (.012, .006):
        potential = field_ecp(mol, np.zeros(3), 'straight', vector=t*N)
        mat = h-v0+potential+1j*t*p+.5*t*t*(N @ N)*s
        assert_allclose(mat, mat.conj().T, atol=1.e-12, rtol=0.)
        trial = (scf.UHF if spin else scf.RHF)(mol)
        trial.get_hcore = lambda *args: mat
        trial.run(dm0=dm, conv_tol=1.e-14, conv_tol_grad=5.e-10)
        assert trial.converged
        results.append((potential.imag/t, 2*np.sum(summed*(potential.real-v0))/t**2,
                        2*(trial.e_tot-mf.e_tot)/t**2))
    a, b, curvature = [(4*y-x)/3 for x, y in zip(*results)]
    assert_allclose(np.einsum('x,xij->ij', N, v), a, atol=2.e-9, rtol=0.)
    assert_allclose(N @ c @ N, b, atol=3.e-7, rtol=0.)
    calc = mp.velocity_polarizability(mf, ecp_velocity='nonlocal')
    target = calc['velocity_sum_rule']
    assert_allclose(target, mol.nelectron*np.eye(3)+c, atol=2.e-12, rtol=0.)
    residue = target-calc['velocity_static']
    print('constant vector', cart, spin, abs(a-np.einsum('x,xij->ij', N, v)).max(),
          b-N @ c @ N, curvature, N @ residue @ N-curvature)
    assert_allclose(N @ residue @ N, curvature, atol=5.e-7, rtol=0.)
    assert calc['sum_rule_error'] == pytest.approx(abs(residue).max())


@pytest.mark.parametrize('spin,xc', [(0, None), (1, None), (0, 'pbe0'), (1, 'pbe')])
def test_frequency(spin, xc):
    mf = _run(molecule(spin=spin), xc)
    a, b, h, p, factor = _explicit(mf)
    correction = uniform(mf.mol)[0]
    orbitals = zip(mf.mo_coeff, mf.mo_occ) if spin else [(mf.mo_coeff, mf.mo_occ)]
    p += np.hstack([(c[:, occ > 0].T @ correction @ c[:, occ == 0]).reshape(3, -1)
                    for c, occ in orbitals])
    # Independent spectral resolution of the full orbital A/B matrices.
    chol = np.linalg.cholesky(a-b)
    omega2, modes = np.linalg.eigh(chol.T @ (a+b) @ chol)
    assert omega2.min() > 0.
    d = h @ chol @ modes
    u = -np.linalg.solve(chol, p.T).T @ modes
    for w in (0., .065, .16j, 1.e-12j):
        result = mp.polarizability(mf, w, origin=ORIGIN, velocity=True, ecp_velocity='nonlocal')
        assert result['velocity_convention'] == 'nonlocal'
        weight = factor/(omega2-(w*w).real)
        expected = dict(velocity_static=factor*u @ u.T, velocity=(u*(omega2*weight)) @ u.T,
                        modified_velocity=(u*weight) @ u.T, length_velocity=(d[:3]*weight) @ u.T)
        assert_allclose(_matrix(result), (d*weight) @ d.T, rtol=1.e-9, atol=7.e-8)
        for key, value in expected.items():
            assert_allclose(result[key], value, rtol=1.e-9, atol=7.e-8)
    short = mp.polarizability(mf, ecp_velocity='nonlocal')
    assert_allclose(short['velocity'], expected['velocity_static'], rtol=1.e-9, atol=7.e-8)
    canonical = mp.velocity_polarizability(mf)
    assert canonical['velocity_convention'] == 'canonical'
    assert abs(short['velocity']-canonical['velocity']).max() > 1.e-4
    assert_allclose(mp.polarizability(mf)['velocity'], canonical['velocity'], atol=1.e-9)



def test_effective_charge_translation():
    mol = molecule(spin=1)
    mol.charge = 1
    mol.spin = 0
    mol.build(False, False)
    assert mol.nelectron == 2
    mf = _run(mol)
    env = mol._env.copy()
    u = ORIGIN
    transform = np.eye(9)
    for k, (i, j) in enumerate(PAIRS):
        transform[k+3, i] -= u[j]
        transform[k+3, j] -= u[i]
    constant = np.r_[-u, [u[i]*u[j] for i, j in PAIRS]]
    assert_allclose(_moments(mf, u), transform @ _moments(mf)+constant, rtol=0., atol=1.e-12)
    for w in (0., .05, .23j):
        opts = dict(velocity=True, ecp_velocity='nonlocal')
        r = mp.polarizability(mf, w, **opts)
        s = mp.polarizability(mf, w, origin=u, **opts)
        assert_allclose(_matrix(s), transform @ _matrix(r) @ transform.T, rtol=0., atol=1.e-8)
        for key in ('velocity', 'modified_velocity', 'length_velocity', 'velocity_sum_rule'):
            assert_allclose(r[key], s[key], rtol=0., atol=1.e-10)
    f = np.arange(1, 10)*1.e-4
    g = transform.T @ f
    shifted = mp.with_field(mf, f[3:], efield=f[:3], origin=u).run()
    original = mp.with_field(mf, g[3:], efield=g[:3]).run()
    assert shifted.converged and original.converged
    assert_allclose(shifted.e_tot-original.e_tot, -f @ constant, atol=1.e-11, rtol=0.)
    np.testing.assert_array_equal(mol._env, env)


@pytest.mark.parametrize('spin,xc', [(0, None), (1, None), (0, 'pbe0'), (1, 'pbe')])
def test_finite_fields(spin, xc):
    mf = _run(molecule(spin=spin), xc)
    _polish(mf)
    alpha = _matrix(mp.polarizability(mf, origin=ORIGIN))
    beta = mp.hyperpolarizability(mf, origin=ORIGIN)
    for v in (np.r_[N, np.zeros(6)], np.linspace(-.6, .8, 9)):
        rows = []
        for step in (2.e-4, -2.e-4, 1.e-4, -1.e-4):
            trial = mp.with_field(mf, step*v[3:], efield=step*v[:3], origin=ORIGIN)
            trial.run(dm0=mf.make_rdm1(), conv_tol=1.e-13, conv_tol_grad=1.e-9)
            assert trial.converged
            _polish(trial)
            row = np.r_[-trial.e_tot, _moments(trial)]
            if not v[3:].any():
                p = mp.polarizability(trial, velocity=False)
                row = np.r_[row, p['dipole_dipole'].ravel()]
            rows.append(row)
        ref = np.r_[_moments(mf, ORIGIN) @ v, alpha @ v]
        if not v[3:].any():
            ref = np.r_[ref, (beta @ v[:3]).ravel()]
        diff = (8*(rows[2]-rows[3])-(rows[0]-rows[1]))/(12.e-4)
        print('field', spin, xc, abs(diff-ref).max())
        assert_allclose(ref, diff, atol=5.e-7, rtol=1.e-8)


def test_local_and_guards(monkeypatch):
    mf = _run(molecule(local=True))
    for w in (0., .18j):
        plain = mp.velocity_polarizability(mf, w)
        other = mp.velocity_polarizability(mf, w, ecp_velocity='nonlocal')
        for key in ('velocity', 'modified_velocity', 'length_velocity', 'velocity_sum_rule'):
            assert_allclose(plain[key], other[key], rtol=0., atol=1.e-12)
    for value in ('center', 'straight', 1, ['canonical']):
        with pytest.raises(ValueError, match='ecp_velocity'):
            mp.velocity_polarizability(mf, ecp_velocity=value)
    for w, flag in [(.03, None), (0., False)]:
        with pytest.raises(ValueError, match='ecp_velocity'):
            mp.polarizability(mf, w, velocity=flag, ecp_velocity='nonlocal')
    ae = _run(gto.M(atom='He 0 0 0', basis='def2-svp', verbose=0))
    with pytest.raises(ValueError, match='ecp_velocity'):
        mp.velocity_polarizability(ae, ecp_velocity='nonlocal')
    monkeypatch.setattr(mf.mol, 'has_ecp_soc', lambda: True)
    for call in (mp.polarizability, mp.velocity_polarizability, mp.with_field, mp.moments,
                 mp.hyperpolarizability):
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            call(mf)


@pytest.mark.parametrize('driver', [scf.RHF, scf.UHF, scf.uhf.UHF])
def test_hf1e(driver):
    from scipy.linalg import eigh

    mol = gto.M(atom='Li .3 -.12 -.17', unit='bohr', spin=1, basis={'Li': RICH},
                ecp={'Li': [2, [LOCAL]+CHANNELS]}, verbose=0)
    mf = driver(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    assert mf.converged
    s = mol.intor_symmetric('int1e_ovlp')
    e, c = eigh(scf.hf.get_hcore(mol), s)
    gap = e[1:]-e[0]
    d = c[:, 0] @ mol.intor('int1e_r') @ c[:, 1:]
    p = mol.intor('int1e_ipovlp')+uniform(mol)[0]
    t = -(c[:, 0] @ p @ c[:, 1:])/gap
    assert_allclose(mp.moments(mf)['dipole'], 0., atol=1.e-11)
    for z in (0., .04, .12j):
        weight = 2*gap/(gap**2-(z*z).real)
        result = mp.polarizability(mf, z, velocity=True, ecp_velocity='nonlocal')
        for label, left, right in [('dipole_dipole', d, d), ('length_velocity', d, t),
                                   ('modified_velocity', t, t)]:
            assert_allclose(result[label], (left*weight) @ right.T, atol=2.e-9, rtol=1.e-10)



@pytest.mark.parametrize('spin,xc', [(0, 'tpss'), (1, 'tpssh')])
@pytest.mark.parametrize('only_j', [False, True])
def test_fitted_current(spin, xc, only_j):
    from benchmarks import polar_current as currents

    from test_mp2_ecp_magnetizability import cluster

    mol = molecule(spin=spin) if spin else cluster()
    mf = _run(mol, xc).density_fit(auxbasis='weigend', only_dfj=only_j).run()
    assert mf.converged
    p = mol.intor('int1e_ipovlp')+uniform(mol)[0]
    data = currents.modes(mf, odd_correction=currents.correction(mf), momentum=p)
    for w in (0., -.03, .13j):
        result = mp.polarizability(mf, w, velocity=True, tau='dobson', ecp_velocity='nonlocal')
        for key, value in currents.spectral(data, w).items():
            assert_allclose(result[key], value, atol=5.e-8, rtol=2.e-9, err_msg=key)



def test_single_orbital_diagnostic():
    """Report LibXC tau_W branch sensitivity without assuming a particular release."""
    from benchmarks import polar_current as currents
    from electrolites import _td_grid
    from pyscf import dft

    mol = molecule()
    mf = _run(mol, 'tpss')
    grid = mf.grids.coords
    ao = dft.numint.eval_ao(mol, grid, deriv=1)
    orb = (ao @ mf.mo_coeff[:, mf.mo_occ > 0])[..., 0]
    a = _td_grid._density(ao, mf.make_rdm1(), 'MGGA', np)
    b = np.vstack((2*orb[0]**2, 4*orb[1:]*orb[0], np.sum(orb[1:]**2, axis=0)))
    assert_allclose(a, b, atol=1.e-14, rtol=0.)

    def vtau(rho):
        v = mf._numint.eval_xc_eff(mf.xc, rho, deriv=1, xctype='MGGA', spin=0)[1]
        return v.reshape(5, -1)[4]

    diff = abs(vtau(a)-vtau(b))
    from electrolites._london_tau import LondonTau
    from electrolites._polar_response import velocity_response

    p = mol.intor('int1e_ipovlp')+uniform(mol)[0]
    # Retain the old unconstrained expression for this diagnostic.
    result = velocity_response(mf, p, np, 1.e-10, 80, 0., current=LondonTau(mf, np))
    data = currents.modes(mf, odd_correction=currents.correction(mf), momentum=p)
    static = currents.spectral(data, 0.)['velocity_static']
    print('TPSS', dft.libxc.__version__, len(grid), abs(a-b).max(), diff.max(),
          np.count_nonzero(diff > 1.e-5), abs(static-result['velocity']).max())
    assert np.isfinite(diff).all() and np.isfinite(result['velocity']).all()
    plain = velocity_response(mf, p, np, 1.e-10, 80, 0.)
    ref = currents.spectral(currents.modes(mf, momentum=p), 0.)
    assert_allclose(plain['velocity'], ref['velocity'], rtol=0., atol=1.e-9)


@pytest.mark.parametrize('name,deck', list(native.inputs()))
def test_orca(name, deck):
    archive = json.loads(native.DATA.read_text())
    assert archive['version'] == 'ORCA 7.0.0'
    assert archive['units'] == 'atomic units'
    assert set(archive['cases']) == set(dict(native.inputs()))
    row = archive['cases'][name]
    assert row['input'] == deck
    errors = native.compare(name, row)
    if name.endswith('-stat'):
        assert errors.pop('nonlocal') > .9
        assert errors['velocity'] < 5.e-9
    assert errors['energy'] < 2.e-10
    assert max(errors['dipole'], errors['quadrupole']) < 1.e-8
    assert max(errors.values()) < (5.e-6 if name.endswith('-beta') else 1.e-6)
