"""Spin channel, orbital response, moving grids and external triplet controls."""
import copy

import numpy as np
import pytest
from pyscf import gto
from scipy.linalg import sqrtm

from benchmarks.triplet_fd import check
from benchmarks.triplet_grad import CASES, DATA, dipole, molecule, singlet_density, solve, solve_response
from electrolites import excited_population, stockholder, triplet_grad


def _small():
    return gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='sto-3g', verbose=0)


@pytest.mark.parametrize('name', ['h2co-rhf-tda', 'water-pbe0-rpa'])
def test_orca_relaxed_singlet(name):
    r = singlet_density(name)
    assert r['orbital_residual'] < 1e-8
    assert r['errors']['dipole'] < (1e-5 if 'rhf' in name else 4e-5)


@pytest.mark.parametrize('name', ['water-rhf-tda', 'h2co-rhf-rpa', 'h2s-rhf-tda',
                                  'h2s-rhf-rpa', 'water-pbe-rpa', 'water-pbe0-tda'])
def test_orca(name):
    ref = CASES[name]
    _, xc, kind = name.split('-')
    td = solve(molecule(name), xc, kind == 'tda')
    a = triplet_grad.analyze(td, ref['state'])
    assert a['backend'] == 'cpu' and a['state'] == ref['state']
    assert a['tda'] == (kind == 'tda')
    assert abs(a['excitation']-ref['excitation']) < (2e-7 if xc == 'rhf' else 4e-6)
    g = a['gradient']
    assert abs(g.sum(axis=0)).max() < 1e-10
    assert a['root_residual'] < 1e-7 and a['orbital_residual'] < 1e-8
    assert abs(dipole(td.mol, a['density'])-ref['relaxed_dipole']).max() < 4e-5
    if name == 'h2s-rhf-rpa':
        # ORCA 7.0.0's printed gradient disagrees with its own root-2
        # energies. Compare against both pairs of displaced ORCA energies.
        fd = DATA['h2s_rhf_rpa_fd']
        for i, axis in enumerate(('S_y', 'H1_y')):
            energies = fd[axis]['energies']
            for k in (1, 2):
                slope = (energies[2+k]-energies[2-k])/(2*k*fd['step'])
                assert abs(g[i, 1]-slope) < 1e-7
    else:
        assert abs(g-ref['gradient']).max() < (3e-6 if xc == 'rhf' else 8e-6)


@pytest.mark.parametrize('xc,tda', [('rhf', False), ('lda,vwn', True), ('pbe', False),
                                    ('pbe0', True), ('wb97x', False), ('tpss', True)])
def test_fixed_grid_and_phase(xc, tda):
    td = solve(_small(), xc, tda, level=0, dense=True)
    native = td.nuc_grad_method().set(cphf_conv_tol=1e-11, cphf_max_cycle=100).kernel(state=1)
    a = triplet_grad.analyze(td)
    fixed = triplet_grad.kernel(td, grid_response=False, block_size=541)
    np.testing.assert_allclose(fixed, native, atol=2e-7, rtol=0)
    np.testing.assert_allclose(fixed+a['grid_gradient'], a['gradient'], atol=1e-9, rtol=0)
    if xc != 'rhf':
        assert abs(a['grid_gradient']).max() > 1e-6
    assert abs(a['gradient'].sum(axis=0)).max() < 1e-10
    x, y = td.xy[0]
    td.xy[0] = -x, -y
    b = triplet_grad.analyze(td, block_size=1024)
    for key in ('density', 'difference', 'gradient'):
        np.testing.assert_allclose(b[key], a[key], atol=1e-9, rtol=0)


@pytest.mark.parametrize('xc,tda', [('rhf', True), ('pbe0', False), ('tpss', True)])
def test_two_step_displacements(xc, tda):
    row = check(_small(), xc, tda, dense=True, level=0)
    assert len(row['checks']) == 4
    for test in row['checks']:
        assert test['overlap'] > .9999 and test['error'] < 1e-6, test


def test_rotate_and_translate():
    from scipy.spatial.transform import Rotation
    mol = _small()
    r = Rotation.from_rotvec([.34, .26, -.65]).as_matrix()
    xyz = mol.atom_coords() @ r + np.array([.4, 2., -1.])
    rotated = mol.set_geom_(xyz, unit='Bohr', inplace=False)
    orig = triplet_grad.analyze(solve(mol, 'rhf', False))
    other = triplet_grad.analyze(solve(rotated, 'rhf', False))
    assert abs(orig['energy']-other['energy']) < 1e-9
    np.testing.assert_allclose(orig['gradient'] @ r, other['gradient'], rtol=0, atol=2e-8)


def test_missing_grid_response():
    td = solve(_small(), 'pbe', True, level=0, dense=True)
    td._scf.grids.atm_idx = None
    with pytest.raises(NotImplementedError, match='atomic centers'):
        triplet_grad.kernel(td)
    assert np.isfinite(triplet_grad.kernel(td, grid_response=False)).all()


@pytest.mark.parametrize('singlet', [False, True])
@pytest.mark.parametrize('tda', [False, True])
def test_relaxed_charges(singlet, tda):
    td = solve(_small(), 'pbe0', tda, singlet=singlet, level=0, dense=True)
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    d = excited_population.densities(td, relaxed=True)
    dm = d['relaxed']
    np.testing.assert_allclose(dm, d['unrelaxed']+d['orbital_response'], atol=1e-12, rtol=0)
    assert abs(d['orbital_response']).max() > 1e-4
    s = td._scf.get_ovlp()
    np.testing.assert_allclose(np.einsum('sij,ij->s', dm, s), [5, 5], atol=1e-10, rtol=0)
    if not singlet:
        a = triplet_grad.analyze(td)
        np.testing.assert_allclose(dm.sum(axis=0), a['density'], atol=1e-10, rtol=0)
    else:
        fd = check(_small(), 'pbe0', tda, dense=True, level=0, singlet=True)
        assert max(c['error'] for c in fd['checks']) < 1e-6
    p = excited_population.analyze(td, methods=methods, level=1, relaxed=True)
    total = dm.sum(axis=0)
    _, qm = td._scf.mulliken_pop(dm=total, verbose=0)
    s12 = sqrtm(s)
    diag = np.diag(s12 @ total @ s12)
    ql = td.mol.atom_charges() - np.array([diag[i:j].sum()
                                           for i, j in td.mol.aoslice_by_atom()[:, 2:]])
    qh = stockholder.hirshfeld(td._scf, dm=dm, level=1, moments=False)['charges']
    assert p['density'] == 'relaxed'
    for method, reference in zip(methods, (qm, ql, qh)):
        r = p[method]
        np.testing.assert_allclose(r['charges'], reference, atol=1e-10, rtol=0)
        np.testing.assert_allclose(r['delta_charges'], r['charges']-r['ground_charges'],
                                   atol=1e-12, rtol=0)
        delta = r['detachment']-r['attachment']+r['orbital_response_charges']
        np.testing.assert_allclose(delta, r['delta_charges'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r['spin'], 0, atol=1e-12, rtol=0)


def test_reject_wrong_root_and_reference():
    td = solve(_small(), 'rhf', True)
    for state in (0, True, 1.5, 8):
        with pytest.raises(ValueError, match='one-based'):
            triplet_grad.kernel(td, state)
    with pytest.raises(ValueError, match='block size'):
        triplet_grad.kernel(td, block_size=0)
    with pytest.raises(ValueError, match='grid_response'):
        triplet_grad.kernel(td, grid_response='False')
    with pytest.raises(ValueError, match='relaxed'):
        excited_population.densities(td, relaxed='yes')
    for key, value in [('singlet', True), ('frozen', 1)]:
        other = copy.copy(td)
        setattr(other, key, value)
        with pytest.raises(NotImplementedError):
            triplet_grad.kernel(other)
    with pytest.raises(NotImplementedError, match='conventional'):
        other = copy.copy(td)
        other._scf = td._scf.density_fit()
        triplet_grad.kernel(other)
    with pytest.raises(ValueError, match='did not converge'):
        other = copy.copy(td)
        other.converged = [False]*len(td.xy)
        triplet_grad.kernel(other)
    x, y = td.xy[0]
    td.xy[0] = 2*x, y
    with pytest.raises(ValueError, match='normalization'):
        triplet_grad.kernel(td)
    td.xy[0] = td.xy[1]
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        triplet_grad.kernel(td)
    td.e[0] = td.e[1]
    with pytest.raises(NotImplementedError, match='degenerate'):
        triplet_grad.kernel(td)


def test_control_recovers_failed_subspace(monkeypatch):
    from pyscf import dft, tdscf
    mf = dft.RKS(_small(), xc='pbe')
    mf.grids.level = 0
    mf.run(conv_tol=1e-11)
    td = tdscf.rks.TDDFT(mf).set(nstates=2, singlet=False)

    def fail():
        raise np.linalg.LinAlgError('singular iterative metric')

    monkeypatch.setattr(td, 'run', fail)
    solve_response(td, False)
    assert td.solver_used == 'dense' and td.converged.all()
    assert triplet_grad.analyze(td, 1)['root_residual'] < 1e-7
