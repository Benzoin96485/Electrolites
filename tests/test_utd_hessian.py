"""Unrestricted signed-state curvatures, fields, symmetries and ORCA checks."""
from copy import copy

import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import libxc
from scipy.linalg import eigh

from benchmarks import utd_hessian_orca as orca
from benchmarks.triplet_cpcm import solve as restricted
from benchmarks.utd_cpcm import XC, molecule, solve
from benchmarks.utd_hessian import benchmark, spin_fields
from electrolites import td_response, tda_response, utd_hessian, utd_response


def _close(a, b, tol=2.e-9):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol)


@pytest.mark.parametrize('tda', [True, False])
def test_single_electron(tda):
    """All Coulomb and exchange terms cancel for a single alpha electron."""
    mol = gto.M(atom='He 0 0 0; H 0 0 1.3', spin=1, charge=2, basis='sto-3g', verbose=0)
    td = solve(mol, tda=tda, eps=None)
    result = utd_response.vibrational(td, origin=[0., 0., 0.])
    # Independent two-by-two one-electron problem in the moving AO basis.
    def direct(offset):
        coords = mol.atom_coords()
        coords[0, 2] += offset
        m = mol.set_geom_(coords, unit='Bohr', inplace=False)
        h = m.intor('int1e_kin')+m.intor('int1e_nuc')
        e, c = eigh(h, m.intor('int1e_ovlp'))
        z = c.T @ m.intor('int1e_r')[2] @ c
        return np.array([m.energy_nuc()+e[1], m.atom_charges() @ coords[:, 2]-z[1, 1],
                         2*z[1, 0]**2/(e[0]-e[1])])

    e, mu, polar = direct(0.)
    _close([result['energy'], result['dipole'][2], result['dipole_dipole'][2, 2]], [e, mu, polar])
    _close(result['dipole_derivative'].sum(axis=0), 2*np.eye(3))
    _close(result['hessian'].sum(axis=0), 0.)
    estimates = []
    for h in (.004, .002):
        plus, minus = direct(h), direct(-h)
        estimates.append(np.array([(plus[0]-minus[0])/(2*h), (plus[0]+minus[0]-2*e)/h**2,
                                   (plus[1]-minus[1])/(2*h)]))
    _close([result['gradient'][0, 2], result['hessian'][0, 0, 2, 2],
            result['dipole_derivative'][0, 2, 2]], (4*estimates[1]-estimates[0])/3, 4.e-9)


@pytest.mark.parametrize('tda', [True, False])
@pytest.mark.parametrize('singlet', [True, False])
def test_closed_shell_limit(tda, singlet):
    """Recover both spin-adapted sectors, including dark transitions."""
    mol = molecule('water')
    ref = restricted(mol, tda=tda, singlet=singlet, eps=None)
    td = solve(mol, tda=tda, eps=None, roots=8)
    i = int(np.argmin(abs(td.e-ref.e[0])))
    _close(td.e[i], ref.e[0])
    exact = (tda_response if tda else td_response).vibrational(ref)
    value = utd_response.vibrational(td, i+1)
    for field in ('energy', 'gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole'):
        _close(value[field], exact[field], 2.e-8)


@pytest.mark.parametrize('tda', [True, False])
def test_spin_reversal_and_native_iterative_roots(tda):
    normal = solve(molecule(), tda=tda, eps=None, iterative=True)
    reverse = molecule()
    reverse.spin = -1
    td = solve(reverse, tda=tda, eps=None)
    a = utd_response.vibrational(normal, 2)
    b = utd_response.vibrational(td, 2)
    for key in ('energy', 'gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole'):
        _close(a[key], b[key])
    _close(a['gradient'], utd_hessian.gradient(normal, 2))
    _close(b['hessian'], utd_hessian.kernel(td, 2))
    _close(utd_response.polarizability(td, 2, origin=[-4., 1., 0.]), b['dipole_dipole'])
    _close(b['dipole_derivative'].sum(axis=0), 0.)
    _close(b['hessian'].sum(axis=0), 0.)


@pytest.mark.parametrize('tda,eps', [(True, None), (False, 10.)])
def test_field_identities(tda, eps):
    td = solve(molecule(), tda=tda, eps=eps)
    mol = td.mol
    op = mol.intor_symmetric('int1e_r', comp=3)
    s, z = mol.intor('int1e_ovlp'), op[2]
    field = np.array([[z, z, 0*z, s, s], [z, 0*z, z, s, -s]])
    r = utd_response.operators(td, field)
    p = utd_response.operators(td, op)
    for key in ('', 'ground_', 'excitation_'):
        g, h = r[key+'gradient'], r[key+'hessian']
        _close(h, h.T)
        _close(h[:, 3:], 0.)
        _close(g[0], g[1]+g[2])
        _close(h[0], h[1]+h[2])
        _close(g[0], p[key+'gradient'][2])
        _close(h[0, 0], p[key+'hessian'][2, 2])
    _close(r['gradient'][3:], [mol.nelectron, mol.spin])
    _close(r['excitation_gradient'][3:], 0.)
    _close(p['hessian'], p['ground_hessian']+p['excitation_hessian'])
    _close(p['gradient'], p['ground_gradient']+p['excitation_gradient'])


def _available(method):
    if method not in ('uhf', 'slater') and not libxc.test_deriv_order(XC.get(method, method), 4):
        pytest.skip('requires fourth XC derivatives')


@pytest.mark.parametrize('case,point', [
    ('nh2-uhf-tda-vac', False), ('nh2-uhf-td-eq', False), ('ch2-uhf-td-opt', True),
    ('nh2-slater-tda-vac', False), ('nh2-vwn-tda-vac', False), ('nh2-pbe-td-vac', False),
    ('nh2-pbe0-tda-opt', False), ('nh2-cam-td-eq', False), ('ch2-tpss-td-opt', True),
    ('ch2-tpssh-tda-eq', True)])
def test_displaced_gradients_and_moments(case, point):
    _available(case.split('-')[1])
    result = benchmark(case, fd='axis', point=point)
    assert result['residual'] < 1.e-8 and result['block_error'] < 1.e-9
    checks = result['checks']
    assert checks['reoptimizations'] == 12 and checks['overlap'] > .999
    assert checks['gradient'] < 5.e-8 and checks['moment'] < 5.e-8
    assert checks['force'] < 5.e-7 and checks['multipoles'] < 2.e-6
    assert checks['nuclear_energy'] < 1.e-5 and checks['electric_energy'] < 3.e-4


@pytest.mark.parametrize('case', ['nh2-uhf-td-vac', 'ch2-uhf-td-opt', 'nh2-pbe0-tda-opt'])
def test_charge_and_spin_response(case):
    _available(case.split('-')[1])
    r = spin_fields(case, point=case.startswith('ch2'))
    assert r['overlap'] > .999 and r['reoptimizations'] == 24
    assert r['energy'] < 1.e-4 and r['response'] < 1.e-6
    assert abs(r['matrix'][0][1]) > .001


@pytest.mark.parametrize('case', orca.CASES)
def test_orca_displaced_observables(case):
    rows = orca.archive()
    assert len(rows) == 212 and set(rows) == set(dict(orca.inputs()))
    result = orca.report(rows, case, compare=True)
    assert result['overlap'] > .999 and result['gap'] > .006
    assert result['energy_error'] < 2.e-8 and result['num_error'] < 2.e-5
    assert all(result['scf_match']) and result['apt_error'] > .3
    if case.endswith('tda'):
        assert result['freq_error'] > .06
    for key in ('y', 'z'):
        axis = result[key]
        for step in ('coarse', 'fine'):
            est = axis[step]
            _close([est['dipole'], est['force'], est['mixed']], axis['moment'], 4.e-4)
            _close([est['energy'], est['gradient']], axis['analytic'], 2.e-4)


def test_validate_before_response():
    td = solve(molecule(), eps=None)
    for name in ('block_size', 'max_memory', 'root_tol', 'min_gap'):
        with pytest.raises(ValueError):
            utd_hessian.kernel(td, **{name: 0})
    with pytest.raises(MemoryError):
        utd_hessian.kernel(td, max_memory=.001)
    with pytest.raises(ValueError, match='isolated'):
        utd_hessian.kernel(td, min_gap=1.)
    n = td.mol.nao
    for fields in (np.empty((0, n, n)), np.eye(n), np.ones((1, 2, n, n)), np.tri(n)[None],
                   np.full((1, n, n), np.nan)):
        with pytest.raises(ValueError):
            utd_response.operators(td, fields)
    bad = copy(td)
    bad.e = td.e+.003
    with pytest.raises(RuntimeError, match='residual'):
        utd_hessian.kernel(bad)
    with pytest.raises(NotImplementedError, match='frozen'):
        utd_hessian.kernel(solve(molecule(), eps=None, frozen=1))
    with pytest.raises(NotImplementedError, match='field-free'):
        utd_hessian.kernel(solve(molecule(), eps=None, probe=np.eye(n)*.001))


def test_gradient_needs_only_kxc(monkeypatch):
    from electrolites import _tda_grid, utd_cpcm
    td = solve(molecule(), method='pbe0', tda=False, action=True)
    def unused(*args, **kwargs):
        pytest.fail('gradient requested second-order grid data')
    monkeypatch.setattr(_tda_grid, 'check', unused)
    _close(utd_hessian.gradient(td), utd_cpcm.kernel(td), 3.e-9)
