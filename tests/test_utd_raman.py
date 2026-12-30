"""Spin-resolved analytic and finite-field derivatives on isolated excited states."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import libxc
from scipy.linalg import eigh

from benchmarks import utd_raman_orca as orca
from benchmarks.triplet_cpcm import solve as restricted
from benchmarks.utd_cpcm import XC, molecule, solve
from benchmarks.utd_raman import benchmark
from electrolites import _tda_field, td_response, tda_response, utd_response


def _close(a, b, tol=3.e-9):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol)


def _direct(mol):
    """One electron in an arbitrary real two-dimensional AO basis, upper root."""
    h = mol.intor('int1e_kin')+mol.intor('int1e_nuc')
    e, c = eigh(h, mol.intor('int1e_ovlp'))
    dip = c.T @ mol.intor('int1e_r') @ c
    gap = e[1]-e[0]
    pair = np.outer(dip[:, 0, 1], dip[:, 1, 0])
    term = 2.*pair[:, :, None]*(dip[:, 1, 1]-dip[:, 0, 0])/gap**2
    return -2.*pair/gap, term+term.transpose(1, 2, 0)+term.transpose(2, 0, 1)


@pytest.mark.parametrize('tda', [True, False])
def test_exact_two_level_beta_and_moving_centers(tda):
    mol = gto.M(atom='He .2 .1 -.05; H .43 -.1 1.3', basis='sto-3g', charge=2, spin=1, verbose=0)
    td = solve(mol, tda=tda, eps=None)
    result = utd_response.raman_derivative(td, origin=(-1., -2., .5))
    alpha, beta = _direct(mol)
    _close(result['dipole_dipole'], alpha)
    _close(result['hyperpolarizability'], beta)
    _close(utd_response.hyperpolarizability(td), beta)
    _close(result['dipole_derivative'].sum(axis=0), 2.*np.eye(3))
    for axis in range(3):
        def displaced(delta):
            coords = mol.atom_coords()
            coords[0, axis] += delta
            return _direct(mol.set_geom_(coords, unit='Bohr', inplace=False))[0]
        h = .001
        derivative = (8*(displaced(h)-displaced(-h))-(displaced(2*h)-displaced(-2*h)))/(12*h)
        _close(result['derivative'][:, axis], [derivative, -derivative])


@pytest.mark.parametrize('tda', [True, False])
@pytest.mark.parametrize('singlet', [True, False])
def test_spin_adapted_limit(tda, singlet):
    mol = molecule('water')
    ref = restricted(mol, tda=tda, singlet=singlet, eps=None)
    td = solve(mol, tda=tda, eps=None, roots=8)
    i = int(np.argmin(abs(td.e-ref.e[0])))
    _close(td.e[i], ref.e[0])
    exact = (tda_response if tda else td_response).raman_derivative(ref)
    value = utd_response.raman_derivative(td, i+1)
    for key in ('energy', 'gradient', 'dipole_derivative', 'dipole_dipole',
                'derivative', 'hyperpolarizability'):
        _close(value[key], exact[key], 3.e-8)


@pytest.mark.parametrize('tda', [True, False])
def test_spin_reversal_and_iterative_root(tda, monkeypatch):
    td = solve(molecule(), tda=tda, eps=None, iterative=True)
    rev = molecule()
    rev.spin = -1
    other = solve(rev, tda=tda, eps=None)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected field bias in analytic response')

    monkeypatch.setattr(_tda_field, '_biased', forbidden)
    a = utd_response.raman(td, 2, laser_nm=785.)
    b = utd_response.raman(other, 2, hessian=a['hessian'], origin=[3., 2., 1.], laser_nm=785.)
    assert a['method'] == 'analytic' and a['field_solves'] == 0
    assert a['root_number'] == 2 and a['adjoint_residual'] < 1.e-8
    for key in ('energy', 'gradient', 'dipole', 'dipole_derivative', 'dipole_dipole',
                'derivative', 'hyperpolarizability', 'activity'):
        _close(a[key], b[key], 3.e-8)
    _close(a['derivative'].sum(axis=0), 0.)
    _close(a['dipole_dipole'], utd_response.polarizability(td, 2))


@pytest.mark.parametrize('tda,eps,point', [(True, None, False), (False, 20., False), (True, 10., True)])
def test_private_bias(tda, eps, point):
    td = solve(molecule(), tda=tda, eps=eps, point=point, equilibrium=point)
    coeff = td._scf.mo_coeff.copy()
    energies = td.e.copy()
    if eps is not None:
        charge = td._scf.with_solvent._intermediates['q'].copy()
    a = utd_response.raman_derivative(td)
    b = utd_response.raman_derivative(td, step=.0005, origin=[.3, 1., -.2])
    assert b['method'] == 'finite_field' and b['field_solves'] == 12
    assert b['minimum_overlap'] > .999 and b['field_separation'] > 1.e-5
    for k in ('derivative', 'hyperpolarizability', 'dipole_derivative', 'dipole_dipole'):
        _close(a[k], b[k], 1.e-6)
    np.testing.assert_array_equal(td._scf.mo_coeff, coeff)
    np.testing.assert_array_equal(td.e, energies)
    if eps is not None:
        np.testing.assert_array_equal(td._scf.with_solvent._intermediates['q'], charge)


@pytest.mark.parametrize('case,point', [
    ('nh2-uhf-tda-vac', False), ('nh2-uhf-td-eq', False),
    ('nh2-pbe-td-vac', False), ('ch2-tpssh-tda-eq', True)])
def test_independent_stencils(case, point):
    method = case.split('-')[1]
    if method != 'uhf' and not libxc.test_deriv_order(XC.get(method, method), 4):
        pytest.skip('requires fourth derivatives of the functional')
    a = benchmark(case, point=point, fd='axis')
    assert a['minimum_overlap'] > .999 and a['translation'] < 1.e-7
    assert min(a['polar']) < 1.e-6 and min(a['force']) < 1.e-4
    assert min(a['moment']) < 3.e-4


def test_guards():
    td = solve(molecule(), eps=None)
    for step in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match='step'):
            utd_response.hyperpolarizability(td, step=step)
    with pytest.raises(ValueError):
        utd_response.raman(td, 0)
    with pytest.raises((ValueError, RuntimeError)):
        utd_response.raman_derivative(td, min_gap=10.)
    td._scf.get_hcore = td._scf.get_hcore
    with pytest.raises(NotImplementedError, match='core Hamiltonian'):
        utd_response.raman_derivative(td)



@pytest.mark.parametrize('case', orca.ir.CASES)
def test_orca_fields(case):
    """Two separate precision settings and six axes with spin-resolved root matching."""
    normal = orca.archive()
    tight = orca.archive(tight=True)
    assert len(normal) == 244 and len(tight) == 196
    assert set(dict(orca.inputs())) == normal.keys()
    assert set(dict(orca.inputs(tight=True))) == tight.keys()
    assert min(v['overlap'] for v in normal.values()) > .996
    row = orca.report(tight, case, compare=True, tight=True)
    assert row['count'] == 49 and row['overlap'] > .996 and row['gap'] > .0048
    assert row['energy_error'] < 1.e-8
    # Use the same adjacent field pair for both methods on each molecule.
    pos = 5 if case.startswith('ch2') else 4
    for key, tol in [('derivative', .025 if pos == 5 else .005),
                     ('hyperpolarizability', .25 if pos == 5 else .015)]:
        assert row[key]['error'][pos] < tol
