"""Independent integral, orbital and complete geometry checks of DCD-CAS(2)."""
import copy

import numpy as np
import pytest
from pyscf import fci, mcscf
from scipy.linalg import block_diag, expm

from benchmarks import dcdcas_gradient as bench
from benchmarks import dcdcas_gradient_orca as orca
from electrolites.dcdcas import dcdcas2
from electrolites.dcdcas_grad import gradient, response


@pytest.mark.parametrize('dedicated', [True, False])
def test_independent_determinants(dedicated):
    energy_error, values, errors = bench.integral_check(dedicated=dedicated)
    assert abs(energy_error) < 2.e-11
    assert abs(values).min() > .01
    assert abs(errors[:, -1]).max() < 2.e-7


@pytest.mark.parametrize('case, options, axes', [
    ('sa', dict(order=2), [(1, 2)]),
    ('water', dict(order=2, nfrozen=1), [(1, 2)]),
    ('beh', dict(order=2, difference_dedicated=False), [(0, 1), (1, 2), (2, 0)]),
    ('ch2', dict(nfrozen=1), [(0, 1), (1, 2), (2, 1)]),
])
def test_geometry(case, options, axes):
    r, g, err = bench.geometry(bench.CASES[case], options, components=axes)
    assert abs(err[:, 2]).max() < 1.e-7
    assert abs(g.sum(axis=0)).max() < 2.e-10
    assert abs(np.cross(r.mol.atom_coords(), g).sum(axis=0)).max() < 2.e-10
    assert abs(r.gradient([1, 0]) - g[[1, 0]]).max() < 1.e-12
    info = r.diagnostics
    assert info['response_residual'] < 1.e-11 and info['rotation_residual'] < 1.e-7
    assert info['dressing_residual'] < 1.e-11
    assert info['cas_gap'] > 1.e-6 and info['dressed_gap'] > 1.e-6
    assert 0. < info['bias_ratio_bound'] < 1.
    assert info['orbital_rhs'] > 1.e-3 and info['dressed_z_norm'] > 1.e-6
    if case == 'ch2':
        assert info['frozen_source'] > 1.e-5


def test_saddle_curvature_is_reported():
    mc = bench.reference(**bench.CASES['water-saddle'])
    r = response(mc, order=2, nfrozen=1)
    # Probe the reference Hessian independently. PySCF's packed
    # CASSCF orbital gradient is one half of dE/dkappa. At each point
    # get_grad re-solves the CI equations at fixed, rotated orbitals.
    def derivative(d):
        return 2. * mc.get_grad(mc.mo_coeff @ expm(mc.unpack_uniq_var(d)))

    step = 1.e-5
    h = np.stack([(derivative(d) - derivative(-d)) / (2. * step)
                  for d in step * np.eye(len(mc.get_grad()))])
    eig = np.linalg.eigvalsh(.5 * (h + h.T))
    assert r.diagnostics['negative_curvatures'] == (eig < 0).sum() == 3
    assert abs(r.diagnostics['min_abs_curvature'] - abs(eig).min()) < 1.e-8
    assert r.diagnostics['orbital_z_norm'] > 1.
    assert r.diagnostics['response_residual'] < 1.e-11


def test_mixed_ground_root():
    weight, g, err = bench.avoided_crossing(7.)
    assert .82 < weight < .83
    assert abs(g[1] - g[0]) > 1.5e-4 and abs(g[2] - g[1]) > 3.e-6
    assert abs(err[-1]).max() < 5.e-8


def test_triplet_and_multiplet_degeneracy():
    # MS = S removes the degeneracy between spin components. The
    # triply orbitally degenerate atomic P term must still be rejected.
    r, _, err = bench.geometry(bench.CASES['triplet'], dict(order=2),
                               components=[(1, 2)], step=.004)
    assert abs(err[0, -1]) < 2.e-8 and r.diagnostics['dressed_z_norm'] == 0.
    atom = bench.reference('O 0 0 0', 'sto-3g', 3, 4, spin=2)
    assert np.ptp(dcdcas2(atom).blocks[1.].e_cas) < 1.e-10
    with pytest.raises(ValueError, match='non-isolated'):
        response(atom)


def test_unequal_weights():
    case = dict(bench.CASES['sa'], weights=[.7, .3])
    _, _, err = bench.geometry(case, dict(order=2, difference_dedicated=False),
                               components=[(1, 2)], step=.004)
    assert abs(err[0, -1]) < 2.e-7


def test_relaxed_field():
    _, err = bench.dipole(bench.CASES['beh'], dict(order=2))
    assert abs(err[-1]) < 2.e-7
    mc = bench.reference(**bench.CASES['beh'])
    r = response(mc, order=2)
    s = mc._scf.get_ovlp()
    dm = r.make_rdm1(ao_repr=True)
    assert abs(np.trace(dm @ s) - mc.mol.nelectron) < 1.e-10
    assert abs(dm - dcdcas2(mc).make_rdm1(.5)).max() > 1.e-4
    origin = np.array([1., -.8, 2.])
    assert abs(r.dipole(origin) - r.dipole() + origin).max() < 1.e-10
    for bad in [(0., 1.), (0., np.nan, 1.), ('x', 'y', 'z')]:
        with pytest.raises(ValueError, match='origin'):
            r.dipole(bad)


def test_fci_limit():
    mc = bench.reference(**bench.CASES['h4'])
    r = response(mc, order=2)
    assert abs(r.e_tot - mc.e_tot) < 1.e-10
    assert abs(r.make_rdm1(ao_repr=True) - mc.make_rdm1()).max() < 1.e-11
    assert abs(gradient(mc) - mc.nuc_grad_method().kernel()).max() < 1.e-10


@pytest.mark.parametrize('name, nfrozen', [('ch2', 1), ('sa', 0)])
def test_internal_rotations(name, nfrozen):
    mc = bench.reference(**bench.CASES[name])
    if name == 'sa':
        # Exactly degenerate virtual pairs are allowed.
        assert abs(np.diff(dcdcas2(mc).orbital_energies[1])).min() < 1.e-10
    kw = dict(order=2, nfrozen=nfrozen, difference_dedicated=False)
    r = response(mc, **kw)
    rng = np.random.default_rng(915)
    n, m = mc.ncore, mc.ncas
    sizes = (nfrozen, n-nfrozen, m, mc.mol.nao-n-m)
    q = [np.linalg.qr(rng.normal(size=(k, k)))[0] for k in sizes]
    mc.mo_coeff = mc.mo_coeff @ block_diag(*q)

    def rotate(ci):
        return fci.addons.transform_ci_for_orbital_rotation(ci, m, mc.nelecas, q[2])

    if isinstance(mc.ci, list):
        mc.ci = [rotate(v) for v in mc.ci]
    else:
        mc.ci = rotate(mc.ci)
    b = response(mc, **kw)
    assert abs(r.e_tot - b.e_tot) < 1.e-11
    assert abs(r.make_rdm1(True) - b.make_rdm1(True)).max() < 1.e-10
    assert abs(r.gradient() - b.gradient()).max() < 1.e-10


def test_orca_orders_and_final_energy():
    rows = list(orca.compare())
    assert len(rows) == 9
    assert max(abs(row[2]) for row in rows) < 1.e-8
    assert max(abs(row[-1]) for row in rows) < 8.e-8
    # Changing the bias changes the derivative beyond the finite-difference uncertainty.
    assert abs(rows[3][3] - rows[5][3]) > 5.e-6
    p = orca.load()['average']['points'][2]
    assert abs(p['final'] - np.mean(p['energies'][0])) < 1.e-9
    assert abs(p['final'] - p['energies'][2][0]) > .04
    scan = orca.load()['average']
    scan['points'][2]['orbital_norm'] = np.nan
    with pytest.raises(ValueError, match='inconsistent'):
        orca.differences('average', scan)


def test_stationarity_is_checked_independently():
    # Rotate an occupied core into a virtual orbital and re-diagonalize
    # the bare CAS. The CI equations are satisfied, the orbital ones are not.
    mc = bench.reference(**bench.CASES['ch2'])
    angle = .012
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    mc.mo_coeff[:, [0, -1]] = mc.mo_coeff[:, [0, -1]] @ rot
    _, _, mc.ci = mc.casci(mc.mo_coeff, eris=mc.ao2mo(mc.mo_coeff))
    assert mc.converged
    with pytest.raises(ValueError, match='not stationary'):
        response(mc)


def test_invalid_inputs():
    mc = bench.reference(**bench.CASES['ch2'])
    for options in [dict(order=-1), dict(nfrozen=-1), dict(nfrozen=.5), dict(nfrozen=50),
                    dict(device='auto'), dict(difference_dedicated='False'), dict(max_det=1),
                    dict(gap_tol=0.), dict(stationarity_tol=np.nan), dict(curvature_tol=np.inf)]:
        with pytest.raises(ValueError):
            response(mc, **options)
    with pytest.raises(TypeError, match='CASSCF'):
        response(mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas))
    with pytest.raises(ValueError, match='non-isolated'):
        response(mc, gap_tol=1.)
    with pytest.raises(ValueError, match='singular'):
        response(mc, curvature_tol=1.)
    for atoms in [(), (0, 0), (-1,), (True,), (3,)]:
        with pytest.raises(ValueError, match='atmlst'):
            gradient(mc, atmlst=atoms)
    for k, v, error in [('converged', False, ValueError), ('frozen', [0], NotImplementedError),
                        ('extrasym', np.arange(mc.mol.nao), NotImplementedError),
                        ('with_df', object(), NotImplementedError), ('max_memory', .001, MemoryError),
                        ('mo_coeff', mc.mo_coeff * 1j, ValueError),
                        ('ci', mc.ci * .9, ValueError)]:
        other = copy.copy(mc)
        setattr(other, k, v)
        with pytest.raises(error):
            response(other)
    mc.frozen = 0
    assert response(mc).diagnostics['negative_curvatures'] >= 0
    mc.mo_coeff[:, [0, 1]] = mc.mo_coeff[:, [1, 0]]
    with pytest.raises(ValueError, match='frozen core'):
        response(mc, nfrozen=1)
