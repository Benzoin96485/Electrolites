"""CASPT2-K total-energy derivative and normalized expectation."""
import copy
import json

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from benchmarks import caspt2k_reference as fixed
from benchmarks.caspt2k_response import CASES, Determinants, checkpoint, solve
from electrolites.caspt2k import CASPT2K


def gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.fixture(scope='module')
def triplet():
    return checkpoint()


@pytest.fixture(scope='module')
def dense(triplet):
    return Determinants(triplet)


def random_op(mc):
    s = mc.mol.intor_symmetric('int1e_ovlp')
    r = np.random.default_rng(17).normal(size=s.shape)
    return .5*(r + r.T)


@pytest.mark.parametrize('options', CASES)
def test_determinants(triplet, dense, options):
    pt = solve(triplet, **options)
    p = pt.fixed_reference_properties()
    op = random_op(triplet)
    expected = dense.field(op, **options)[-1]
    assert abs(p.one_body(op, ao_repr=True)-expected) < 1.e-9
    e2, state = dense.energy(**options, state=True)
    assert abs(e2-pt.e_corr) < 1.e-10
    approx = p.one_body(op, ao_repr=True, kind='expectation')
    direct = np.vdot(state, dense.sp.apply_1e(dense.mo.T @ op @ dense.mo, state))
    assert abs(approx-direct) < 1.e-10
    assert abs(approx-expected) > 1.e-5


def test_constant_potential_and_dipole(triplet, dense):
    p = solve(triplet).fixed_reference_properties()
    mol = triplet.mol
    overlap = mol.intor_symmetric('int1e_ovlp')
    field = mol.intor_symmetric('int1e_r', comp=3)
    delta = dense.field(overlap)[-1]-mol.nelectron
    assert abs(delta-8.7343689e-5) < 1.e-10
    assert abs(p.trace_defect-delta) < 1.e-10
    assert abs(p.one_body(overlap, ao_repr=True)-mol.nelectron-delta) < 1.e-10
    nuclear = mol.atom_charges() @ mol.atom_coords()
    dip = nuclear - np.array([dense.field(o)[-1] for o in field])
    np.testing.assert_allclose(p.dipole(), dip, atol=1.e-10, rtol=0.)
    x = np.array([.1, -.3, .2])
    np.testing.assert_allclose(p.dipole(x)-dip, delta*x, atol=1.e-10, rtol=0.)
    for kind in ('reference', 'expectation'):
        np.testing.assert_allclose(p.dipole(x, kind=kind), p.dipole(kind=kind), atol=1.e-10)
        assert abs(np.trace(p.make_rdm1(kind=kind))-mol.nelectron) < 1.e-10


def compare_fields(mc, **options):
    """Rerun the actual energy including canonicalization and both fits."""
    obj = solve(mc, **options)
    p = obj.fixed_reference_properties()
    op = random_op(mc)
    h = mc.get_hcore()

    def energy(t):
        changed = copy.copy(mc)
        changed.get_hcore = lambda *args: h+t*op
        return solve(changed, **options).e_corr

    def fd(step):
        return (energy(step) - energy(-step))/(2.*step)

    ref = p.one_body(op, ao_repr=True, kind='reference')
    val = p.one_body(op, ao_repr=True)-ref
    estimate = (4*fd(2.e-5)-fd(4.e-5))/3
    assert abs(val-estimate) < 2.e-8
    return p


@pytest.mark.parametrize('basis', ['natural', 'reference', 'canonical'])
def test_fit_axis_response(basis):
    p = compare_fields(checkpoint('ch4'), active_basis=basis, treg=.10)
    assert np.isfinite(p.trace_defect)


def test_frozen_df_response(triplet):
    compare_fields(triplet, nfrozen=1, density_fit=True, auxbasis='weigend', imag_shift=.17)


def excited_singlet():
    mc = checkpoint('ch4')
    mc.fcisolver = fci.direct_spin0.FCISolver(mc.mol)
    mc.fcisolver.nroots = 2
    mc.fcisolver.conv_tol = 1.e-13
    mc.kernel(mc.mo_coeff)
    assert mc.converged
    return mc


def test_excited_singlet():
    mc = excited_singlet()
    p = compare_fields(mc, root=1, shift=.2, imag_shift=.15)
    pt = solve(mc, root=1, shift=.2, imag_shift=.15)
    # B and F drop positive directions in the repeated-index metric.
    # At fixed rank, its projected subspace still moves with the field.
    f = pt.fixed_reference_properties(fixed_space=True)
    op = random_op(mc)
    change = p.one_body(op, ao_repr=True)-f.one_body(op, ao_repr=True)
    assert abs(change-1.54142e-7) < 1.e-10
    np.testing.assert_allclose(p.make_rdm1(True, kind='reference'),
                               mc.make_rdm1(ci=mc.ci[1]), atol=1.e-10)


def test_no_external():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2).run()
    p = solve(mc).fixed_reference_properties()
    assert p.norm == 0 and p.trace_defect == 0
    np.testing.assert_allclose(p.make_rdm1(True), mc.make_rdm1(), atol=1.e-12)
    np.testing.assert_allclose(p.dipole(), np.zeros(3), atol=1.e-12)


def test_truncated_pair_spaces():
    compare_fields(checkpoint('ch4'), thresh=.02, active_basis='canonical')


def test_charged_origin():
    mol = gto.M(atom='He 0 0 0; H 0 0 .78', basis='sto-3g', charge=1, verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 1, 2).run()
    p = compare_fields(mc)
    x = np.array([.7, .25, -.12])
    np.testing.assert_allclose(p.dipole(x)-p.dipole(), (p.trace_defect-1.)*x, atol=1.e-10)


def test_trace_unregularized():
    case = next(c for key, _, c, _ in fixed.cases() if key == 'ch2_sto')
    mc = fixed.reference(case, json.loads(fixed.ARCHIVE.read_text())['ch2_sto']['columns'])
    p = compare_fields(mc, treg=0., active_basis='canonical')
    assert abs(p.trace_defect) < 1.e-10


def test_state_and_inputs(triplet):
    with pytest.raises(ValueError, match='converge'):
        CASPT2K(triplet).fixed_reference_properties()
    with pytest.raises(ValueError, match='fixed_space'):
        solve(triplet, metric='molcas').fixed_reference_properties()
    with pytest.raises(ValueError, match='store'):
        solve(triplet, h_class='blocks').fixed_reference_properties()
    pt = solve(triplet, shift=.2, conv_tol=1.e-6)
    x = [a.copy() for a in pt.amplitudes]
    previous = (pt.e_corr, pt.cycles, pt.residual_norm, pt.converged)
    p = pt.fixed_reference_properties()
    assert previous == (pt.e_corr, pt.cycles, pt.residual_norm, pt.converged)
    for a, b in zip(pt.amplitudes, x):
        np.testing.assert_array_equal(a, b)
    pt.shift = .1
    with pytest.raises(ValueError, match='current settings'):
        pt.fixed_reference_properties()
    with pytest.raises(ValueError, match='kind'):
        p.make_rdm1(kind='relaxed')
    with pytest.raises(ValueError, match='three-vector'):
        p.dipole([1., 2.])
    with pytest.raises(ValueError, match='symmetric'):
        p.one_body(np.ones(3))
    with pytest.raises(ValueError, match='symmetric'):
        p.one_body(np.triu(p.make_rdm1()))
    with pytest.raises(ValueError, match='finite'):
        p.dipole([1., 2., np.nan])
    with pytest.raises(NotImplementedError, match='real'):
        p.one_body(1j * p.make_rdm1())
    dm = p.make_rdm1()
    dm[:] = 0.
    assert np.trace(p.make_rdm1()) > 7.
    r = triplet.mol.intor_symmetric('int1e_r', comp=3)
    c = pt.mo_coeff
    np.testing.assert_allclose(p.one_body(c.T @ r @ c), p.one_body(r, ao_repr=True),
                               atol=1.e-10, rtol=0.)


@pytest.mark.skipif(not gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('options', [{}, {'shift': .15, 'imag_shift': .27},
                                     {'root': 1, 'shift': .20, 'imag_shift': .15},
                                     {'density_fit': True, 'auxbasis': 'weigend', 'nfrozen': 1}])
def test_gpu(triplet, options):
    ref = excited_singlet() if options.get('root') else triplet
    cpu, dev = [solve(ref, b, **options).fixed_reference_properties()
                for b in ('cpu', 'gpu')]
    for name in ('reference', 'derivative', 'expectation'):
        np.testing.assert_allclose(cpu.make_rdm1(True, kind=name),
                                   dev.make_rdm1(True, kind=name), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(cpu.dipole(), dev.dipole(), atol=1.e-9, rtol=0.)
