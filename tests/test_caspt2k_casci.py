"""One-electron CASPT2-K response with a moving CASCI reference."""
import numpy as np
import pytest
from pyscf import gto, mcscf, scf

from benchmarks.caspt2k_casci import CASES, finite_field, random_op, reference
from benchmarks.caspt2k_response import checkpoint, solve
from electrolites.caspt2k import CASPT2K


def gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name, options', CASES)
def test_recomputed_states(name, options):
    mc = reference(checkpoint(name), options.get('root', 0))
    pt = solve(mc, **options)
    p = pt.casci_properties()
    fixed = pt.fixed_reference_properties()
    op = random_op(mc)
    expected = finite_field(mc, op, **options)[-1]
    assert abs(p.one_body(op, ao_repr=True)-expected) < 5.e-9
    assert abs(fixed.one_body(op, ao_repr=True)-expected) > 1.e-3
    assert abs(p.trace_defect-fixed.trace_defect) < 1.e-10
    assert abs(np.vdot(pt.ci, p.ci_multiplier)) < 1.e-10
    assert p.casci_gap > .05 and p.metric_margin > 1.e-8
    for kind in ('reference', 'expectation'):
        np.testing.assert_allclose(p.make_rdm1(kind=kind), fixed.make_rdm1(kind=kind),
                                   atol=1.e-11, rtol=0.)


def test_dipole():
    mc = reference(checkpoint(), 0)
    pt = solve(mc, active_basis='natural', shift=.1, imag_shift=.14)
    p = pt.casci_properties()
    nuclear = mc.mol.atom_charges() @ mc.mol.atom_coords()
    r = mc.mol.intor_symmetric('int1e_r', comp=3)
    values = [finite_field(mc, op, active_basis='natural', shift=.1, imag_shift=.14)[-1]
              for op in r]
    np.testing.assert_allclose(p.dipole(), nuclear-values, atol=5.e-9, rtol=0.)


def test_density_fitting():
    mc = reference(checkpoint().density_fit(auxbasis='weigend'), 0)
    p = solve(mc).casci_properties()
    op = random_op(mc)
    assert abs(p.one_body(op, ao_repr=True)-finite_field(mc, op)[-1]) < 5.e-9


def test_truncated_metric():
    mc = reference(checkpoint('ch4'), 0)
    pt = solve(mc, thresh=.02, active_basis='natural')
    op = random_op(mc)
    p = pt.casci_properties()
    target = finite_field(mc, op, thresh=.02, active_basis='natural')[-1]
    assert abs(p.one_body(op, ao_repr=True)-target) < 5.e-9


def test_full_cas_and_one_configuration():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    for n in (1, 2):
        mc = mcscf.CASCI(mf, n, 2).run()
        pt = solve(mc)
        p = pt.casci_properties()
        np.testing.assert_allclose(p.make_rdm1(), pt.fixed_reference_properties().make_rdm1(),
                                   atol=1.e-10)
        assert np.linalg.norm(p.ci_multiplier) < 1.e-12
        if n == 1:
            assert p.casci_gap == np.inf
        else:
            assert p.metric_margin == np.inf


def test_guards():
    mc = reference(checkpoint(), 0)
    with pytest.raises(ValueError, match='converge'):
        CASPT2K(mc).casci_properties()
    pt = solve(mc)
    for key in ('gap_tol', 'metric_tol', 'max_memory'):
        for bad in (True, np.nan, -1.):
            with pytest.raises(ValueError, match='positive'):
                pt.casci_properties(**{key: bad})
    with pytest.raises(MemoryError, match='max_memory'):
        pt.casci_properties(max_memory=.1)
    with pytest.raises(ValueError, match='same-spin'):
        pt.casci_properties(gap_tol=1.)
    with pytest.raises(ValueError, match='cutoff'):
        pt.casci_properties(metric_tol=1.e-3)
    with pytest.raises(ValueError, match='unscaled'):
        solve(mc, metric='molcas').casci_properties()
    with pytest.raises(ValueError, match='CASCI eigenstate'):
        solve(mc, density_fit=True, auxbasis='weigend').casci_properties()


@pytest.mark.skipif(not gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, options', [CASES[0], CASES[-1], ('ch2', {'nfrozen': 1})])
def test_gpu(name, options):
    mc = reference(checkpoint(name), options.get('root', 0))
    host, device = [solve(mc, backend, **options).casci_properties()
                    for backend in ('cpu', 'gpu')]
    np.testing.assert_allclose(host.make_rdm1(True), device.make_rdm1(True), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(host.dipole(), device.dipole(), atol=1.e-9, rtol=0.)
