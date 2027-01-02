"""Energy derivatives for relaxed, exact-integral CASPT2-K."""
import numpy as np
import pytest
from pyscf import gto, mcscf, scf

from benchmarks import fic_nevpt_eri as two
from benchmarks import fic_nevpt_relax as one
from benchmarks.caspt2k_orbitals import CASES, check, determinants, molecule
from benchmarks.caspt2k_response import solve
from electrolites import mrpt2_ref as det
from electrolites.caspt2k import CASPT2K


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name', list(CASES))
def test_reoptimized_fields(name):
    mc = molecule(name)
    reference, options = CASES[name]
    pt = solve(mc, **options)
    d = pt.integral_derivatives(reference)
    assert abs(pt.e_tot-determinants(mc, options)[0]) < 1.e-9
    fixed = pt.casci_properties()
    np.testing.assert_allclose(fixed.make_rdm1(kind='expectation'),
                               d.make_rdm1(kind='expectation'), atol=1.e-10, rtol=0.)
    assert abs(d.trace_defect-fixed.trace_defect) < 1.e-10
    assert abs(np.trace(d.make_rdm1())-mc.mol.nelectron-d.trace_defect) < 1.e-10
    fields = [('two', two.operator(mc), .00005)]
    if reference == 'casci':
        np.testing.assert_allclose(fixed.make_rdm1(), d.make_rdm1(), atol=1.e-10)
        assert d.orbital_gap is None
        with pytest.raises(ValueError, match='orbital response'):
            d.nuclear_gradient()
    else:
        assert d.orbital_gap > 1.e-3
        assert np.linalg.norm(d.dipole()-fixed.dipole()) > 1.e-3
        parts = d.nuclear_gradient(components=True)
        grad = parts.pop('total')
        assert set(parts) == {'one_body', 'two_body', 'pulay', 'nuclear'}
        np.testing.assert_allclose(sum(parts.values()), grad, atol=1.e-12)
        assert np.linalg.norm(grad.sum(0)) < 1.e-9
        assert np.linalg.norm(np.cross(mc.mol.atom_coords(), grad).sum(0)) < 1.e-9
        direction = np.random.default_rng(42).normal(size=grad.shape)
        fields += [('one', one.external_operator(mc), .0002),
                   ('coord', direction/np.linalg.norm(direction), .002)]
    for kind, op, step in fields:
        _, errors, overlap = check(mc, reference, options, pt, d, kind, op, step)
        assert abs(errors[-1]) < 5.e-9
        assert overlap > .99
    if 'shift' not in options:
        # With no dimensional level shift, the energy is homogeneous
        # of degree one in the full electronic Hamiltonian.
        h, g = mc.get_hcore(), mc.mol.intor('int2e', aosym='s1')
        scale = d.one_body(h, ao_repr=True) + d.two_body(g, ao_repr=True)
        assert abs(scale + mc.energy_nuc()-pt.e_tot) < 1.e-9


def test_pair_identity():
    # No regularization. The constant pair perturbation changes the
    # zeroth-order gaps even though the CAS vector stays fixed.
    mc = molecule('beh2')
    options = dict(nfrozen=1, active_basis='natural', treg=0.)
    pt = solve(mc, **options)
    d = pt.integral_derivatives('rhf')
    value, err, _ = check(mc, 'rhf', options, pt, d, 'two', two.operator(mc, shift=True), .0002)
    assert abs(err[-1]) < 5.e-9
    r = det.Reference(mc.mol, mc.mo_coeff, mc.ci, mc.ncore-1, mc.ncas, mc.nelecas, 1)
    s, b, v = r.build('caspt2k', treg=0.)
    vectors = r.vectors()
    ne = mc.mol.nelectron
    slope = ne*(ne-1)/2
    for k in det.CLASSES:
        selected = {j: a if j == k else np.zeros_like(a) for j, a in vectors.items()}
        y = det.first_order(s, b, v, selected, thresh=1.e-6, scaled=False)
        slope += (1. if k in 'ACD' else 2.)*(y @ y)
        if k == 'D':
            # The D block retains the ordinary active Fock operator.
            a = slice(r.ncore, r.ncore+r.ncas)
            f = np.zeros_like(r.fock)
            f[a, a] = -.5*r.dm1[a, a]
            fy = r.full_space().apply_1e(f, y.reshape(r.c0.shape))
            slope += fy.ravel() @ y - (y @ y)*np.sum(f*r.dm1)
    assert abs(slope-value) < 1.e-10
    assert value > ne*(ne-1)/2 + .01
    assert abs(d.trace_defect) < 1.e-10


def test_no_frozen_core_uncoupled():
    mc = molecule('beh2')
    options = dict(nfrozen=0, active_basis='natural', coupled=False)
    pt = solve(mc, **options)
    d = pt.integral_derivatives('rhf')
    op = two.operator(mc)
    value, err, _ = check(mc, 'rhf', options, pt, d, 'two', op, .00005)
    assert abs(err[-1]) < 5.e-9
    c = pt.mo_coeff
    mo = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, op, optimize=True)
    np.testing.assert_allclose(d.two_body([mo, -mo]), [value, -value], atol=1.e-11, rtol=0.)
    g = d.eri_density()
    for order in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]:
        np.testing.assert_allclose(g, g.transpose(order), atol=1.e-11)
    g.fill(0.)
    assert abs(d.two_body(mo)-value) < 1.e-11


def test_full_cas():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    mc = mcscf.CASCI(mf, 2, 2).run()
    d = solve(mc, active_basis='natural').integral_derivatives('rhf')
    assert abs(d.two_body(two.operator(mc, shift=True), ao_repr=True)-1.) < 1.e-10
    np.testing.assert_allclose(d.nuclear_gradient(), mc.nuc_grad_method().kernel(),
                               atol=1.e-10, rtol=0.)


def test_guards():
    mc = molecule('beh2')
    with pytest.raises(ValueError, match='converge'):
        CASPT2K(mc).integral_derivatives()
    with pytest.raises(NotImplementedError, match='exact'):
        solve(mc, density_fit=True, auxbasis='weigend').integral_derivatives()
    with pytest.raises(ValueError, match='active_basis'):
        solve(mc).integral_derivatives('rhf')
    pt = solve(mc, active_basis='natural')
    with pytest.raises(ValueError, match='reference'):
        pt.integral_derivatives('rohf')
    with pytest.raises(ValueError, match='single-state CASSCF'):
        pt.integral_derivatives('casscf')
    with pytest.raises(MemoryError, match='pair response'):
        pt.integral_derivatives('rhf', max_memory=.01)
    d = pt.integral_derivatives('rhf')
    op = two.operator(mc)
    op[0, 0, 0, 1] += 1.
    for bad in (op, op[0]):
        with pytest.raises(ValueError, match='eightfold'):
            d.two_body(bad)
    with pytest.raises(NotImplementedError, match='real'):
        d.two_body(op*1j)
    with pytest.raises(ValueError, match='finite'):
        d.two_body(np.nan*op)
    mc._scf.converged = False
    with pytest.raises(ValueError, match='converged'):
        d.nuclear_gradient()


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name', ['ch2', 'water', 'beh2-casscf', 'nh2'])
def test_gpu(name):
    mc = molecule(name)
    reference, options = CASES[name]
    cpu, gpu = [solve(mc, backend, **options).integral_derivatives(reference)
                for backend in ('cpu', 'gpu')]
    np.testing.assert_allclose(cpu.make_rdm1(True), gpu.make_rdm1(True), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(cpu.eri_density(True), gpu.eri_density(True), atol=1.e-9, rtol=0.)
    if reference != 'casci':
        np.testing.assert_allclose(cpu.nuclear_gradient(), gpu.nuclear_gradient(),
                                   atol=1.e-9, rtol=0.)
