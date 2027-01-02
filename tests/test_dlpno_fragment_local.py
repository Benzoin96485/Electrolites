"""On-demand RI energies and derivatives with fragment-specific pair selections."""
import numpy as np
import pytest
from pyscf import scf

from benchmarks import dlpno_fragment_gradient as rhf
from benchmarks import dlpno_fragment_triples as triples
from benchmarks.dlpno_fragment_local import check, field
from electrolites import dlpno_field
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.setup import SparsePairIndex


def device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('driver', ['local_cpu', 'local_gpu'])
@pytest.mark.parametrize('case,level', [('trimer', 'mp2'), ('gross', 'mp2'), ('water_h2', 'mp2'),
                                        ('ccsd', 'ccsd'), ('mixed', 't0'), ('exclude', 't1'),
                                        ('gross', 't0'), ('close', 't1')])
def test_zero_support_limit(driver, case, level):
    gpu = driver == 'local_gpu'
    if gpu:
        device()
    order = level if level.startswith('t') else None
    mol, opts = (triples if order else rhf).problem(case)
    ref = (triples.solve(mol, opts, level=order) if order
           else rhf.solve(mol, opts, ccsd=level == 'ccsd'))
    local = dict(opts, lmo_cut=0., pao_cut=0., pao_screen='component')
    parent = rhf.from_scf(ref.mf, local, driver=driver, ccsd=level != 'mp2', triples=order)
    s = field.solver(parent)
    assert isinstance(s.pl.ij, SparsePairIndex)
    assert rhf.topology(s) == rhf.topology(ref)
    assert abs(parent.e['tot']-ref.e['tot']) < 2.e-9
    if gpu:
        assert abs(parent.fragment_energies.e_tot-ref.e['tot']) < 2.e-9
    a, b = ref.fragment_plan, s.fragment_plan
    assert a.pair_terms.keys() == b.pair_terms.keys()
    for key in a.pair_terms:
        np.testing.assert_allclose(a.pair_terms[key], b.pair_terms[key], atol=2.e-9, rtol=0.)
    if order:
        targets = triples.targets(a)
        assert targets == triples.targets(b)
        np.testing.assert_allclose(triples.energies(ref, targets), triples.energies(parent, targets),
                                   atol=2.e-9, rtol=0.)
    atoms = [2, 0]
    g = ref.nuc_grad_method(method='adjoint').kernel(atmlst=atoms)
    backend = dict(backend='cupy', ri_backend='gpu') if gpu else {}
    result = parent.nuc_grad_method(**backend).kernel(atmlst=atoms)
    np.testing.assert_allclose(result, g, atol=2.e-8, rtol=0.)


@pytest.mark.parametrize('driver', ['local_cpu', 'local_gpu'])
def test_cut_support_slopes(driver):
    if driver == 'local_gpu':
        device()
    result = check('trimer', 'mp2', driver=driver)
    assert min(result['dropped'].values()) > 0
    for key in ('geometry', 'ao'):
        assert np.max(result[key]['error']) < 3.e-7


def test_reject_mismatched_support_and_pairs():
    mol, opts = rhf.problem('trimer')
    parent = rhf.solve(mol, dict(opts, lmo_cut=.025, pao_cut=.025), driver='local_cpu')
    with pytest.raises(ValueError, match='adjoint'):
        parent.nuc_grad_method(method='direct')
    with pytest.raises(ValueError, match='supports differ'):
        parent.nuc_grad_method(lmo_cut=0.).kernel()
    with pytest.raises(ValueError, match='local field'):
        dlpno_field.kernel(parent, integral_backend='dense')
    parent.pl.ij.entries.popitem()
    with pytest.raises(RuntimeError, match='pair selection'):
        parent.nuc_grad_method().kernel()


def test_hierarchical_tail_requires_global_pair_thresholds():
    mol, opts = rhf.problem('trimer')
    s = LocalDLPNO(scf.RHF(mol).run(), triples=None, dipole_tail_options={}, **opts)
    s.stop_after = 'mp2'
    with pytest.raises(NotImplementedError, match='explicit dipole'):
        s.kernel()


@pytest.mark.parametrize('driver', ['local_cpu', 'local_gpu'])
def test_all_hf_and_independent_singles(driver):
    if driver == 'local_gpu':
        device()
    mol, options = rhf.problem('trimer')
    opts = dict(options, pair_levels={(i, j): 'hf' for i in range(3) for j in range(i, 3)})
    empty = rhf.solve(mol, opts, driver=driver)
    s = field.solver(empty)
    assert len(s.pl) == 0
    assert s.e['tot'] == pytest.approx(s.mf.e_tot, abs=1.e-12, rel=0.)
    np.testing.assert_allclose(empty.nuc_grad_method().kernel(), s.mf.nuc_grad_method().kernel(),
                               atol=2.e-8, rtol=0.)
    mol, opts = triples.problem('gross')
    opts.update(cc_singles_scale=.03)
    ref = rhf.solve(mol, opts, ccsd=True)
    obj = rhf.solve(mol, dict(opts, lmo_cut=0., pao_cut=0., pao_screen='component'),
                    ccsd=True, driver=driver)
    assert abs(obj.e['tot']-ref.e['tot']) < 2.e-9
    with pytest.raises(NotImplementedError, match='singles'):
        obj.nuc_grad_method()


def test_gpu_local_guards():
    device()
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

    mol, opts = rhf.problem('ccsd')
    mf = scf.RHF(mol).run()
    with pytest.raises(NotImplementedError, match='LED'):
        DLPNO_CCSD_T(mf, integral_backend='local', led=True, **opts)
    model = DLPNO_CCSD_T(mf, integral_backend='local', triples=None, **opts)
    with pytest.raises(ValueError, match='adjoint'):
        model.nuc_grad_method(method='direct')
