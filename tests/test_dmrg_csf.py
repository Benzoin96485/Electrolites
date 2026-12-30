"""Check the spin paths independently of the optional block2 worker."""
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from itertools import product
from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf

from electrolites import dmrg

pytest.importorskip('numba')
cs = import_module('electrolites.dmrg_csf')
selected = import_module('electrolites.selected_ci')


def _paths(n, count, spin):
    for path in product(range(4), repeat=n):
        if sum((0, 1, 1, 2)[p] for p in path) != count:
            continue
        j = spin + np.cumsum([(0, 1, -1, 0)[p] for p in path])
        if j.min() >= 0 and j[-1] == 0:
            yield path


@pytest.mark.parametrize('spin,ms', [(0, 0), (2, 0), (2, -2), (3, 1), (3, 3)])
def test_coupling_basis(spin, ms):
    # All physical spin functions in a fixed M sector, including
    # non-highest weights and several paths per spatial occupation.
    n = 4
    count = 4 - spin % 2
    ne = (count + ms)//2, (count - ms)//2
    paths = np.array(list(_paths(n, count, spin)), np.uint8)
    u, v = (count + spin)//2, (count - spin)//2
    dim = comb(n, u)*comb(n, v) - (comb(n, u + 1)*comb(n, v - 1) if v else 0)
    assert len(paths) == dim
    basis = []
    for c in np.eye(dim):
        vec, _ = cs._expand_paths(paths, c, n, ne, spin, 100)
        assert vec.dets == vec.dets.spin_complete()
        w = selected.to_fci(vec, n, ne)
        ss = fci.spin_op.contract_ss(w, n, ne)
        assert_allclose(ss, spin*(spin+2)/4 * w, atol=1.e-13)
        basis.append(w.ravel())
    basis = np.array(basis)
    assert_allclose(basis @ basis.T, np.eye(dim), atol=1.e-13)


def test_singlet_signs_and_size_guard():
    # Alpha on the second site introduces a Fermi permutation which
    # cancels the minus sign of the singlet spin function.
    paths = np.array([[1, 2]], np.uint8)
    a = np.ones(1)
    v, groups = cs._expand_paths(paths, a, 2, (1, 1), 0, 2)
    assert groups == 1
    assert_allclose(selected.to_fci(v, 2, (1, 1)), [[0., 2**-.5], [2**-.5, 0.]], atol=1.e-14)
    with pytest.raises(MemoryError, match='spin completion'):
        cs._expand_paths(paths, a, 2, (1, 1), 0, 1)
    with pytest.raises(ArithmeticError, match='spin sector'):
        cs._expand_paths(paths[:, ::-1], a, 2, (1, 1), 0, 2)
    with pytest.raises(ArithmeticError, match='occupation'):
        cs._expand_paths(paths + 2, a, 2, (1, 1), 0, 2)
    with pytest.raises(ArithmeticError, match='weight'):
        cs._expand_paths(np.vstack([paths, paths]), np.ones(2), 2, (1, 1), 0, 2)


def test_adaptive_tree_bound():
    from electrolites._dmrg_worker import _csf

    class Probe:
        def __init__(self, amplitudes):
            self.c = np.asarray(amplitudes, float)
            self.c /= np.linalg.norm(self.c)
            self.visited = []

        def get_csf_coefficients(self, ket, cutoff, iprint):
            self.visited.append(cutoff)
            sel = abs(self.c) >= cutoff
            return np.flatnonzero(sel), self.c[sel]

    cfg = dict(max_csf=4, dimension=100, cutoff=.001)
    sparse = Probe([1., .04, -.002, 1e-4])
    result = _csf(sparse, None, cfg)
    assert len(sparse.visited) > 1 and sparse.visited[-1] == .001
    assert_allclose(result['coeff'], sparse.c[:3])
    dense = Probe(np.ones(100))
    assert _csf(dense, None, cfg)['limited']
    assert dense.visited == [.5]


requires_block2 = pytest.mark.skipif(find_spec('pyblock2') is None, reason='optional block2')


def _mps(n=4, roots=1, df=False):
    from benchmarks.dmrg_orca import geometry

    mol = gto.M(atom=geometry(n+2), basis='6-31g', spin=n % 2, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    assert mf.converged
    mc = mcscf.CASCI(mf, n, n)
    if df:
        mc = mc.density_fit(auxbasis='def2-universal-jkfit')
    mc.fcisolver = dmrg.DMRGCI(mol, nroots=roots, bond_dim=64, max_memory=512,
                               davidson_tol=1.e-18)
    mc.canonicalization = False
    mc.kernel()
    assert mc.converged
    return mc


@requires_block2
@pytest.mark.parametrize('n', [3, 4])
def test_same_batch_root_phases_and_transitions(n):
    mc = _mps(n, 2)
    bra, ket = mc.ci
    solver = mc.fcisolver
    ci = selected.SelectedCI()
    a, b = [cs.project(solver, st, cutoff=1.e-12, max_discarded=1.e-10)
            for st in (bra, replace(ket, phase=-1))]
    for p in (a, b):
        assert p.discarded_weight < 1.e-12
        assert max(p.dm1_error, p.dm2_error, abs(p.energy_shift)) < 1.e-10
        assert p.nconfig <= p.ncsf <= p.ndet
    args = n, mc.nelecas
    tx = solver.trans_rdm12(bra, ket, *args)
    for x, y in zip(ci.trans_rdm12(a.vector, b.vector, *args), tx):
        assert_allclose(x, -y, atol=2.e-10, rtol=0.)
    # No mutation of the stored MPS during extraction.
    assert_allclose(solver.overlap(bra, bra), 1., atol=1.e-12)
    assert_allclose(solver.overlap(bra, ket), 0., atol=1.e-12)


@requires_block2
@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('n,df,root', [(3, True, 1), (4, False, 0)])
def test_all_classes_against_dense_dmrg(backend, n, df, root):
    if backend == 'gpu':
        cp = pytest.importorskip('cupy')
        if not cp.is_available():
            pytest.skip('CUDA device required')
    mc = _mps(n, 1 + root, df)
    base = cs.DMRGNEVPT2(mc, root=root)
    pt = cs.DMRGCSFNEVPT2(mc, root=root, cutoff=1.e-12, backend=backend)
    base.kernel()
    pt.kernel()
    assert pt.converged and pt.ndet == pt.projection.ndet
    assert pt.n_interacting >= pt.ndet
    assert abs(pt.e_ref - pt.e_mps) < 1.e-10
    for attr in ('e_class', 'e_class_sc'):
        a, b = getattr(base, attr), getattr(pt, attr)
        assert len(a) == 8 and a.keys() == b.keys()
        for key in a:
            assert_allclose(a[key], b[key], atol=1.e-9, rtol=0., err_msg=key)


@requires_block2
def test_cutoff_stale_reference_and_guardrails():
    mc = _mps()
    solver, state = mc.fcisolver, mc.ci
    for kwargs in [dict(cutoff=x) for x in (-1, 0, True, 1., np.inf, np.nan)] + [
        dict(max_det=x) for x in (True, .5, 0)] + [dict(max_discarded=1.)]:
        with pytest.raises(ValueError):
            cs.project(solver, state, **kwargs)
    with pytest.raises(ValueError, match='converge'):
        cs.project(solver, replace(state, converged=False))
    with pytest.raises(MemoryError, match='max_det'):
        cs.project(solver, state, max_det=1, cutoff=1.e-6)
    with pytest.raises(ValueError, match='no CSF'):
        cs.project(solver, state, cutoff=.999999)
    with pytest.raises(ValueError, match='discarded weight'):
        cs.project(solver, state, cutoff=.05, max_discarded=1.e-10)
    pt = cs.DMRGCSFNEVPT2(mc, cutoff=.05, max_discarded=.5)
    pt.kernel()
    assert 0 < pt.projection.discarded_weight < .5
    assert pt.projection.ndet < 36
    assert pt.projection.energy_shift > 1.e-6
    assert_allclose(pt.e_ref, pt.e_mps+pt.projection.energy_shift, atol=1.e-11, rtol=0.)
    # The projection is no longer an eigenvector. Contract the same
    # unoptimized state as a dense determinant vector, including its
    # energy and the full active Hamiltonian action.
    from electrolites.fic_nevpt2_gpu import FICNEVPT2
    full = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
    full.mo_coeff = mc.mo_coeff.copy()
    full.ci = selected.to_fci(pt.ci, mc.ncas, mc.nelecas)
    h, core = full.get_h1eff()
    full.e_tot = core + fci.direct_spin1.energy(h, full.get_h2eff(), full.ci,
                                               mc.ncas, mc.nelecas)
    base = FICNEVPT2(full, backend='cpu')
    base.spin_project = base.canonical_active = False
    base.kernel()
    assert_allclose([pt.e_ref, pt.e_tot, pt.e_tot_sc],
                    [base.e_ref, base.e_tot, base.e_tot_sc], atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='together'):
        pt.kernel(ci=mc.ci)
    pt.rank = 'reduced'
    with pytest.raises(ValueError, match='Dyall action'):
        pt.kernel()
    pt.rank = 'full'
    mc.mo_coeff[:, 1] *= -1
    with pytest.raises(ValueError, match='orbitals or integrals'):
        pt.kernel()
    assert not pt.converged
