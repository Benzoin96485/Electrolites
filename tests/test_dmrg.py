"""Optional SU(2) block2 solver against independent, spin-pure PySCF roots."""
from importlib.util import find_spec

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf

from electrolites.dmrg import DMRGCI, MPS, _products

requires_block2 = pytest.mark.skipif(find_spec('pyblock2') is None,
                                     reason='optional block2 package not installed')


def _reference(n, spin, nroots):
    atom = [('H', (.1*(-1)**i, .2*(i % 2), i*(1.+.01*i))) for i in range(n)]
    mol = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    mc = mcscf.CASCI(mf, n, n)
    if not spin:
        mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.nroots = nroots
    mc.kernel()
    assert mc.converged
    return mc


@requires_block2
@pytest.mark.parametrize('n,spin,nroots', [(2, 0, 2), (3, 1, 2), (4, 2, 1)])
def test_casci_roots_and_transitions(n, spin, nroots, tmp_path):
    exact = _reference(n, spin, nroots)
    mc = mcscf.CASCI(exact._scf, n, n)
    solver = mc.fcisolver = DMRGCI(mc.mol, nroots=nroots, bond_dim=32,
                                   max_memory=384, scratch=tmp_path)
    mc.kernel()
    assert mc.converged and solver.converged
    assert_allclose(mc.e_tot, exact.e_tot, rtol=0, atol=1e-10)
    states = [mc.ci] if nroots == 1 else mc.ci
    controls = [exact.ci] if nroots == 1 else exact.ci
    ne = mc.nelecas
    for i, a in enumerate(states):
        assert isinstance(a, MPS) and a.root == i and a.converged
        assert_allclose(solver.spin_square(a, n, ne),
                        (spin*(spin+2)/4, spin+1), atol=1e-11, rtol=0)
        for j, b in enumerate(states):
            ci, cj = controls[i], controls[j]
            one, two = fci.direct_spin1.trans_rdm12(ci, cj, n, ne)
            da, db = fci.direct_spin1.trans_rdm1s(ci, cj, n, ne)
            d1, d2 = solver.trans_rdm12(a, b, n, ne)
            phase = np.sign(np.vdot(d2, two))
            assert phase != 0
            assert_allclose(d1, phase*one, atol=1e-9, rtol=0)
            assert_allclose(d2, phase*two, atol=1e-9, rtol=0)
            assert_allclose(solver.trans_rdm1s(a, b, n, ne),
                            phase*np.array([da, db]), atol=1e-9, rtol=0)
            raw = fci.direct_spin1.trans_rdm12(ci, cj, n, ne, reorder=False)[1]
            assert_allclose(solver.trans_rdm12(a, b, n, ne, reorder=False)[1],
                            phase*raw, atol=1e-9, rtol=0)


def test_unitary_generator_products():
    n, ne = 4, (2, 2)
    v = np.random.default_rng(36).normal(size=(6, 6))
    v /= np.linalg.norm(v)
    dm = fci.direct_spin1.make_rdm1234(v, n, ne)
    raw = fci.direct_spin1.make_rdm1234(v, n, ne, reorder=False)
    _products(dm)
    for actual, ref in zip(dm, raw):
        assert_allclose(actual, ref, atol=2e-12, rtol=0)


def test_parameter_validation_precedes_driver():
    h = np.eye(4)
    g = np.zeros((4,)*4)
    for args, exception in [
            (dict(spin=1), ValueError), (dict(nroots=21), ValueError),
            (dict(weights=[0]), ValueError), (dict(max_memory=2), MemoryError),
            (dict(noises=[.1]), ValueError), (dict(max_cycle=3), ValueError)]:
        with pytest.raises(exception):
            DMRGCI(**args).kernel(h, g, 4, 4)
    with pytest.raises(ValueError, match='symmetric'):
        DMRGCI().kernel(h, np.arange(256.).reshape((4,)*4), 4, 4)
    with pytest.raises(NotImplementedError, match='real'):
        DMRGCI().kernel(h.astype(complex), g, 4, 4)
    with pytest.raises(NotImplementedError, match='C1'):
        DMRGCI().kernel(h, g, 4, 4, wfnsym=1)
