"""A fragmented high-spin CCSD can have T1 amplitudes but no physical T2."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, STRESS, TAIL
from electrolites.dlpno.reference_cpu import CPUUDLPNO


def engine(driver):
    if driver == 'cpu':
        return CPUUDLPNO
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')
    from electrolites.dlpno.uhf import UDLPNO
    return UDLPNO


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
@pytest.mark.parametrize('term', ['sc_lmp2', 'dipole'])
def test_empty_spin_pairs_keep_discarded_energy(driver, term):
    cls = engine(driver)
    mol = gto.M(atom='H 0 0 0; He .3 .44 2.7', spin=2, charge=1, basis='def2-svp', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    level = TAIL if term == 'dipole' else dict(T_CUT_PAIRS_MP2=.5)
    s = cls(mf, reference='rohf', triples=None, fragments=[[0], [1]],
            pair_levels={(0, 1): level}, auxbasis='def2-svp-ri', **CONVERGENCE, **STRESS)
    s.kernel()
    assert s.sop == [] and s.T2 == {}
    assert len(s.T1) == 2 and s.n == s.ns == 2
    assert abs(s.e[term]) > 1e-6
    assert s.e['corr'] == pytest.approx(s.e[term], abs=1e-13, rel=0.)
    assert s.e['weak'] == 0.
    assert s.fragment_plan.pair_terms[term][0, 1] == s.e[term]
    assert np.allclose(s.e['tot'], s.e['ref']+s.e[term], atol=1e-13, rtol=0.)


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
def test_nonzero_singles_without_doubles_and_failed_restart(driver):
    cls = engine(driver)
    # Three electrons. The QRO determinant is not stationary for the
    # alpha SOMO and its singles correction is small but resolvable.
    mol = gto.M(atom='B 0 0 0; H .18 .24 1.21', spin=1, charge=3, basis='def2-svp', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=5e-13, conv_tol_grad=2e-9)
    assert mf.converged
    s = cls(mf, reference='qro', qro_fock='spin_blocks', triples=None,
            fragments=[[0], [1]], pair_levels={(0, 1): 'tight'}, auxbasis='def2-svp-ri',
            **CONVERGENCE, **STRESS)
    s.kernel()
    assert s.ncore == s.n == s.ns == 1 and not s.sop
    assert not s.T2
    if driver == 'gpu':
        assert s.T2b == {}
    (t,) = s.T1
    assert t.shape == (s.nv(0),) and np.isfinite(t).all()
    np.testing.assert_array_equal(t[s._vslice(0, 1)], 0.)
    assert 3.e-5 < np.linalg.norm(t) < 4.e-5
    f = s.Fa_lp[0, s.pao[0]] @ s.Xa[0]
    singles = f @ t[s._vslice(0, 0)]
    assert -6.e-10 < singles < -4.e-10
    assert s.e['corr'] == pytest.approx(singles, abs=1e-17, rel=0.)
    assert s.fragment_plan.pair_terms['lccsd'].sum() == pytest.approx(singles, abs=1e-17, rel=0.)
    # Do not accept a missing doubles norm as convergence of the singles.
    s.opt['MAXITER'] = 1
    with pytest.raises(RuntimeError, match='CCSD did not converge'):
        s.kernel()
    assert 'tot' not in s.e
    s.opt['MAXITER'] = 150
    s.kernel()
    assert abs(s.e['corr']-singles) < 1e-15


def test_empty_layout_roundtrip():
    engine('gpu')
    from electrolites.dlpno.ragged import Layout, Ragged
    layout = Layout([], [])
    assert layout.n == layout.ngroups == len(layout.members) == 0
    blocks = Ragged(layout)
    assert blocks.to_list() == [] and blocks.flat().size == 0
    assert blocks.rms_per_item().size == 0
