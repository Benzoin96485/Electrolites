"""A100-compatible tests of the actual DF-EOM-SF-CCSD scanner."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.ueom_sf_scanner import _mf, crossing, molecule, optimize
from electrolites import ueom_sf_scanner as scanner

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')
pytest.importorskip('electrolites.ueom_sf_grad')


@pytest.mark.parametrize('method,center,index', [('UHF', 'N', 0), ('ROHF', 'C', 3)])
def test_angular_scans_against_dense_host_energies(method, center, index):
    check = crossing(method, center)
    assert check['indices'] == [index, index+1]
    assert check['dE_Eh'] < 2.e-8 and check['dG_Eh_Bohr'] < 2.e-6


def test_cc_failure_rejection_and_retry(monkeypatch):
    start, trial = molecule('C', 94), molecule('C', 102)
    mf = _mf(start, 'UHF')
    s = scanner.Scanner(mf, 3, nroots=6, frozen=[0], threshold=.99999)
    e, g = s(start)
    base, selection, result = s.base, s.selection, s.result
    dm = base.make_rdm1().copy()

    s.cc_max_cycle = 1
    with pytest.raises(RuntimeError, match='DFUCCSD did not converge'):
        s(trial)
    assert not s.converged and s.result is result
    s.cc_max_cycle = 160
    with pytest.raises(RuntimeError, match='tracking rejected'):
        s(trial)
    assert not s.converged and s.selection is selection

    def failure(cc, pairs, index, *args):
        assert index == 4 and np.all(pairs.delta_ms == -1)
        raise RuntimeError('response failure')

    s.tracker.threshold = .5
    with monkeypatch.context() as patch:
        patch.setattr(scanner, '_response', failure)
        with pytest.raises(RuntimeError, match='response failure'):
            s(trial)
    assert not s.converged and s.e_tot == e and s.base is base
    assert s.result is result and s.selection is selection
    assert_allclose(s.base.make_rdm1(), dm)
    again, gradient = s(start)
    assert s.converged and s.result.index == 3
    assert_allclose(s.selection.scores[3], 1., atol=1.e-10, rtol=0.)
    assert_allclose(again, e, atol=1.e-8, rtol=0.)
    assert_allclose(gradient, g, atol=1.e-7, rtol=0.)


def test_geometric_methylene():
    pytest.importorskip('geometric')
    data = optimize()
    history = data['history']
    assert history[0]['index'] == history[-1]['index'] == 1
    assert history[-1]['energy'] < history[0]['energy']-.01
    assert_allclose(data['lengths_A'], 1.1562, atol=1.e-3)
    assert_allclose(data['angle_deg'], 97.85, atol=.1)
