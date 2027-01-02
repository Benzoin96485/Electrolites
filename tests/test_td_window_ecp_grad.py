"""Selected scalar-ECP gradients on closed- and open-shell references."""
from copy import copy
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, scf

from benchmarks import excited_population_window as restricted
from benchmarks import utd_cpcm as b, utd_population_window as spin, utd_window_grad as native
from benchmarks.triplet_grad import _polish
from electrolites import excited_population as ep, td_ecp_grad as full
from electrolites import td_window_grad as r, utd_window_grad as u
from test_excited_population_ecp import compact
from test_td_ecp_grad import checked_derivative


def selection(spin):
    if spin:
        return dict(occupied=([3, 1], [2, 0]), virtual=([4, 6], [4, 3, 5]),
                    pair_mask=([[True, True], [False, True]],
                               [[True, False, True], [False, True, True]]))
    return dict(occupied=[2, 0], virtual=[5, 3, 4],
                pair_mask=[[True, False, True], [False, True, True]])


def solve(mol, method, tda, triplet, gpu=False):
    if mol.spin:
        return b.solve(mol, method or 'uhf', tda=tda, roots=3, eps=None, gpu=gpu,
                       window=selection(True))
    mf = dft.RKS(mol, xc=method) if method else scf.RHF(mol)
    if gpu:
        from gpu4pyscf.tdscf.rks import TDDFT
        mf = mf.to_gpu()
    else:
        from pyscf.tdscf.rks import TDDFT
    if method:
        mf.grids.level = 0
        mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
    assert mf.converged
    _polish(mf, tol=2.e-12)
    td = mf.TDA() if tda else TDDFT(mf) if method else mf.TDHF()
    td.set(singlet=not triplet, nstates=3, conv_tol=1.e-10)
    return r.solve_window(td, **selection(False))


@pytest.mark.parametrize('spin,method,tda,triplet,state', [
    (0, None, True, False, 1), (0, None, False, True, 2),
    (0, 'pbe0', False, False, 1), (0, 'tpss', True, True, 1),
    (1, 'pbe', False, False, 1), (1, 'pbe0', False, False, 2),
    (1, 'tpss', True, False, 1), (1, 'cam-b3lyp', True, False, 1)])
def test_mask_gradient(spin, method, tda, triplet, state):
    def calc(mol):
        roots = solve(mol, method, tda, triplet)
        assert roots.pair_count == (7 if spin else 4)
        return roots

    assert checked_derivative(compact(spin), calc, state, driver=u if spin else r) < 1.e-7


@pytest.mark.parametrize('key', ['teh2-tda-both', 'teh2-rpa-vlow',
                                 'teh2p-tda-both', 'teh2p-rpa-vlow'])
def test_teh2_gradient(key):
    system, mode, tag = key.split('-')
    mol = spin.molecule(key)

    def calc(mol):
        if mol.spin:
            return b.solve(mol, tda=mode == 'tda', eps=None,
                           window=dict(orbwin=spin.WINDOWS[system][tag]))
        return restricted.solve(mol, mode == 'tda', restricted.WINDOWS[tag][0])

    h = .0001 if tag == 'vlow' else .0005
    assert checked_derivative(mol, calc, h=h, driver=u if mol.spin else r) < 3.e-7


@pytest.mark.parametrize('spin', [0, 1])
def test_full_limit_and_guards(spin, monkeypatch):
    roots = solve(compact(spin), 'pbe0', False, False)
    driver = u if spin else r
    assert_allclose(driver.kernel(roots), driver.kernel(ep.solve_window(
        roots._td, **selection(spin))), atol=1.e-8, rtol=0.)
    all_pairs = driver.solve_window(roots._td)
    native_td = copy(roots._td)
    native_td.e, native_td.xy, native_td.converged = all_pairs.e, all_pairs.xy, all_pairs.converged
    assert_allclose(driver.kernel(all_pairs), full.kernel(native_td), atol=1.e-9)
    with pytest.raises(NotImplementedError, match='different pair'):
        driver.analyze(roots, gap_tol=10.)
    with monkeypatch.context() as m:
        m.setattr(roots.mol, 'has_ecp_soc', lambda: True)
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            driver.kernel(roots)
    with monkeypatch.context() as m:
        m.setattr(roots._scf, 'with_solvent', object(), raising=False)
        with pytest.raises(NotImplementedError, match='vacuum'):
            driver.kernel(roots)


@pytest.mark.parametrize('system', ['teh2', 'teh2p'])
def test_orca_displacements(system):
    data = json.loads(native.DATASETS[system].read_text())
    assert data['step_bohr'] == native.STEPS[system]
    jobs = {k: p for row in data['cases'].values() for k, p in row['probes'].items()}
    assert len(jobs) == 84 and jobs.keys() == dict(native.inputs(system)).keys()
    assert min(p['gap'] for p in jobs.values()) > .0009
    assert min(p['overlap'] for p in jobs.values()) > .9999
    assert max(abs(p['scf']) for p in jobs.values()) < 1.e-8
    assert max(p['residual'] for p in jobs.values()) <= 1.e-10
    for key, row in data['cases'].items():
        assert all(p['pair'] == jobs[key]['pair'] and p['mult'] == jobs[key]['mult']
                   for p in row['probes'].values())
    results = list(native.audit(data))
    for row in results:
        assert abs(row['energy_error']) < 2.e-9
        assert row['analytic_error'] < (4.e-6 if system == 'teh2p' else 4.e-7)
        assert row['predicted_error'] < (5.e-7 if system == 'teh2p' else 5.e-9)
        assert row['native_error'] > 2.e-4
    if system == 'teh2p':
        target, = [r for r in results if r['name'] == 'teh2p-rpa-vlow']
        assert target['native_error'] > .097 and jobs[target['name']]['s2'] > 2.63
        assert abs(target['analytic'][4]-target['numerical'][4][-1]) < 2.e-7
    else:
        assert max(row['native_error'] for row in results) > .00649
