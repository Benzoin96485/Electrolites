"""Scalar ECPs in analytic spin-conserving TD nuclear derivatives."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import td_ecp_grad as native
from benchmarks.td_window_grad_orca import _slopes
from electrolites import excited_population as ep, td_ecp_grad as grad
from test_excited_population_ecp import compact, sample as field_sample
from test_magnetic_ecp import CHANNELS, LOCAL


def sample(*args, **kwargs):
    """Remove the local-field control's zero bias before nuclear differentiation."""
    td = field_sample(*args, **kwargs)
    mf = td._scf
    if 'get_hcore' in vars(mf):
        h = mf.get_hcore()
        del mf.get_hcore
        assert_allclose(h, mf.get_hcore(), atol=1.e-13, rtol=0.)
    return td


def checked_derivative(mol, solve, state=1, h=.0005, driver=grad):
    td = solve(mol)
    env = mol._env.copy()
    d = ep.densities(td, state, relaxed=True)
    out = driver.analyze(td, state)
    assert_allclose(mol._env, env, rtol=0., atol=0.)
    assert out['backend'] == 'cpu'
    assert max(out['canonical_residual'], out['orbital_residual'], out['root_residual']) < 1.e-8
    assert_allclose(out['gradient'].sum(0), 0., atol=1.e-8)
    assert_allclose(out['density'], d['relaxed'] if mol.spin else d['relaxed'].sum(0),
                    atol=1.e-8, rtol=0.)

    def transition(trial, i):
        t = ep.densities(trial, i)['transition']
        s = trial._scf.get_ovlp()
        return t/np.sqrt(np.sum(t*(s@t@s)))

    t = transition(td, state)
    axis = np.random.default_rng(637).normal(size=out['gradient'].shape)
    axis /= np.linalg.norm(axis)
    analytic = float(np.sum(out['gradient']*axis))
    energies = []
    for scale in (-1., -.5, .5, 1.):
        moved = mol.set_geom_(mol.atom_coords()+h*scale*axis, unit='Bohr', inplace=False)
        shifted = solve(moved)
        cross = gto.intor_cross('int1e_ovlp', mol, moved)
        metric = cross.T @ t @ cross
        scores = np.array([abs(np.sum(metric*transition(shifted, i+1)))
                           for i in range(len(shifted.e))])
        assert scores[state-1] > .995 and np.delete(scores, state-1).max() < .5
        energies.append(shifted._scf.e_tot+shifted.e[state-1])
    slopes, extrapolated = _slopes(energies, h)
    print('check', analytic, *slopes, extrapolated, abs(analytic-extrapolated))
    return abs(analytic-extrapolated)


@pytest.mark.parametrize('spin,xc,tda,triplet,state', [
    (0, None, True, False, 1), (0, None, False, True, 2),
    (0, 'pbe0', False, False, 1), (0, 'tpss', True, True, 1),
    (1, 'pbe', True, False, 1), (1, 'pbe0', False, False, 2),
    (1, 'tpss', False, False, 1), (1, 'cam-b3lyp', True, False, 1)])
def test_valence_gradients(spin, xc, tda, triplet, state):
    def solve(mol):
        return sample(mol, xc, tda, triplet=triplet)

    assert checked_derivative(compact(spin), solve, state) < 1.e-7


def test_two_ecp_centers():
    atom = 'Li .02 0 -.3; Li 0 .06 1.01'
    ecp = {'Li': [2, [LOCAL]+CHANNELS]}
    mol = gto.M(atom=atom, basis='sto-3g', ecp=ecp, verbose=0)
    assert checked_derivative(mol, lambda m: sample(m, None, True)) < 1.e-7


@pytest.mark.parametrize('name', ['rbh-triplet-rpa', 'teh2p-rpa', 'hgh2-rounded-tda'])
def test_physical_ecp(name):
    def solve(mol):
        return native.solve(name, mol=mol)

    assert checked_derivative(native.molecule(name), solve) < 2.e-7


def test_full_space_guards(monkeypatch):
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 1', basis='sto-3g', verbose=0)).run()
    with pytest.raises(NotImplementedError, match='scalar-ECP'):
        grad.analyze(mf.TDA())
    td = sample(compact(0), None, True)
    with monkeypatch.context() as m:
        h = td._scf.get_hcore()
        m.setitem(vars(td._scf), 'get_hcore', lambda *args: h)
        with pytest.raises(NotImplementedError, match='field-free'):
            grad.kernel(td)
    with pytest.raises(MemoryError):
        grad.analyze(td, max_memory=.0001)
    with pytest.raises(ValueError, match='one-based'):
        grad.analyze(td, state=False)
    with pytest.raises(NotImplementedError, match='full orbital'):
        grad.analyze(ep.solve_window(td._scf.TDA(), occupied=[2]))
    for attr in ('with_solvent', 'with_x2c', 'mm_mol'):
        with monkeypatch.context() as m:
            m.setattr(td._scf, attr, object(), raising=False)
            with pytest.raises(NotImplementedError, match='vacuum'):
                grad.kernel(td)
    with monkeypatch.context() as m:
        m.setattr(td.mol, 'has_ecp_soc', lambda: True)
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            grad.analyze(td)
    with monkeypatch.context() as m:
        m.setattr(td._scf, 'mo_energy', td._scf.mo_energy+.01)
        with pytest.raises(ValueError, match='canonical'):
            grad.analyze(td)
    td = sample(compact(1), 'pbe0', True, frozen=1)
    with pytest.raises(NotImplementedError, match='full orbital'):
        grad.analyze(td)


@pytest.mark.parametrize('spin', [0, 1])
def test_native_casida_xy(spin):
    from benchmarks import utd_cpcm
    from pyscf import dft
    mol = compact(spin)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='pbe')
    mf.grids.level = 0
    mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    native._polish(mf, tol=2.e-12)
    td = mf.TDDFT().set(nstates=2, conv_tol=1.e-10)
    occ = mol.nelec if spin else mol.nelec[:1]
    td.kernel(x0=np.eye(sum(n*(mol.nao-n) for n in occ)))
    assert np.all(td.converged)
    expected = (utd_cpcm.solve(mol, 'pbe', tda=False, eps=None) if spin
                else sample(mol, 'pbe', False))
    assert_allclose(grad.kernel(td), grad.kernel(expected), atol=1.e-7, rtol=0.)


def test_native_archive():
    rows = json.loads(native.DATA.read_text())
    assert {k: v['input'] for k, v in rows.items()} == dict(native.inputs())
    assert min(r['gap'] for r in rows.values()) > .0042
    probes = rows[native.PROBE]['probes']
    assert [x['step_bohr'] for x in probes] == list(native.STEPS)
    decks = dict(native.inputs(displaced=True))
    for i, row in enumerate(probes):
        assert row['input'] == decks[f'{native.PROBE}-g{i}']
        assert row['overlap'] > .999 and row['pair'] == ['4a', '5a']
    assert max(r['z_residual'] for r in list(rows.values())+probes) < 1.e-10
    for stats in native.audit(rows):
        if stats['name'] == native.PROBE:
            hz = rows[native.PROBE]['gradient'][1][2]
            for slope in stats['extrapolated']:
                assert abs(stats['hz']-slope) < 5.e-9
                assert abs(hz-slope) > 1.e-7
        assert stats['gradient'] < 1.2e-7
        assert abs(stats['excitation']) < 8.e-10
        if stats['name'] in ('hgh2-tda', 'hgh2-rpa', 'hgh2-triplet-tda', 'hgh2-triplet-rpa'):
            assert 6.e-8 < stats['energy'] < 6.2e-8
        else:
            assert abs(stats['energy']) < 2.e-10
        assert max(stats['root'], stats['orbital'], stats['translation']) < 1.e-8
