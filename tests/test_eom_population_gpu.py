"""GPU EOM populations, with optional independent CPU finite-field checks.

Run python tests/test_eom_population_gpu.py [RHF UHF ROHF crossing] [--fields].
"""
from copy import copy
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_raises

from electrolites import eom_population
from electrolites.eom_tracking import EETracker
from test_eom_grad_gpu import cpu_energies, derivative, reference, setup


def field_reference(method, partition, spin, relaxed):
    """Derivatives of two total energies for a perturbation on atom zero."""
    mol, fit, frozen, index = setup(method)
    base = reference(mol, method, fit)
    s = base.get_ovlp()
    stop = mol.aoslice_by_atom()[0, 3]
    if partition == 'mulliken':
        p = np.zeros_like(s)
        p[:stop] = s[:stop]
        op = (p + p.T)*.5
    else:
        w, u = np.linalg.eigh(s)
        root = (u * np.sqrt(w)) @ u.T
        op = root[:, :stop] @ root[:stop]
    if spin:
        assert method == 'UHF'
        op = np.stack((op, -op))

    def energy(field):
        mf = copy(base)
        h = base.get_hcore() + field*op
        mf.get_hcore = lambda *args, **kwargs: h
        if relaxed:
            mf.kernel(dm0=base.make_rdm1())
            if not mf.converged:
                opt = mf.newton().run(mf.mo_coeff, mf.mo_occ, conv_tol=1e-12, conv_tol_grad=1e-10)
                assert opt.converged
                mf.mo_coeff, mf.mo_occ, mf.mo_energy = opt.mo_coeff, opt.mo_occ, opt.mo_energy
                mf.e_tot, mf.converged = opt.e_tot, True
        else:
            mf.e_tot = mf.energy_tot(dm=mf.make_rdm1(), h1e=h)
        return cpu_energies(mf, frozen, index)

    return derivative(energy, .0002)


def reconstruction(state):
    import cupy as cp
    mol = state.mol
    s = mol.intor_symmetric('int1e_ovlp')
    assert isinstance(state.ground, cp.ndarray)
    cpu = state.to_cpu()
    for key in ('ground', 'excited', 'fixed_excited', 'fixed_ground', 'dm_0k', 'dm_k0'):
        trace = np.einsum('sij,ji->s', getattr(cpu, key), s)
        assert_allclose(trace, 0. if key.startswith('dm') else mol.nelec, atol=1e-9, rtol=0)
    dip = mol.intor_symmetric('int1e_r', comp=3)
    forward = np.einsum('xij,sji->x', dip, cpu.dm_0k)
    reverse = np.einsum('xij,sji->x', dip, cpu.dm_k0)
    assert_allclose(2/3 * state.excitation * (forward @ reverse), state.f, atol=1e-10)
    worst = 0.
    for spin in (False, True):
        for key in ('0k', 'k0'):
            sig, hole, particle = state.nto(key, spin_resolved=spin)
            actual = (particle * sig[..., None, :]) @ hole.swapaxes(-1, -2)
            expected = cpu.dm_0k if key == '0k' else cpu.dm_k0.transpose(0, 2, 1)
            if not spin:
                expected = expected.sum(axis=0)
            worst = max(worst, abs(actual.get()-expected).max())
            assert_allclose(sig.get(), cpu.nto(key, spin_resolved=spin).singular_values, atol=1e-10)
        for relaxed in (True, False):
            ground, excited = cpu._pair(relaxed)
            expected = excited-ground
            if not spin:
                expected = expected.sum(axis=0)
            a, d = state.ndo(relaxed=relaxed, spin_resolved=spin).split()
            worst = max(worst, abs((a-d).get()-expected).max())
            opts = dict(methods=('mulliken', 'lowdin', 'hirshfeld'), relaxed=relaxed,
                        level=1, spin_resolved=spin)
            x = state.analyze(**opts, block_size=4096)
            y = cpu.analyze(**opts)
            assert x['backend'] == 'gpu' and y['backend'] == 'cpu'
            for method in opts['methods']:
                t = x[method]
                for k, value in t.items():
                    if k == 'proatoms':
                        assert value == 'orca7'
                    else:
                        error = np.max(abs(value - y[method][k]))
                        worst = max(worst, error)
                assert_allclose(t['detachment']-t['attachment'], t['delta_charges'], atol=1e-10)
                if spin:
                    assert_allclose(t['attachment_spin']-t['detachment_spin'], t['delta_spin'],
                                    atol=1e-10)
                if method != 'hirshfeld':
                    assert_allclose(t['charges'].sum(), mol.charge, atol=1e-9)
                    assert_allclose(t['spin'].sum(), mol.spin, atol=1e-9)
                    assert_allclose(t['attachment'].sum(), x['weight'], atol=1e-9)
    assert worst < 1e-9, worst
    return worst


def check(method, fields):
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD
    from unittest.mock import patch

    mol, fit, frozen, index = setup(method)
    mf = reference(mol, method, fit)
    mc = (DFUCCSD if mol.spin else DFCCSD)(mf, frozen=frozen)
    assert_raises(RuntimeError, eom_population.solve, mc)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    mc.l1, mc.l2, mc._lambda_kind = mc.t1, mc.t2, 'ccsd_t'
    # Both states share the same correlated reference. Population analysis
    # must leave existing multipliers intact and skip derivative integrals.
    with patch('electrolites.dfmp2_grad._AO3c', side_effect=AssertionError):
        states = eom_population.solve(mc, (1, 0), nroots=3)
    assert [v.index for v in states] == [1, 0]
    assert states[0].ground is states[1].ground
    assert mc.l1 is mc.t1 and mc.l2 is mc.t2 and mc._lambda_kind == 'ccsd_t'
    worst = max(reconstruction(v) for v in states)
    state = states[1-index]
    ref = mc.eomee_grad(index, nroots=3)
    assert_allclose(state.energy, ref.energy, rtol=0, atol=1e-10)
    c = np.asarray(mc.mo_coeff)
    dm = c @ np.asarray(ref.dm1) @ c.swapaxes(-1, -2)
    if dm.ndim == 2:
        dm = np.stack((dm*.5, dm*.5))
    assert_allclose(state.excited.get(), dm, rtol=0, atol=1e-9)
    print(method, 'reconstruction and backend', worst, 'gradient density',
          abs(state.excited.get()-dm).max(), flush=True)
    if fields:
        for relaxed in (False, True):
            report = state.analyze(relaxed=relaxed)
            for key in ('mulliken', 'lowdin'):
                p = report[key]
                for spin in ((False, True) if method == 'UHF' else (False,)):
                    if spin:
                        observed = np.array([p['ground_spin'][0], p['spin'][0]])
                    else:
                        observed = mol.atom_charge(0)-np.array([p['ground_charges'][0],
                                                               p['charges'][0]])
                    expected = field_reference(method, key, spin, relaxed)
                    print('field', method, key, spin, relaxed, *abs(observed-expected), flush=True)
                    assert_allclose(observed, expected, rtol=0, atol=1e-7)


def crossing():
    from test_eom_tracking_gpu import calculate

    a, _ = calculate(104)
    b, _ = calculate(108)
    tracker = EETracker(3)
    x, = eom_population.solve(a, nroots=5, tracker=tracker)
    assert_raises(RuntimeError, eom_population.solve, b, nroots=4, tracker=tracker)
    y, = eom_population.solve(b, nroots=5, tracker=tracker)
    assert x.index == 3 and y.index == 4 and y.selection.scores[4] > .99
    direct, = eom_population.solve(b, (4,), nroots=5)
    assert_allclose(y.excited.get(), direct.excited.get(), rtol=0, atol=1e-9)
    print('NH2 crossing', x.index, y.index, y.selection.scores[4])


if __name__ == '__main__':
    cases = [s for s in sys.argv[1:] if s != '--fields']
    for key in cases or ['RHF', 'UHF', 'ROHF', 'crossing']:
        if key == 'crossing':
            crossing()
        else:
            check(key, '--fields' in sys.argv)
    print('all passed')
