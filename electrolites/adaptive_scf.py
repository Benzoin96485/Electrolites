"""Batch-wide, residual-driven SCF recovery for molecular GPU RKS and UKS.

Enable with electrolites.patch('adaptive_scf') and use the ordinary kernel.
Each invocation has its own history and shares mf.max_cycle across all stages.
"""
from collections import deque
from contextlib import nullcontext
from functools import wraps
from math import cos, isfinite, radians, sin

import cupy as cp
from gpu4pyscf.dft import rks, uks
from gpu4pyscf.scf import diis, hf, uhf

from .scf_recovery import Plateau, _temporary, strict_builds


class _Switch(Exception):
    """Leave native DIIS at a completed iteration with its orbitals intact."""


class _RelativeCDIIS(diis.CDIIS):
    """Use the same Pulay coefficients at different overall error scales."""
    def extrapolate(self, nd=None):
        if nd is None:
            nd = self.get_num_vec()
        if nd:
            scaled = self._H.copy()
            gram = scaled[1:nd+1, 1:nd+1]
            scale = abs(gram).max()
            if scale > 0:
                # The constraint is sum(c)=1. A common scale does not change
                # the minimizer, but keeps the native absolute rank test useful
                # when all orbital residuals have fallen below 1e-7.
                gram /= scale
                with _temporary(self, _H=scaled):
                    return super().extrapolate(nd)
        return super().extrapolate(nd)


def _frontiers(coeff, occ, overlap, previous):
    """Previous frontier orbitals retained in the current occupied subspace.

    Only two columns per spin are saved. Rotations within the occupied space
    leave the squared projection norm invariant.
    """
    frontiers = []
    retention = 1.0
    channels = zip(coeff, occ) if occ.ndim == 2 else ((coeff, occ),)
    for i, (c, o) in enumerate(channels):
        occupied = cp.flatnonzero(o > 0)
        frontiers.append(c[:, occupied[-2:]])
        if previous is not None and previous[i].size and occupied.size:
            projections = (c.conj().T @ (overlap @ previous[i]))[occupied]
            retention = min(retention, float(cp.sum(abs(projections)**2, axis=0).min()))
    return frontiers, retention


def _alternative_density(mf):
    """Make a deterministic spin-polarized frontier guess at fixed Nalpha,Nbeta."""
    coeff, occ = mf.mo_coeff, mf.mo_occ
    if occ.ndim != 2:
        return mf.make_rdm1()
    for channel in (1, 0):
        filled = cp.flatnonzero(occ[channel] == 1)
        empty = cp.flatnonzero(occ[channel] == 0)
        if not (filled.size and empty.size):
            continue
        energies = mf.mo_energy[channel]
        i = int(filled[energies[filled].argmax()])
        j = int(empty[energies[empty].argmin()])
        c = coeff.copy()
        a, b = c[channel, :, i].copy(), c[channel, :, j].copy()
        # Fix both arbitrary real orbital signs before choosing the rotation.
        a *= cp.sign(a[abs(a).argmax()])
        b *= cp.sign(b[abs(b).argmax()])
        angle = radians(20)
        c[channel, :, i] = cos(angle)*a + sin(angle)*b
        c[channel, :, j] = cos(angle)*b - sin(angle)*a
        return mf.make_rdm1(c, occ)
    return mf.make_rdm1()


class _Iterations:
    def __init__(self, mf, stage, offset):
        self.stage = stage
        self.offset = offset
        self.callback = mf.callback
        self.callback_failed = False
        self.plateau = Plateau()
        self.gradients = deque(maxlen=16)
        self.best_norm = float('inf')
        self.best = self.frontiers = None
        self.count = 0
        self.last_energy = self.delta = self.retention = None
        self.reason = 'stage_limit'
        self.direct = mf.direct_scf and getattr(mf, 'with_df', None) is None

    def __call__(self, env):
        newton = 'imacro' in env
        cycle = env['imacro'] if newton else env['cycle']
        if cycle < self.count:  # GPU CIAH repeats its final callback.
            return
        self.count = cycle + 1
        grad = float(env['norm_gorb'])
        energy = float(env['e_tot'])
        self.delta = abs(energy - float(env['last_hf_e']))
        self.last_energy = energy
        if self.callback is not None:
            try:
                self.callback(dict(env, cycle=self.offset+cycle, adaptive_stage=self.stage))
            except Exception:
                self.callback_failed = True
                raise
        if newton:
            if isfinite(energy) and isfinite(grad):
                self.best_norm = min(self.best_norm, grad)
            return
        if isfinite(energy) and grad < self.best_norm:
            self.best_norm = grad
            self.best = (env['mo_energy'], env['mo_coeff'], env['mo_occ'], energy)
        if self.stage not in ('diis', 'restart'):
            return
        if not (isfinite(grad) and isfinite(energy)):
            self.reason = 'nonfinite_iteration'
            raise _Switch
        if grad < env['conv_tol_grad'] and self.delta < env['conv_tol']:
            return  # let the native solver finish and run the fresh audit
        if self.stage == 'diis' and self.direct and self.plateau(env):
            self.reason = 'energy_plateau'
            self.best = (env['mo_energy'], env['mo_coeff'], env['mo_occ'], energy)
            raise _Switch
        self.gradients.append(grad)
        if len(self.gradients) < self.gradients.maxlen:
            return
        g = list(self.gradients)
        # Near the target, ordinary DIIS can still make slow, steady progress.
        # Compare two windows, allowing even a small improvement near the gate.
        ratio = 0.95 if grad < 4 * env['conv_tol_grad'] else 0.75
        stalled = min(g[8:]) >= ratio * min(g[:8])
        if self.stage == 'restart':
            if stalled:
                self.reason = 'gradient_stall'
                raise _Switch
            return
        if stalled and self.frontiers is not None:
            _, self.retention = _frontiers(env['mo_coeff'], env['mo_occ'],
                                            env['s1e'], self.frontiers)
            self.reason = 'occupation_change' if self.retention < 0.7 else 'gradient_stall'
            raise _Switch
        self.frontiers, _ = _frontiers(env['mo_coeff'], env['mo_occ'], env['s1e'], None)


def _audit(mf, trace, grad_tol):
    dm = mf.make_rdm1()
    h, s = mf.get_hcore(), mf.get_ovlp()
    with strict_builds(mf):
        v = mf.get_veff(mf.mol, dm)
        f = mf.get_fock(h, s, v, dm)
        energy = float(mf.energy_tot(dm, h, v))
        grad = float(cp.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, f)))
    occ = mf.mo_occ
    unrestricted = occ.ndim == 2
    expected = mf.nelec if unrestricted else (mf.mol.nelectron,)
    counts = cp.atleast_1d(cp.einsum('...ij,ji->...', dm, s).real).get().tolist()
    integer = bool(cp.all((occ == 0) | (occ == (1 if unrestricted else 2))))
    difference = abs(energy - float(mf.e_tot))
    # The native main loop checks two consecutive energies. Its extra Roothaan
    # step can accept a looser OR condition and CIAH can use a lagged gradient.
    last_step = max(trace.delta, abs(energy - trace.last_energy))
    passed = (mf.converged and isfinite(energy) and grad <= grad_tol
              and difference <= mf.conv_tol and last_step <= mf.conv_tol
              and integer and all(abs(n-ref) < 1e-6 for n, ref in zip(counts, expected)))
    return dict(passed=bool(passed), energy=energy, gradient_norm=grad,
                energy_rebuild_error=difference, energy_step=last_step,
                electrons=counts, integer_occupations=integer)


def _internal(mf):
    from . import enable
    enable('stability')
    from .stability import _THRESHOLD
    info = {}
    if not any(bool(cp.any(row > 0) and cp.any(row == 0)) for row in cp.atleast_2d(mf.mo_occ)):
        return mf.mo_coeff, dict(converged=True, stable=True, orbital_rotation_dimension=0)
    # The solvent wrapper enables the static response for unfrozen solvent.
    nlc = bool(mf.do_nlc())
    options = dict(external=False, return_status=True, nroots=1,
                   internal_diagnostics=info, internal_with_nlc=nlc)
    rotated, _, stable, _ = mf.stability(**options)
    if info['converged'] and abs(info['eigenvalues'][0] - _THRESHOLD) <= info['residuals'][0]:
        rotated, _, stable, _ = mf.stability(tol=1e-10, **options)
        if abs(info['eigenvalues'][0] - _THRESHOLD) <= info['residuals'][0]:
            info['converged'] = False
    info.update(stable=bool(stable), includes_nlc_response=nlc)
    return rotated, info


def _solve(mf, native, dm0, kwargs):
    budget = mf.max_cycle
    grad_tol = mf.conv_tol_grad if mf.conv_tol_grad is not None else mf.conv_tol**0.5
    report = dict(budget=budget, cycles=0, status='in_progress', stages=[])
    mf.adaptive_scf_report = report
    mf.converged = False
    used = set()
    rotations = 0
    direct = mf.direct_scf and getattr(mf, 'with_df', None) is None
    stage = 'diis'
    while report['cycles'] < budget:
        remaining = budget - report['cycles']
        trace = _Iterations(mf, stage, report['cycles'])
        used.add(stage)
        if stage in ('diis', 'rotated'):
            limit = min(remaining, max(12, (remaining*2)//3))
        elif stage == 'restart':
            limit = min(remaining, 32)
        elif stage == 'polish':
            limit = remaining
        else:
            limit = min(remaining, 24)
        settings = dict(max_cycle=limit, callback=trace)
        if stage != 'diis':
            # Native 1.8 calls an extra undamped step for even a zero shift.
            settings.update(diis=bool(mf.diis), level_shift=None)
        if stage in ('restart', 'full_fock', 'polish') and mf.DIIS is diis.CDIIS:
            settings['DIIS'] = _RelativeCDIIS
        if stage == 'stabilized':
            settings.update(damp=0.35, diis_start_cycle=5, level_shift=0.3)
        if stage == 'full_fock':
            settings['level_shift'] = 0.3
        full = stage == 'full_fock' or (direct and stage in ('newton', 'polish'))
        builds = strict_builds(mf, full) if stage != 'diis' else nullcontext()
        event = dict(stage=stage)
        report['stages'].append(event)
        with _temporary(mf, **settings), builds:
            if stage == 'newton':
                solvent = getattr(mf, 'with_solvent', None)
                response = (_temporary(solvent, equilibrium_solvation=not solvent.frozen)
                            if solvent is not None else nullcontext())
                try:
                    with response:
                        solver = mf.newton()
                        # GPU CIAH starts Davidson with the unnormalized orbital
                        # gradient. Its squared norm enters the overlap metric.
                        # Keep a target-sized trial vector above the rank cutoff.
                        solver.ah_lindep = min(solver.ah_lindep, (grad_tol * 0.1)**2)
                        solver.kernel(mf.mo_coeff, mf.mo_occ)
                except NotImplementedError as exc:
                    if trace.callback_failed:
                        raise
                    # An unsupported response kernel still permits first-order recovery.
                    trace.reason = 'response_unavailable'
                    event['detail'] = str(exc)
                    mf.converged = False
                else:
                    for name in ('mo_coeff', 'mo_occ', 'mo_energy', 'e_tot', 'converged'):
                        setattr(mf, name, getattr(solver, name))
            else:
                try:
                    native(mf, dm0=dm0, **kwargs)
                except _Switch:
                    mf.converged = False
                if not mf.converged and trace.best is not None:
                    mf.mo_energy, mf.mo_coeff, mf.mo_occ, mf.e_tot = trace.best

        trace.best = trace.frontiers = None
        report['cycles'] += trace.count
        mf.cycles = report['cycles']
        event.update(cycles=trace.count, reason=trace.reason, native_converged=bool(mf.converged))
        if trace.retention is not None:
            event['frontier_retention'] = trace.retention
        if trace.best_norm < float('inf'):
            event['best_gradient_norm'] = trace.best_norm
        if mf.mo_coeff is None or (trace.reason == 'nonfinite_iteration' and not isfinite(trace.best_norm)):
            report['status'] = 'nonfinite_iteration'
            mf.converged = False
            break
        if mf.converged:
            audit = event['audit'] = _audit(mf, trace, grad_tol)
            if audit['passed']:
                mf.e_tot = audit['energy']
                try:
                    rotated, stability = _internal(mf)
                except NotImplementedError as exc:
                    report['status'] = 'stability_unavailable'
                    event['detail'] = str(exc)
                    mf.converged = False
                    break
                event['internal_stability'] = stability
                if not stability.get('converged'):
                    report['status'] = 'stability_unresolved'
                    mf.converged = False
                    break
                if stability['stable']:
                    event['reason'] = report['status'] = 'accepted'
                    return mf.e_tot
                mf.converged = False
                event['reason'] = 'internal_instability'
                if rotations >= 2 or report['cycles'] >= budget:
                    report['status'] = 'internal_instability'
                    break
                rotations += 1
                dm0 = mf.make_rdm1(rotated, mf.mo_occ)
                stage = 'rotated'
                used.clear()
                continue
            event['reason'] = 'fresh_check_failed'
        mf.converged = False
        # Use the same routes for every molecule. A DF object has no direct
        # J/K increments to rebuild. A spin-polarized seed keeps its Nalpha,Nbeta.
        choices = []
        if direct and event['reason'] in ('energy_plateau', 'fresh_check_failed'):
            choices.append('full_fock')
        # A native error Gram matrix near its absolute rank cutoff can stall
        # smoothly, even several decades away from a tight labeling threshold.
        near = trace.best_norm <= max(1e-6, 10 * grad_tol)
        if event['reason'] == 'fresh_check_failed' or near:
            choices.append('restart')
        if trace.reason == 'occupation_change' or (trace.best_norm > 0.05 and stage == 'diis'):
            choices.append('stabilized')
        choices.append('newton')
        if not near:
            choices.append('stabilized')
        choices.append('polish')
        stage = next((s for s in choices if s not in used), None)
        if stage is None:
            break
        dm0 = _alternative_density(mf) if stage == 'stabilized' else mf.make_rdm1()

    if report['status'] == 'in_progress':
        report['status'] = 'budget_exhausted' if mf.cycles >= budget else 'recovery_exhausted'
    return mf.e_tot


def _wrap(native, occupation):
    @wraps(native)
    def run(mf, dm0=None, **kwargs):
        # State-specific/fractional occupations, custom convergence callbacks,
        # and non-iterative evaluations retain their original semantics.
        if (mf.max_cycle <= 0 or getattr(mf.get_occ, '__func__', None) is not occupation
                or callable(mf.check_convergence)):
            mf.adaptive_scf_report = dict(status='bypassed', stages=[])
            return native(mf, dm0=dm0, **kwargs)
        try:
            return _solve(mf, native, dm0, kwargs)
        except Exception:
            mf.converged = False
            mf.adaptive_scf_report['status'] = 'interrupted'
            raise
    return run


for _cls, _occ in ((rks.RKS, hf.RHF.get_occ), (uks.UKS, uhf.UHF.get_occ)):
    _cls._keys = _cls._keys | {'adaptive_scf_report'}
    _cls.kernel = _cls.scf = _wrap(_cls.kernel, _occ)
