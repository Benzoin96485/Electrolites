"""Transfer a physical determinant between ordinary SCF and SmartSCF.

The ordinary stage runs the object's own PySCF/GPU4PySCF kernel. At a
handover all histories are discarded, including a caller's persistent DIIS
state (kept untouched outside the call). See docs/M1_SMARTSCF_LEAN.md.
"""
from math import isfinite

from . import trah
from .scf_recovery import _temporary


class _Transfer(Exception):
    """Stop at a physical SCF cycle, before any extra diagonalization."""


def _measures(env):
    # Both host and device callbacks expose the unextrapolated Fock built
    # for this cycle's density. Do not use the DIIS prediction for testing.
    f, dm, s = env['fock'], env['dm'], env['s1e']
    fps = f @ dm @ s
    error = float(abs(fps-fps.swapaxes(-1, -2)).max())
    g = env['mf'].get_grad(env['mo_coeff'], env['mo_occ'], f)
    peak = float(abs(g).max()) if g.size else 0.
    return error, peak


class Ordinary:
    """Run one opening or one independent restart within a shared budget."""

    def __init__(self, mf, threshold, limit, tol, grad_tol, callback, fallback):
        self.mf = mf
        self.threshold = threshold
        self.limit = limit
        self.tol = tol
        self.grad_tol = grad_tol
        self.callback = callback
        self.fallback = fallback

    def run(self, dm0, offset=0):
        mf = self.mf
        previous = mf.callback
        rows = []
        state = {}
        best = dict(energy=float('inf'))
        kind = 'lean_resume' if offset else 'lean'

        def observe(env):
            if callable(previous):
                previous(env)
            error, peak = _measures(env)
            energy = float(env['e_tot'])
            norm = float(env['norm_gorb'])
            if not all(map(isfinite, (error, peak, energy, norm))):
                raise ValueError('nonfinite ordinary SCF energy or residual')
            row = dict(kind=kind, macro=offset+len(rows), accepted=True, energy=energy,
                       trial=energy, gradient=norm, error=error, peak=peak)
            rows.append(row)
            if self.callback is not None:
                self.callback(row.copy())
            state.update(coeff=env['mo_coeff'], occ=env['mo_occ'])
            if self.fallback and energy < best['energy']:
                best.update(energy=energy, **state)
            if norm <= self.grad_tol or offset+len(rows) == self.limit:
                raise _Transfer
            if not offset and min(error, peak) <= self.threshold:
                state['trigger'] = 'diis' if error <= self.threshold else 'gradient'
                raise _Transfer
            # Match the existing AutoTRAH plateau test. In particular, a
            # pure AH handover must not launch AH from a stalled rough guess.
            if self.fallback and len(rows) >= 20 and trah.stagnated([t['gradient'] for t in rows[-10:]]):
                state.update(best, trigger='stagnation')
                raise _Transfer

        # Launch a fresh DIIS object. In particular an externally supplied
        # persistent object must not leak vectors into the restart.
        with _temporary(mf, callback=observe, max_cycle=self.limit-offset,
                        diis=bool(mf.diis), diis_file=None, chkfile=None,
                        conv_tol=self.tol, conv_tol_grad=self.grad_tol, conv_check=False):
            try:
                mf.kernel(dm0=dm0)
            except _Transfer:
                pass
        if not rows:
            raise RuntimeError('ordinary SCF did not report any physical cycles')
        mf.cycles = len(rows)
        mf.converged = False
        return state['coeff'], state['occ'], rows, state.get('trigger')

    def prepend(self, result, rows, trigger):
        n = len(rows)
        result['history'][:0] = rows
        result['macro'] += n
        result['fock_builds'] += n+1  # initial density plus all updated densities
        if trigger == 'stagnation':
            result['events'].append(dict(macro=n, kind='lean', reason='stagnation',
                                         restart_energy=result['e_tot']))
            if result['status'] == 'macro_limit':
                result['status'] = 'stagnation'
        elif trigger:
            result['events'].insert(0, dict(macro=n, reason='handover', kind='lean',
                                            trigger=trigger, threshold=self.threshold,
                                            error=rows[-1]['error'], peak=rows[-1]['peak']))
        elif result['status'] == 'macro_limit' and n < self.limit:
            result['status'] = 'lean_stopped'

    def append(self, result, rows, audit, trigger):
        result['events'].append(dict(macro=result['macro'], reason=result['status'],
                                     kind='lean_resume'))
        result['history'].extend(rows)
        result['macro'] += len(rows)
        result['fock_builds'] += len(rows)+1+audit['fock_builds']
        result['products'] += audit['products']
        result['fallback'] = 'lean'
        result['energy_floor'] = max(result['energy_floor'], audit['energy_floor'])
        for key in ('status', 'converged', 'stable', 'gradient_norm', 'gap',
                    'e_tot', 'eigenvalues', 'residuals'):
            result[key] = audit[key]
        if result['status'] == 'macro_limit' and result['macro'] < self.limit:
            result['status'] = trigger or 'lean_stopped'
