"""Compare independent SmartSCF runs and retain the lowest verified state."""
from collections.abc import Iterable, Mapping

import numpy as np

from . import trah
from ._population import array_module, real_array
from .scf_recovery import strict_builds

ROUTES = (('diis', 'bfgs'), ('ao', 'bfgs'), ('mixed', 'bfgs'), ('mo', 'bfgs'),
          ('lean', 'bfgs'), ('lean2ah', 'ah'))


def _routes(routes):
    if not isinstance(routes, Iterable):
        raise ValueError('routes must contain (start, method) pairs')
    pairs = []
    for route in routes:
        if (not isinstance(route, (tuple, list)) or len(route) != 2
                or not all(isinstance(item, str) for item in route)):
            raise ValueError('routes must contain (start, method) pairs')
        start, method = route[0], route[1].lower()
        if (start not in ('diis', 'ao', 'mixed', 'mo', 'lean', 'lean2ah')
                or method not in ('diis', 'bfgs', 'ah', 'nr', 'auto')
                or (start == 'lean2ah' and method != 'ah')):
            raise ValueError(f'unsupported route {route}')
        if (start, method) in pairs:
            raise ValueError(f'duplicate route {route}')
        pairs.append((start, method))
    if not pairs:
        raise ValueError('supply at least one route')
    return pairs


def _densities(mf, dm0, guesses):
    if guesses is None:
        if dm0 is None:
            dm0 = mf.get_init_guess(mf.mol, mf.init_guess)
        guesses = {'initial': dm0}
    elif dm0 is not None or not isinstance(guesses, Mapping) or not guesses:
        raise ValueError('supply dm0 or a nonempty mapping of named guesses')
    xp = array_module(mf.get_ovlp())
    shape = (mf.mol.nao,)*2
    if mf.istype('UHF'):
        shape = (2, *shape)
    result = {}
    for label, dm in guesses.items():
        if not isinstance(label, str) or not label:
            raise ValueError('each guess needs a nonempty string label')
        if dm is None:
            raise ValueError(f'guess {label!r} needs an initial density')
        density = real_array(xp, dm, 'initial density')
        if density.shape != shape:
            raise ValueError(f'guess {label!r} requires density shape {shape}')
        result[label] = density
    return result


def multistart(mf, dm0=None, *, guesses=None, routes=ROUTES, conv_tol=None, conv_tol_grad=None,
               max_macro=100, max_micro=32, fallback=True, callback=None):
    """Compare routes on the same initial density, or on several named densities.

    Supply a single dm0, let the backend generate one guess, or pass a
    guesses={label: density} mapping. Each (start, method) in routes runs
    independently for every density, with its own max_macro budget.
    The default compares five openings with BFGS plus Lean2AH.

    Returns all solver reports in runs. Only converged, internally stable
    solutions participate in the energy ranking. selected indexes runs and
    is None on failure. A successful call leaves the verified lowest result
    on mf. If all attempts fail, mf contains the final unsuccessful point.
    Arguments and unexpected backend or callback errors propagate.

    For unconstrained real molecular RHF, UHF, RKS or UKS. A selected
    solution need not be a global minimum. See docs/M1_SMARTSCF_HARD.md.
    """
    from .smartscf import _Run, _stationary, kernel

    trah._check(mf)
    if mf.istype('ROHF'):
        raise NotImplementedError('multistart requires RHF, UHF, RKS or UKS')
    if callback is not None and not callable(callback):
        raise ValueError('callback must be callable')
    routes = _routes(routes)
    mf.build()
    densities = _densities(mf, dm0, guesses)
    selected = None
    runs = []
    for label, dm in densities.items():
        for start, method in routes:
            def report(row):
                callback(dict(row, guess=label, start=start, method=method))

            result = kernel(mf, dm0=dm.copy(), start=start, method=method,
                            max_macro=max_macro, max_micro=max_micro, check=True,
                            fallback=fallback, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad,
                            callback=report if callback is not None else None)
            result.update(guess=label, delta=None)
            runs.append(result)
            if (result['converged'] and result['stable'] is True and np.isfinite(result['e_tot'])
                    and (selected is None or result['e_tot'] < runs[selected]['e_tot'])):
                selected = len(runs)-1
                best = mf.mo_coeff.copy(), mf.mo_occ.copy()

    if selected is None:
        mf.converged = False
        return dict(status='no_stable_solution', converged=False, stable=None, e_tot=None,
                    selected=None, runs=runs, verification=None)

    # Rebuild the winning density, including solvent and SCF summary, after
    # the last attempt. A fresh physical check guards against stale state.
    winner = runs[selected]
    with strict_builds(mf):
        verify = _Run(trah._Model(mf, *best), None)
        grad_tol = conv_tol_grad if conv_tol_grad is not None else mf.conv_tol_grad
        if grad_tol is None:
            grad_tol = min(1.e-6, np.sqrt(mf.conv_tol if conv_tol is None else conv_tol))
        if (abs(verify.point.energy-winner['e_tot']) > 10*winner['energy_floor']
                or verify.point.norm > grad_tol):
            audit = verify.finish('rebuild_failed')
        else:
            audit = _stationary(verify, True, max_micro)
    if audit['converged']:
        for run in runs:
            if run['converged'] and run['stable'] is True:
                run['delta'] = run['e_tot']-winner['e_tot']
    else:
        selected = None
    return dict(status=audit['status'], converged=audit['converged'], stable=audit['stable'],
                e_tot=audit['e_tot'] if selected is not None else None, selected=selected,
                runs=runs, verification=audit)
