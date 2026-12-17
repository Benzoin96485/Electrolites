"""Valence EOM-EE-CCSD populations, natural difference and transition orbitals.

Use solve(mc, indices=(0, 1), nroots=3) for two states sharing the same
CCSD reference and EOM eigenvectors. See docs/M3_EOM_POPULATION.md.
"""
from copy import copy

import numpy as np

from . import eom_grad
from ._state_population import NDO, NTO, State

__all__ = ['solve', 'State', 'NDO', 'NTO']


def _window(indices, nroots, tracker, conv_tol, z_tol):
    if tracker is not None:
        if indices is not None:
            raise ValueError('specify indices or a tracker')
        _, n = eom_grad._validate(None, nroots, tracker, conv_tol, z_tol)
        return None, n
    if indices is None:
        indices = (0,)
    indices = tuple(indices)
    if not indices or any(i is None for i in indices):
        raise ValueError('select at least one EE index')
    validated = [eom_grad._validate(i, nroots, None, conv_tol, z_tol) for i in indices]
    if len(set(indices)) != len(indices):
        raise ValueError('select each EE index once')
    return tuple(i for i, _ in validated), max(n for _, n in validated)


def solve(cc, indices=None, *, nroots=None, tracker=None, conv_tol=1e-12, z_tol=1e-9):
    """Return a tuple of State objects in the requested zero-based order.

    The default returns only the first excited state. Give a tracker and
    explicit nroots instead of indices to follow one state across geometries.
    The GPU solve shares ground-state response and EOM work across roots.
    """
    indices, nroots = _window(indices, nroots, tracker, conv_tol, z_tol)
    mc, unrestricted = eom_grad._reference(cc)
    from .eom_gpu import _on_pool
    return _on_pool(_solve)(mc, unrestricted, indices, nroots, tracker, conv_tol, z_tol)


def _solve(mc, unrestricted, indices, nroots, tracker, conv_tol, z_tol):
    import cupy as cp
    from . import dfccsd, dfuccsd_grad

    # Request fresh Lambda at the response tolerance on the private copy.
    mc.l1 = mc.l2 = None
    w, right, left, props = eom_grad._solve(mc, unrestricted, nroots, conv_tol, True)
    selection = None
    if tracker is not None:
        selection, reference = tracker._propose(mc, props)
        if not selection.accepted:
            raise RuntimeError('EE tracking rejected the step, check root window and geometry')
        indices = (selection.index,)
    for i in indices:
        if np.count_nonzero(abs(w - w[i]) <= 1e-9) > 1:
            raise ValueError('state populations require isolated EE roots')

    grad = dfuccsd_grad if unrestricted else dfccsd
    response = eom_grad._unrestricted if unrestricted else eom_grad._restricted
    coeff = cp.asarray(np.asarray(mc.mo_coeff))
    occ = cp.asarray(np.asarray(mc.mo_occ))
    masks = mc.get_frozen_mask()
    if unrestricted:
        active = [c[:, cp.asarray(m)] for c, m in zip(coeff, masks)]
    else:
        active = [coeff[:, cp.asarray(masks)]] * 2

    def ao(d):
        if unrestricted:
            return cp.stack([c @ (p + cp.diag(o)) @ c.T for c, p, o in zip(coeff, d, occ)])
        total = coeff @ (d + cp.diag(occ)) @ coeff.T
        return cp.stack((.5*total, .5*total))

    def transition(key, index):
        return cp.stack([c @ cp.asarray(d[index]) @ c.T for c, d in zip(active, props[key])])

    ground, fixed_ground = map(ao, grad.grad_elec(mc, z_tol=z_tol, _density_only=True))
    mol = mc.mol.copy()
    states = []
    for i in indices:
        # The restricted state-specific Lambda solve overwrites its cache.
        state_cc = copy(mc)
        build = response(state_cc, right[i], left[i], float(w[i]))
        excited, fixed_excited = map(ao, grad.grad_elec(
            state_cc, z_tol=z_tol, _density=build, _density_only=True))
        del build, state_cc
        states.append(State(mol, i, float(mc.e_tot + w[i]), float(w[i]), float(props['f'][i]),
                            ground, excited, fixed_ground, fixed_excited, transition('dm_0k', i),
                            transition('dm_k0', i), selection))
    if tracker is not None:
        tracker._commit(selection, reference)
    return tuple(states)
