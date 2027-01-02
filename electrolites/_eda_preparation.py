"""Own-basis relaxation of fragments used by EDA-NOCV."""
from numbers import Integral, Real

import numpy as np
from scipy.optimize import minimize

from ._population import host


def requests(relaxed, references, hybrid, options):
    """Validate before doing any ghost-basis or geometry calculations."""
    if isinstance(relaxed, str):
        relaxed = [relaxed]*len(references)
    if relaxed is None:
        relaxed = [None]*len(references)
    if isinstance(relaxed, (dict, set)) or not hasattr(relaxed, '__len__') or (
            isinstance(relaxed, np.ndarray) and relaxed.ndim == 0) or len(relaxed) != len(references):
        raise ValueError('EDA-NOCV: relaxed needs one entry per fragment')
    requested = False
    for i, r in enumerate(relaxed):
        if isinstance(r, str):
            if r != 'optimize':
                raise ValueError("EDA-NOCV: the only relaxation keyword is 'optimize'")
            if hybrid is not None:
                raise NotImplementedError('provide fully relaxed double-hybrid energies or '
                                          'coordinates for correlated fragments')
            if references[i] is not None:
                raise NotImplementedError('supply the relaxed state explicitly for a '
                                          'maximum-overlap fragment')
            requested = True
        elif r is not None:
            a = np.asarray(r)
            if a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
                raise ValueError('EDA-NOCV: expected finite energies or coordinates')
    if options is not None and (not isinstance(options, dict) or not requested):
        raise ValueError("EDA-NOCV: preparation_options requires a dict and 'optimize'")
    options = {} if options is None else options.copy()
    if options.keys()-{'gradient_tol', 'max_steps'}:
        raise ValueError('EDA-NOCV: unknown preparation option')
    g = options.get('gradient_tol', 3.e-6)
    n = options.get('max_steps', 80)
    if (not isinstance(g, Real) or isinstance(g, bool) or not np.isfinite(g) or g <= 0.
            or not isinstance(n, Integral) or isinstance(n, bool) or n <= 0):
        raise ValueError('EDA-NOCV: need positive gradient_tol and integer max_steps')
    return relaxed, requested, g, n


def _grad(mf):
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    a = host(grad.kernel())
    if a.shape != (mf.mol.natm, 3) or not np.isfinite(a).all():
        raise RuntimeError('EDA-NOCV: invalid fragment gradient')
    return a


def optimize(fragment, label, gradient_tol, max_steps):
    """Cartesian BFGS with analytic gradients on detached mean fields.

    The starting state is the own-basis solution at the complex geometry.
    Never reset it or the CP object. Take the SCF guess from the closest
    available density in the current optimization.
    """
    from .eda_nocv import _detach, _run
    mf = fragment['mf_own']
    mol = mf.mol
    e0 = fragment['energy_own']
    x0 = mol.atom_coords().copy()

    def record(coords, energy, gradient, initial, steps, evaluations):
        return dict(atoms=tuple(fragment['atoms']), coords=coords, energy=energy,
                    initial_gradient=initial, gradient=gradient, steps=steps,
                    evaluations=evaluations)

    if mol.natm == 1:
        # An isolated atom has no internal degree of freedom.
        return record(x0, e0, np.zeros_like(x0), np.zeros_like(x0), 0, 0)
    initial = _grad(mf)
    if abs(initial).max() <= gradient_tol:
        return record(x0, e0, initial.copy(), initial, 0, 1)
    # Reuse a bounded pair of densities. Line searches may reject the
    # most recent point or return to a previously accepted one.
    guesses = [(x0.ravel(), mf.make_rdm1())]
    solvent = getattr(mf, 'with_solvent', None)
    base = mf if solvent is None else mf.undo_solvent()

    def evaluate(x):
        if np.array_equal(x, x0.ravel()):
            return e0, initial.ravel()
        m = mol.set_geom_(x.reshape(-1, 3), unit='Bohr', inplace=False)
        calc = _detach(base).reset(m)
        calc.mo_coeff = calc.mo_occ = calc.mo_energy = None
        calc.converged = False
        dm = min(guesses, key=lambda y: np.linalg.norm(y[0]-x))[1]
        point = _run(calc, f'geometry step of fragment {label}', dm, solvent)
        e = float(point.e_tot)
        if not np.isfinite(e):
            raise RuntimeError('EDA-NOCV: nonfinite fragment energy')
        g = _grad(point)
        guesses[:] = [guesses[-1], (x.copy(), point.make_rdm1())]
        return e, g.ravel()

    result = minimize(evaluate, x0.ravel(), jac=True, method='BFGS',
                      options={'gtol': gradient_tol, 'maxiter': max_steps, 'norm': np.inf})
    error = float(abs(result.jac).max())
    if not np.isfinite(error) or error > gradient_tol or result.fun > e0+1.e-10:
        raise RuntimeError(f'EDA-NOCV: optimization of fragment {label} failed after '
                           f'{result.nit} steps, max gradient {error:.3g}. {result.message}')
    return record(result.x.reshape(-1, 3), float(result.fun), result.jac.reshape(-1, 3),
                  initial, int(result.nit), int(result.nfev))
