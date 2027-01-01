"""Shared stencils for aligned spin Hamiltonians and magnetic operators."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stencil:
    modes: np.ndarray
    samples: np.ndarray
    derivative: np.ndarray
    correction: np.ndarray | None
    diagnostics: tuple
    curvature: np.ndarray | None = None
    pair_modes: np.ndarray | None = None
    pair_samples: np.ndarray | None = None
    pair_diagnostics: tuple | None = None


def differentiate(z, modes, h, extrapolate, quadratic, center, evaluate):
    """Displace once per point for all operators and overlap diagnostics.

    evaluate(delta) supplies an operator stack in the equilibrium frame
    followed by one or more diagnostics with fixed shapes. Every point
    must be transported directly to the reference, including corners.
    """
    modes = np.arange(len(z)) if modes is None else np.asarray(modes)
    if (modes.ndim != 1 or modes.dtype.kind not in 'iu' or not modes.size
            or np.any(modes >= len(z)) or np.any(modes < 0)
            or len(np.unique(modes)) != len(modes)):
        raise ValueError('give distinct valid vibrational mode indices')
    if not isinstance(quadratic, (bool, np.bool_)):
        raise ValueError('quadratic must be boolean')

    def sample(delta, label):
        try:
            return evaluate(delta)
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from error

    samples = h*np.array([1, -1, 2, -2] if extrapolate else [1, -1])
    m = len(modes)
    if quadratic:
        d2 = np.empty((m, m, *center.shape), complex)
    values, corrections, checks = [], [], []
    for a, mode in enumerate(modes):
        data, *diag = zip(*(sample(s*z[mode], f'mode {mode}, displacement {s:+g}')
                            for s in samples))
        dv = (data[0]-data[1])/(2*h)
        if extrapolate:
            change = (dv-(data[2]-data[3])/(4*h))/3
            corrections.append(change)
            dv += change
        values.append(dv)
        checks.append(diag)
        if quadratic:
            dd = ((data[0]-center)+(data[1]-center))/h**2
            if extrapolate:
                dd = (4*dd-((data[2]-center)+(data[3]-center))/(2*h)**2)/3
            d2[a, a] = dd
    diagnostics = tuple(np.asarray(block) for block in zip(*checks))
    args = modes, samples, np.asarray(values), np.asarray(corrections) if extrapolate else None, diagnostics
    if not quadratic:
        return Stencil(*args)

    # Central mixed differences. A sequential transport around the
    # square would generally depend on the chosen path.
    indices = np.array(np.triu_indices(m, 1)).T
    pairs = modes[indices]
    corners = h*np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    if extrapolate:
        corners = np.concatenate((corners, 2*corners))
    pair_checks = tuple(np.empty((len(indices), len(corners), *d.shape[2:]), dtype=d.dtype)
                        for d in diagnostics)
    for k, (a, b) in enumerate(indices):
        za, zb = z[pairs[k]]
        data, *diag = zip(*(sample(x*za+y*zb, f'modes {pairs[k]}, displacement ({x:+g}, {y:+g})')
                            for x, y in corners))
        for block, values in zip(pair_checks, diag, strict=True):
            block[k] = values
        dd = ((data[0]-data[1])-(data[2]-data[3]))/(4*h**2)
        if extrapolate:
            coarse = ((data[4]-data[5])-(data[6]-data[7]))/(16*h**2)
            dd = (4*dd-coarse)/3
        d2[a, b] = d2[b, a] = dd
    return Stencil(*args, d2, pairs, corners, pair_checks)
