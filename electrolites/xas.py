"""Electric-dipole K-edge sticks from a restricted TD orbital window.

Use a fresh singlet TDA, TDHF or full X,Y TDDFT object and an explicit
zero-based, inclusive OrbWin. See docs/M3_XAS.md for conventions.
"""
from numbers import Integral

import numpy as np
from pyscf.data.nist import HARTREE2EV

from ._frozen_td import _solve_active
from ._population import array_module, host
from .ecd import gauge_origin
from .soc_td import _read_active, _reference

__all__ = ['analyze', 'spectrum']


def _window(orbwin, no, nmo):
    if (not isinstance(orbwin, (tuple, list, np.ndarray)) or np.shape(orbwin) != (4,)
            or any(isinstance(k, bool) or not isinstance(k, Integral) for k in orbwin)):
        raise ValueError('orbwin requires four integer MO indices')
    i, j, a, b = map(int, orbwin)
    j = no-1 if j == -1 else j
    a = no if a == -1 else a
    b = nmo-1 if b == -1 else b
    if not 0 <= i <= j < no <= a <= b < nmo:
        raise ValueError('expected inclusive occupied and virtual ranges within the MO space')
    return i, j, a, b


def _moments(mf, occupied, virtual, plus, minus, origin, xp):
    mol, c = mf.mol, mf.mo_coeff
    with mol.with_common_orig(origin):
        r = mol.intor_symmetric('int1e_r', comp=3)
    # PySCF's imaginary velocity matrix in an all-electron AO basis.
    v = -mol.intor('int1e_ipovlp', comp=3)
    op = c[:, occupied].T @ xp.asarray(np.concatenate((r, v))) @ c[:, virtual]

    def contract(amplitudes, integrals):
        return host(np.sqrt(2.) * (amplitudes.reshape(len(plus), -1)
                                   @ integrals.reshape(3, -1).T))

    return contract(plus, op[:3]), contract(minus, op[3:])


def analyze(td, orbwin, *, root_tol=1e-6, origin='charge'):
    """Solve core-restricted singlet roots and compute dipole sticks.

    orbwin = (first occupied, last occupied, first virtual, last virtual)
    uses zero-based inclusive MO indices. -1 in the last three entries
    selects HOMO, LUMO and the last virtual, respectively. For a single
    1s donor k and all virtuals pass (k, k, -1, -1). No automatic energy
    alignment, localization or core identification is performed. The
    projected matrix is diagonalized densely on the SCF device. Keep
    windows small enough for quadratic storage in the active pair count.

    The returned NumPy arrays include energies (hartree and eV), moments
    (atomic units), dimensionless strengths and normalized squared X+Y
    weights by donor. The input response and SCF objects are unchanged.
    """
    mf = td._scf
    mol, occ, no = _reference(mf)
    if (not isinstance(getattr(td, 'singlet', None), (bool, np.bool_)) or not td.singlet
            or mol.cart or np.any(mol.atom_charges() == 0) or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'with_df', None) is not None or not np.all(occ[:no] == 2)):
        raise NotImplementedError('requires conventional spherical closed-shell singlet response '
                                  'with occupied MOs before virtuals')
    if not np.isfinite(root_tol) or root_tol <= 0:
        raise ValueError('root_tol must be finite and positive')
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    i, j, a, b = _window(orbwin, no, len(occ))
    occupied, virtual = slice(i, j+1), slice(a, b+1)
    frozen = [k for k in range(len(occ)) if not (i <= k <= j or a <= k <= b)]
    # A small residual from a gap-seeded iterative solve does not rule
    # out missing lower roots, particularly in a core-only subspace.
    roots = _solve_active(td, no, len(occ)-no, occupied, slice(a-no, b+1-no), frozen, 'dense')
    xp = array_module(mf.mo_coeff)
    e, unit, plus, tda = _read_active(roots, j-i+1, b-a+1, xp)
    if plus.dtype.kind == 'c':
        raise NotImplementedError('real X,Y amplitudes are required')
    if tda:
        xy = minus = plus
    else:
        xy = np.sqrt(2.)*xp.stack([xp.stack((x, y)) for x, y in roots.xy])
        minus = xy[:, 0]-xy[:, 1]
    z = xy.reshape(len(e), -1)
    action, _ = roots.gen_vind()
    err = host(abs(action(z)-xp.asarray(e)[:, None]*z).max(axis=1))
    if not np.isfinite(err).all() or err.max() > root_tol:
        raise ValueError('projected eigenvector residual exceeds root_tol')
    d, v = _moments(mf, occupied, virtual, plus, minus, point, xp)
    if not np.isfinite(d).all() or not np.isfinite(v).all():
        raise RuntimeError('nonfinite transition moments')
    return dict(energy=e, energy_ev=e*HARTREE2EV, dipole=d, velocity=v,
                f_length=(2./3)*e*(d*d).sum(axis=1),
                f_velocity=(2./3)*(v*v).sum(axis=1)/e,
                donor_weight=host((unit*unit).sum(axis=2)), orbwin=(i, j, a, b),
                origin=point, root_residual=err, solver=roots.solver_used,
                tda=tda, backend='cpu' if xp is np else 'gpu')


def spectrum(result, grid_ev, *, fwhm_ev=1., shift_ev=0., gauge='length'):
    """Return a Gaussian oscillator-strength density per eV on a given grid.

    A positive shift moves each stick to higher energy for plotting only.
    The full-line area per peak equals its unshifted oscillator strength.
    """
    grid = np.asarray(grid_ev, dtype=float)
    if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all():
        raise ValueError('grid_ev must be a finite, nonempty one-dimensional grid')
    if not np.isfinite(fwhm_ev) or fwhm_ev <= 0 or not np.isfinite(shift_ev):
        raise ValueError('specify a positive finite FWHM and a finite shift in eV')
    if gauge not in ('length', 'velocity'):
        raise ValueError('gauge must be length or velocity')
    sigma = fwhm_ev / np.sqrt(8*np.log(2.))
    delta = grid[:, None] - (result['energy_ev']+shift_ev)
    peaks = np.exp(-.5*(delta/sigma)**2)
    return (peaks @ result['f_'+gauge])/(sigma*np.sqrt(2*np.pi))
