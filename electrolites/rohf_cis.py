"""Spin-scalar orbital response on a high-spin ROHF determinant."""
from numbers import Integral, Real

import numpy as np

from . import ops
from ._population import array_module, host, real_array
from .ecd import gauge_origin

__all__ = ['analyze', 'matrices', 'spectrum']
spectrum = ops.spectrum


def _positive(value, name, integer=False):
    if (isinstance(value, bool) or not isinstance(value, Integral if integer else Real)
            or value <= 0 or not np.isfinite(value)):
        raise ValueError(f'{name} must be positive and finite')


def _reference(mf, *, roks=False):
    kind = 'ROKS' if roks else 'ROHF'
    if not mf.converged:
        raise ValueError(f'converge the {kind} reference first')
    mol = mf.mol
    # PySCF's symmetry-adapted ROKS inherits from SymAdaptedROHF.
    valid = mf.istype(kind) or (roks and mf.istype('SymAdaptedROKS'))
    if (not valid or hasattr(mf, 'xc') != roks or mol.spin <= 0 or mol.cart or mol.has_ecp()
            or getattr(mol, 'pseudo', None) or hasattr(mol, 'lattice_vectors')
            or any(getattr(mf, k, None) is not None for k in ('with_solvent', 'with_x2c', 'mm_mol'))
            or np.any(mol.atom_charges() == 0)):
        raise NotImplementedError(f'requires a real spherical all-electron high-spin {kind} molecule in vacuum')
    xp = array_module(mf.mo_coeff)
    occ = host(mf.mo_occ)
    if (occ.ndim != 1 or np.iscomplexobj(occ) or not np.isin(occ, [0., 1., 2.]).all()
            or np.sum(occ == 1) != mol.spin or occ.sum() != mol.nelectron
            or mf.mo_coeff.shape != (mol.nao, len(occ))):
        raise NotImplementedError(f'requires high-spin {kind} occupations and shared spatial orbitals')
    c = real_array(xp, mf.mo_coeff, f'{kind} coefficients')
    if not xp.allclose(c.T @ mf.get_ovlp() @ c, xp.eye(len(occ)), rtol=0., atol=1.e-8):
        raise ValueError(f'nonorthonormal {kind} orbitals')
    return xp, c, occ


def _window(occ, orbwin):
    if orbwin is None:
        return 0, len(occ)-1, 0, len(occ)-1
    if (not isinstance(orbwin, (tuple, list, np.ndarray)) or np.shape(orbwin) != (4,)
            or any(not isinstance(k, Integral) or isinstance(k, bool) for k in orbwin)):
        raise ValueError('orbwin requires four integer MO indices')
    lo, hi, start, stop = map(int, orbwin)
    hi = len(occ)-1 if hi == -1 else hi
    start = 0 if start == -1 else start
    stop = len(occ)-1 if stop == -1 else stop
    if not 0 <= lo <= hi < len(occ) or not 0 <= start <= stop < len(occ):
        raise ValueError('invalid inclusive orbwin bounds')
    return lo, hi, start, stop


def _pairs(occ, orbwin):
    """All independent spin-free rotations, ordered by donor and acceptor."""
    i, a = np.nonzero(occ[:, None] > occ[None, :])
    if orbwin is not None:
        lo, hi, start, stop = _window(occ, orbwin)
        use = (lo <= i) & (i <= hi) & (start <= a) & (a <= stop)
        i, a = i[use], a[use]
    if not len(i):
        raise ValueError('no independent ROHF rotations in the requested space')
    return i, a


def _spin_focks(mf, xp, c, occ, stationarity_tol):
    # Reconstruct both physical spin Focks. The effective ROHF orbital
    # energies depend on a choice of canonicalization and do not enter.
    spin = xp.asarray([occ > 0, occ == 2], dtype=float)
    d = (c[None]*spin[:, None]) @ c.T
    f = c.T @ (mf.get_hcore()+mf.get_veff(mf.mol, d)) @ c
    g = spin[:, None, :]-spin[:, :, None]
    residual = float(abs((g*f).sum(axis=0)).max())
    if not np.isfinite(residual) or residual > stationarity_tol:
        kind = 'ROKS' if hasattr(mf, 'xc') else 'ROHF'
        raise ValueError(f'nonstationary {kind} orbitals, gradient residual {residual:.3g}')
    return f, spin, residual


def _build(mf, orbwin, block_size, stationarity_tol, max_memory, backward):
    _positive(block_size, 'block_size', True)
    _positive(stationarity_tol, 'stationarity_tol')
    limit = mf.max_memory if max_memory is None else max_memory
    _positive(limit, 'max_memory')
    xp, c, occ = _reference(mf)
    i, a = _pairs(occ, orbwin)
    n = len(i)
    block_size = min(n, block_size)
    work = 8.e-6*((18 if backward else 9)*n*n+(9*block_size+12)*mf.mol.nao**2)
    if work > limit:
        raise MemoryError(f'ROHF response workspace estimate {work:.1f} MB exceeds max_memory')
    f, spin, residual = _spin_focks(mf, xp, c, occ, stationarity_tol)
    norm = xp.asarray(np.sqrt(occ[i]-occ[a]))
    pairs = np.column_stack((i, a))
    i, a = xp.asarray(i), xp.asarray(a)
    # Spin coefficients of E_ai |0> / sqrt(n_i - n_a).
    u = (spin[:, i]-spin[:, a])/norm
    delta = .5*(f[1]-f[0])
    A = xp.empty((n, n))
    B = xp.empty_like(A) if backward else None
    for first in range(0, n, block_size):
        k = slice(first, first+block_size)
        j, b = i[k, None], a[k, None]
        # Each spatial transition density is shared between spin channels.
        dm = c[:, a[k]].T[:, :, None]*c[:, i[k]].T[:, None, :]
        vj, vk = mf.get_jk(mf.mol, dm, hermi=0)
        direct = (c.T @ vj @ c)[:, a, i]*(norm[k, None]*norm)
        exchange = c.T @ vk @ c
        same = u[:, k].T @ u
        A[k] = direct-same*exchange[:, a, i]
        for fs, us in zip(f, u):
            A[k] += (us[k, None]*us)*((i == j)*fs[b, a]-(a == b)*fs[j, i])
        if backward:
            B[k] = direct-same*exchange[:, i, a]
            # A D->S and an S->V rotation sharing the same S also move
            # the other spin's orbitals. Use the symmetric stationary value
            # F_beta[VD] = -F_alpha[VD] for this chain.
            B[k] += (a == j)*delta[b, i]+(i == b)*delta[a, j]
    for matrix in (A, B) if backward else (A,):
        if not xp.isfinite(matrix).all() or not xp.allclose(matrix, matrix.T, atol=1.e-8, rtol=0.):
            raise RuntimeError('asymmetric or nonfinite ROHF response')
        matrix[:] = .5*(matrix+matrix.T)
    info = dict(pairs=pairs, occupation_difference=occ[pairs[:, 0]]-occ[pairs[:, 1]],
                orbital_residual=residual, workspace_mb=work)
    return A, B, c, info


def matrices(mf, *, orbwin=None, block_size=32, stationarity_tol=1.e-6, max_memory=None):
    """Return dense A and B on the SCF device and the zero-based MO pair map.

    The axes are normalized E_ai |0> / sqrt(n_i - n_a). The NumPy arrays
    pairs and occupation_difference give (i,a) and n_i - n_a in axis order.
    See analyze for the orbital window and workspace conventions.
    """
    a, b, _, info = _build(mf, orbwin, block_size, stationarity_tol, max_memory, True)
    return dict(a=a, b=b, **info)


def _factor(h, name, tol, xp):
    e, u = xp.linalg.eigh(h)
    smallest = float(e[0])
    if not np.isfinite(smallest) or smallest < -tol:
        raise ValueError(f'unstable ROHF response, minimum {name} eigenvalue {smallest:.6g} Hartree')
    keep = e > tol
    return e[keep], u[:, keep], smallest


def _solve(a, b, nroots, zero_tol):
    """Positive-metric modes of a stable, possibly semidefinite problem."""
    xp = array_module(a)
    if b is None:
        e, x, smallest = _factor(a, 'A', zero_tol, xp)
        stability = dict(a=smallest)
    else:
        h, u, low_h = _factor(a+b, 'A+B', zero_tol, xp)
        k, v, low_k = _factor(a-b, 'A-B', zero_tol, xp)
        stability = dict(plus=low_h, minus=low_k)
        if not len(h) or not len(k):
            raise ValueError('no positive-frequency ROHF modes')
        # Rectangular square roots tolerate null rotations at degenerate
        # references. Avoid both the nonsymmetric RPA matrix and its inverse.
        plus, minus = u*xp.sqrt(h), v*xp.sqrt(k)
        left, omega, right = xp.linalg.svd(plus.T @ minus, full_matrices=False)
        order = xp.where(omega > zero_tol)[0][::-1]
        e = omega[order]
    skipped = len(a)-len(e)
    if not len(e) or (nroots is not None and nroots > len(e)):
        raise ValueError(f'only {len(e)} positive-frequency ROHF modes')
    e = e[:nroots]
    if b is None:
        x = x[:, :nroots]
        y = xp.zeros_like(x)
        error = a @ x-x*e
    else:
        order = order[:nroots]
        p = (minus @ right[order].T)/xp.sqrt(e)
        q = (plus @ left[:, order])/xp.sqrt(e)
        x, y = .5*(p+q), .5*(p-q)
        error = xp.vstack((a @ x+b @ y-x*e, b @ x+a @ y+y*e))
    residual = host(xp.linalg.norm(error, axis=0))
    metric = float(abs(x.T @ x-y.T @ y-xp.eye(len(e))).max())
    if (not np.isfinite(residual).all() or max(residual) > 1.e-7
            or not np.isfinite(metric) or metric > 1.e-8):
        raise RuntimeError('inconsistent ROHF response residual or metric, check near-zero modes')
    return host(e), x.T, y.T, dict(root_residual=residual, metric_error=metric,
                                   skipped_modes=skipped, stability=stability)


def _sticks(mol, c, info, e, x, y, point, multipoles, semiclassical, angular_points):
    xp = array_module(c)
    i, a = xp.asarray(info['pairs']).T
    norm = xp.sqrt(xp.asarray(info['occupation_difference']))
    plus, minus = (x+y)*norm, (x-y)*norm

    def contract(integrals, odd):
        op = (c.T @ xp.asarray(integrals) @ c)[:, i, a]
        return host((minus if odd else plus) @ op.T)

    def density(n):
        return (c[:, i]*minus[n]) @ c[:, a].T

    return ops._properties(mol, e, point, xp, contract, density, multipoles,
                           semiclassical, angular_points)


def analyze(mf, nroots=None, *, tda=True, orbwin=None, block_size=32, stationarity_tol=1.e-6,
            zero_tol=1.e-7, max_memory=None, origin='charge', multipoles=False,
            semiclassical=False, angular_points=110):
    """Compute spin-conserving ROHF CIS/TDA or full RPA roots and absorption.

    Use a converged high-spin determinant. nroots defaults to all positive
    modes. orbwin gives inclusive (first donor, last donor, first acceptor,
    last acceptor) MO indices from zero. Use -1 for an unrestricted bound
    in the last three positions. A singly occupied MO can play either role.
    Dense matrices are formed even for a short root list. max_memory in MB
    guards the estimated response workspace. The returned arrays are on
    the host. Energies are in Hartree (also energy_ev). The rows of x and
    y have unit difference norm. Negative modes below -zero_tol raise and
    null modes are counted in skipped_modes. See docs/M3_ROHF_CIS.md.
    """
    if nroots is not None:
        _positive(nroots, 'nroots', True)
    _positive(zero_tol, 'zero_tol')
    if not all(isinstance(k, (bool, np.bool_)) for k in (tda, multipoles, semiclassical)):
        raise ValueError('tda, multipoles and semiclassical must be booleans')
    if semiclassical:
        from pyscf.dft.LebedevGrid import LEBEDEV_NGRID
        _positive(angular_points, 'angular_points', True)
        if angular_points < 6 or angular_points not in LEBEDEV_NGRID:
            raise ValueError('choose a Lebedev angular grid with at least six points')
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    a, b, c, info = _build(mf, orbwin, block_size, stationarity_tol, max_memory, not tda)
    e, x, y, checks = _solve(a, b, nroots, zero_tol)
    result = _sticks(mf.mol, c, info, e, x, y, point, multipoles, semiclassical, angular_points)
    result.update(**info, **checks, x=host(x), y=host(y), tda=bool(tda),
                  multiplicity=int(mf.mol.spin)+1)
    return result
