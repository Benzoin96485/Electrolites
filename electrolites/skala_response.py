"""Real, clamped-nuclei linear response of the verified Skala 1.1 model.

The density features have a linear AO map L.  Its adjoint wraps one
full-grid Hessian action, L.T @ (H_xc @ (L @ dP)), per direction.  The
autograd graph of the first derivative is local to one response closure.
"""
from numbers import Complex, Integral, Real

import numpy as np

from . import _skala


def _kernel(mf, dm, max_memory=None):
    """Build a reusable product with the XC Hessian at a fixed AO density."""
    import torch

    mf._check_grid()
    mol, grids, device, size = mf.mol, mf.grids, mf.device, mf.block_size
    if max_memory is not None:
        # Advisory MB for the four AO arrays per point. Full-grid network
        # features and the retained derivative graph have separate costs.
        size = min(size, max(1, int(max_memory*1.e6/(32*mol.nao))))
    with torch.enable_grad():
        p = torch.as_tensor(dm, device=device)
        inputs = _skala._features(mol, grids, p, device, size)
        _, first = _skala._adjoint(mf._model, inputs, False, create_graph=True)
        args = tuple(inputs[k] for k in first)
        # A term linear in a feature has a constant derivative. Other terms
        # can still introduce mixed derivatives between different features.
        active = tuple(k for k, derivative in first.items() if derivative.requires_grad)

    def apply(direction):
        if not active:
            return np.zeros_like(dm)
        with torch.enable_grad():
            tangent = torch.as_tensor(np.ascontiguousarray(direction), device=device)
            data = _skala._density_features(mol, grids, tangent, device, size)
            action = torch.autograd.grad(
                tuple(first[k] for k in active), args, tuple(data[k] for k in active),
                retain_graph=True, allow_unused=True)
            adj = {k: (torch.zeros_like(inputs[k]) if a is None else a)
                   for k, a in zip(first, action)}
            if not all(torch.isfinite(a).all() for a in adj.values()):
                raise FloatingPointError('non-finite Skala XC second derivative')
            v = _skala._potential(mol, grids, p, adj, size)
            if not np.isfinite(v).all():
                raise FloatingPointError('non-finite Skala XC response')
            return v
    return apply


def _directions(dm1, shape, hermi):
    d = np.asarray(dm1)
    # PySCF puts the batch axis after the spin axis in UKS.
    batch = d.ndim == len(shape) + 1
    axis = len(shape) - 2
    if ((d.shape[:axis]+d.shape[axis+1:] if batch else d.shape) != shape
            or not d.size or d.dtype.kind not in 'fiu' or not np.isfinite(d).all()):
        raise ValueError('expected real finite Skala perturbations with the reference spin shape')
    d = d.astype(np.float64, copy=False)
    t = d.swapaxes(-2, -1)
    if hermi and not np.allclose(d, t if hermi == 1 else -t, atol=1.e-11, rtol=0):
        raise ValueError('density perturbation does not match hermi')
    return .5*(d+t), batch


def _apply(kernel, d, batch, unrestricted):
    if not batch:
        return kernel(d)
    axis = int(unrestricted)
    return np.stack([kernel(a) for a in np.moveaxis(d, axis, 0)], axis=axis)


def xc_response(mf, dm, dm1):
    """Evaluate dV_xc[dP] for one or several symmetric perturbations."""
    dm = _skala._density_matrix(mf.mol, dm)
    d, batch = _directions(dm1, dm.shape, 1)
    return _apply(_kernel(mf, dm), d, batch, dm.ndim == 3)


def _reference(mf, mo_coeff=None, mo_occ=None):
    if not mf.converged or mf.grids.coords is None or mf.grids.weights is None:
        raise RuntimeError('a converged Skala SCF is required for orbital response')
    if any(getattr(mf, name, None) is not None
           for name in ('with_x2c', 'with_solvent', 'mm_mol', 'with_df')):
        raise NotImplementedError('Skala response requires a molecular vacuum reference and exact J')
    c = np.asarray(mf.mo_coeff if mo_coeff is None else mo_coeff)
    o = np.asarray(mf.mo_occ if mo_occ is None else mo_occ)
    if (o.ndim not in (1, 2) or o.shape != np.shape(mf.mo_occ)
            or c.shape != (*o.shape[:-1], mf.mol.nao, o.shape[-1])
            or c.dtype.kind != 'f' or o.dtype.kind not in 'fiu' or not np.isfinite(c).all()
            or not np.isin(o, (0, 2 if o.ndim == 1 else 1)).all()
            or not np.array_equal(o.sum(axis=-1), mf.mol.nelectron if o.ndim == 1 else mf.nelec)):
        raise ValueError('expected real orbitals with integer Skala RKS or UKS occupations')
    dm = _skala._density_matrix(mf.mol, mf.make_rdm1(c, o))
    if not np.allclose(dm, mf.make_rdm1(), rtol=0, atol=1.e-10):
        raise ValueError('use the converged Skala reference density for gen_response')
    return dm


def gen_response(mf, mo_coeff, mo_occ, *, singlet=None, with_j=True, hermi=0, max_memory=None):
    """Short-lived PySCF product at the current SCF solution, in AO units."""
    if not isinstance(hermi, Integral) or hermi not in (0, 1, 2):
        raise ValueError('hermi must be 0, 1 or 2')
    if ((singlet is not None and not isinstance(singlet, (bool, np.bool_)))
            or not isinstance(with_j, (bool, np.bool_))):
        raise ValueError('expected boolean spin channel or Coulomb flag')
    if (max_memory is not None
            and (not isinstance(max_memory, Real) or not np.isfinite(max_memory) or max_memory < 0)):
        raise ValueError('max_memory must be finite and nonnegative')
    dm = _reference(mf, mo_coeff, mo_occ)
    mol, grids, model = mf.mol, mf.grids, mf._model
    unrestricted = dm.ndim == 3
    triplet = singlet is not None and not singlet
    # The unpolarized RKS functional is continued in the spin direction
    # (dP/2, -dP/2). Its adjoint is (dV_alpha - dV_beta)/2.
    base = np.stack((dm, dm))*.5 if triplet else dm
    mf._check_grid()
    coords, weights = grids.coords.copy(), grids.weights.copy()
    atoms = mol.atom_coords()
    kernel = None if hermi == 2 else _kernel(mf, base, max_memory)

    def response(dm1):
        if (not mf.converged or mf.mol is not mol or mf.grids is not grids or mf._model is not model
                or mf.xc != 'Skala-1.1' or mf.nlc or mf.small_rho_cutoff != 0
                or not np.array_equal(mol.atom_coords(), atoms)
                or not np.array_equal(grids.coords, coords) or not np.array_equal(grids.weights, weights)
                or not np.allclose(mf.make_rdm1(), dm, rtol=0, atol=1.e-10)):
            raise RuntimeError('stale Skala response after a change of reference or quadrature')
        d, batch = _directions(dm1, dm.shape, hermi)
        if hermi == 2:
            return np.zeros_like(d)
        if triplet:
            v = _apply(kernel, np.stack((d, -d))*.5, batch, True)
            return .5*(v[0]-v[1])
        v = _apply(kernel, d, batch, unrestricted)
        if with_j:
            total = d.sum(0) if unrestricted else d
            v += mf.get_j(mol, total, hermi=1)
        return v
    return response


def polarizability(mf, freq=0., *, tol=1.e-7, max_cycle=80):
    """Clamped-nuclei dipole polarizability in a.u., with diagnostics."""
    from ._polar_response import susceptibility

    _reference(mf)
    if (not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1):
        raise ValueError('use a positive tolerance and iteration limit')
    if (not isinstance(freq, Complex) or isinstance(freq, bool) or not np.isfinite(freq)
            or (freq.real and freq.imag)):
        raise ValueError('use a real or purely imaginary frequency in atomic units')
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    try:
        alpha, residual = susceptibility(mf, r, np, tol, max_cycle, freq)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError('singular Skala electric response, check the driving frequency') from exc
    if not np.isfinite(alpha).all():
        raise RuntimeError('non-finite Skala response, check the driving frequency')
    return dict(frequency=freq, dipole_dipole=alpha, residual=residual,
                reciprocity_error=float(np.max(abs(alpha-alpha.T))))
