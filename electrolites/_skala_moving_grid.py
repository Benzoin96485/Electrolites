"""Explicit Skala XC curvature and mixed AO potential derivatives.

Only the nodes attached to an atom move with that atom.  The unpartitioned
radial and angular quadrature stays fixed.  Differentiate the original Becke
partition and the local second-order expansion of the moving AOs together
with a single, nonlocal model evaluation.
"""
import numpy as np
from pyscf import dft

from . import _skala


def _partition(grids, atoms, points, owners, raw):
    """Differentiable Becke weights at atom-centred quadrature points."""
    import torch
    radii = grids.radii_adjust
    if (grids.becke_scheme is not dft.gen_grid.original_becke or radii not in
            (None, dft.radi.treutler_atomic_radii_adjust, dft.radi.becke_atomic_radii_adjust)):
        raise NotImplementedError('Skala Hessian requires the original Becke partition')
    if radii is not None:
        adjust = radii(grids.mol, grids.atomic_radii)
    dist = torch.linalg.vector_norm(atoms[:, None] - points, dim=-1)
    if dist.min() < 1.e-12:
        raise ValueError('a quadrature point coincides with a nucleus')
    products = [torch.ones_like(raw) for _ in atoms]
    for i in range(len(atoms)):
        for j in range(i):
            r = torch.linalg.vector_norm(atoms[i]-atoms[j])
            if r < 1.e-10:
                raise ValueError('coincident nuclei in Becke partition')
            mu = (dist[i]-dist[j])/r
            if radii is not None:
                mu = mu + float(adjust(i, j, 0.))*(1.-mu.square())
            for _ in range(3):
                mu = .5*mu*(3.-mu.square())
            products[i] = products[i] * (.5-.5*mu)
            products[j] = products[j] * (.5+.5*mu)
    partition = torch.stack(products)
    return raw * partition.gather(0, owners[None])[0]/partition.sum(0)


def _moving_features(mf, dm, delta):
    """A map with the same value, Jacobian and Hessian as the SCF feature map at zero."""
    import torch
    mol, grids, device = mf.mol, mf.grids, dm.device
    inputs = _skala._layout(mol, grids, device)
    sizes = inputs['atomic_grid_sizes'].tolist()
    owners = torch.as_tensor(np.repeat(np.arange(mol.natm), sizes), device=device)
    atoms = inputs['coarse_0_atomic_coords'] + delta
    points = inputs['grid_coords'] + delta[owners]
    weights = _partition(grids, atoms, points, owners, inputs['atomic_grid_weights'])
    original = inputs['grid_weights']
    if not torch.allclose(weights, original, rtol=1.e-10, atol=1.e-12):
        raise ValueError('Becke partition does not reproduce the SCF weights')
    # Retain the SCF value to the last bit while using the derivatives above.
    inputs.update(grid_coords=points, coarse_0_atomic_coords=atoms,
                  grid_weights=original + (weights-weights.detach()))

    # Derivatives of (phi, phi_x, phi_y, phi_z) in PySCF's deriv=3 packing.
    # Row order is x,y,z,xx,xy,xz,yy,yz,zz.
    indices = torch.tensor([[1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9],
                            [4, 10, 11, 12], [5, 11, 13, 14], [6, 12, 14, 15],
                            [7, 13, 16, 17], [8, 14, 17, 18], [9, 15, 18, 19]], device=device)
    slices = mol.aoslice_by_atom()[:, 2:]
    centers = torch.as_tensor(np.repeat(np.arange(mol.natm), slices[:, 1]-slices[:, 0]),
                              device=device)
    blocks = []
    start = 0
    for i, size in enumerate(sizes):
        x, y, z = (delta[i]-delta[centers]).T
        shifts = torch.stack([x, y, z, .5*x*x, x*y, x*z, .5*y*y, y*z, .5*z*z])
        for first in range(start, start+size, mf.block_size):
            sl = slice(first, min(first+mf.block_size, start+size))
            ao = dft.numint.eval_ao(mol, grids.coords[sl], deriv=3)
            t = torch.as_tensor(ao, device=device)
            local = t[:4] + torch.einsum('xani,xi->ani', t[indices], shifts)
            blocks.append(_skala._local(local, dm))
        start += size
    for name, values in zip(('density', 'grad', 'kin'), zip(*blocks)):
        inputs[name] = torch.cat(values, dim=-1)
    return inputs


def explicit_xc(mf, dm):
    """Return E_R, E_RR and E_RP at fixed AO density in Cartesian order."""
    import torch

    mf._check_grid()
    n = mf.mol.natm
    with torch.enable_grad():
        p = torch.as_tensor(dm, device=mf.device).detach().requires_grad_()
        delta = p.new_zeros(n, 3, requires_grad=True)
        features = _moving_features(mf, p, delta)
        exc = mf._model.get_exc(features)
        grad, = torch.autograd.grad(exc, delta, create_graph=True)
        if not torch.isfinite(exc).all() or not torch.isfinite(grad).all():
            raise FloatingPointError('non-finite Skala XC energy or gradient')
        h = p.new_empty(n*3, n, 3)
        mixed = p.new_empty(n*3, *p.shape)
        for row, entry in enumerate(grad.ravel()):
            h[row], mixed[row] = torch.autograd.grad(
                entry, (delta, p), retain_graph=(row+1 < n*3))
        if not torch.isfinite(h).all() or not torch.isfinite(mixed).all():
            raise FloatingPointError('non-finite Skala XC second derivative')
    return (grad.detach().cpu().numpy(), h.reshape(n, 3, n, 3).transpose(1, 2).cpu().numpy(),
            mixed.reshape(n, 3, *p.shape).cpu().numpy())
