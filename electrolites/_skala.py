"""Full-grid Skala 1.1 inference and AO / grid pullbacks.

The model couples points on different atoms. Only the linear algebra that
maps AO values to local features and back is split into independent blocks.
"""
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from pyscf import dft
from pyscf.grad.rks import grids_response_cc

from ._ecp_grid import response_grid

# Original public Microsoft Skala 1.1 artifacts (protocol 2), also pinned
# in skala.functional._hashes. No model weights in this package.
_DIGEST = {
    'cpu': '0c8432ac3f03c8f1276372df9aca5b7ee7f8939d47a8789eb158976e89aa0606',
    'cuda': 'f77be6002d873c0a2384b6df7850d32bbec519036344ff5fdde9730c6f9a4326',
}


def load(checkpoint, device):
    import torch
    device = torch.device(device)
    if device.type not in _DIGEST:
        raise ValueError('Skala supports cpu and cuda')
    data = Path(checkpoint).read_bytes()
    if sha256(data).hexdigest() != _DIGEST[device.type]:
        raise ValueError(f'expected the original Microsoft Skala 1.1 {device.type} checkpoint')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Skala CUDA inference requested without a CUDA device')
    # Deserialize exactly the verified bytes, irrespective of subsequent file changes.
    return torch.jit.load(io.BytesIO(data), map_location=device).eval(), device


def _local(ao, dm):
    """Spin density, its three derivatives and positive kinetic energy density."""
    import torch
    p = (dm + dm.mT) * .5
    if p.ndim == 2:
        p = torch.stack((p, p)) * .5
    phi, dphi = ao[0], ao[1:4]
    y = phi @ p
    rho = (phi * y).sum(-1)
    grad = 2 * (dphi * y[:, None]).sum(-1)
    tau = .5 * (dphi * (dphi @ p[:, None])).sum(-1).sum(1)
    return rho, grad, tau


def _layout(mol, grids, device):
    import torch
    if grids.coords is None:
        grids.build(mol, sort_grids=False)
    atoms = mol.atom_coords()
    raw = grids.gen_atomic_grids(mol)
    sizes, weights = [], []
    start = 0
    for i, center in enumerate(atoms):
        points, w = raw[mol.atom_symbol(i)]
        block = grids.coords[start:start+len(w)]
        if block.shape != points.shape or not np.allclose(block, points+center, rtol=0, atol=1.e-12):
            raise ValueError('Skala requires the unpruned atom-major point order')
        start += len(w)
        sizes.append(len(w))
        weights.append(w)
    if start != len(grids.weights):
        raise ValueError('Skala does not accept padding or density screening')
    return dict(grid_coords=torch.as_tensor(grids.coords, device=device),
                grid_weights=torch.as_tensor(grids.weights, device=device),
                atomic_grid_weights=torch.as_tensor(np.concatenate(weights), device=device),
                atomic_grid_sizes=torch.tensor(sizes, device=device, dtype=torch.long),
                atomic_grid_size_bound_shape=torch.empty(max(sizes), 0, dtype=torch.long, device=device),
                coarse_0_atomic_coords=torch.as_tensor(atoms, device=device))


def _features(mol, grids, dm, device, block_size):
    inputs = _layout(mol, grids, device)
    inputs.update(_density_features(mol, grids, dm, device, block_size))
    return inputs


def _density_features(mol, grids, dm, device, block_size):
    import torch
    n = grids.size
    rho = dm.new_empty((2, n))
    grad = dm.new_empty((2, 3, n))
    tau = dm.new_empty((2, n))
    for first in range(0, n, block_size):
        sl = slice(first, first+block_size)
        ao = dft.numint.eval_ao(mol, grids.coords[sl], deriv=1)
        rho[:, sl], grad[:, :, sl], tau[:, sl] = _local(torch.as_tensor(ao, device=device), dm)
    return dict(density=rho, grad=grad, kin=tau)


def _adjoint(model, inputs, nuclear, *, create_graph=False):
    import torch
    keys = ['density', 'grad', 'kin']
    if nuclear:
        keys += ['grid_coords', 'grid_weights', 'coarse_0_atomic_coords']
    args = [inputs[k].requires_grad_() for k in keys]
    exc = model.get_exc(inputs)
    derivatives = torch.autograd.grad(exc, args, create_graph=create_graph)
    if not torch.isfinite(exc).all() or not all(torch.isfinite(x).all() for x in derivatives):
        raise FloatingPointError('non-finite Skala energy or first derivative')
    return float(exc.detach()), dict(zip(keys, derivatives))


def _weights(adj, sl):
    return tuple(adj[k][..., sl] for k in ('density', 'grad', 'kin'))


def _potential(mol, grids, dm, adj, block_size):
    import torch
    p = dm.detach().requires_grad_()
    v = torch.zeros_like(p)
    for first in range(0, grids.size, block_size):
        sl = slice(first, first+block_size)
        ao = dft.numint.eval_ao(mol, grids.coords[sl], deriv=1)
        features = _local(torch.as_tensor(ao, device=p.device), p)
        v += torch.autograd.grad(features, p, _weights(adj, sl))[0]
    return v.cpu().numpy()


def _nuclear(mol, grids, dm, adj, block_size):
    """Fixed density matrix derivative, with point, partition and AO motion."""
    import torch
    # Indices in PySCF's deriv=2 packing for d/dx,y,z of (phi, phi_x, phi_y, phi_z).
    deriv = ((1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))
    dw = adj['grid_weights'].cpu().numpy()
    dx = adj['grid_coords'].cpu().numpy()
    grad = adj['coarse_0_atomic_coords'].cpu().numpy().copy()
    basis = mol.aoslice_by_atom()[:, 2:]
    start = 0
    for i, (xyz, w, wr) in enumerate(grids_response_cc(response_grid(grids))):
        end = start + len(w)
        if (not np.allclose(xyz, grids.coords[start:end], rtol=0, atol=1.e-12) or
                not np.allclose(w, grids.weights[start:end], rtol=1.e-10, atol=1.e-12)):
            raise ValueError('grid response does not reproduce the SCF quadrature')
        grad += np.einsum('ixp,p->ix', wr, dw[start:end])
        grad[i] += dx[start:end].sum(0)
        for first in range(start, end, block_size):
            sl = slice(first, min(first+block_size, end))
            ao = dft.numint.eval_ao(mol, grids.coords[sl], deriv=2)
            t = torch.as_tensor(ao, device=dm.device)
            values = t[:4].detach().requires_grad_()
            b, = torch.autograd.grad(_local(values, dm), values, _weights(adj, sl))
            # An AO depends on (x_grid - R_center), so a co-moving point
            # contributes with opposite signs to the two parent atoms.
            force = torch.stack([(t[list(idx)] * b).sum((0, 1)) for idx in deriv]).cpu().numpy()
            grad[i] += force.sum(1)
            for j, (lo, hi) in enumerate(basis):
                grad[j] -= force[:, lo:hi].sum(1)
        start = end
    if start != grids.size:
        raise ValueError('incomplete grid response')
    return grad


def _density_matrix(mol, dm):
    dm = np.asarray(dm)
    nao = mol.nao_nr()
    if (dm.shape not in ((nao, nao), (2, nao, nao)) or dm.dtype.kind not in 'fiu'
            or not np.isfinite(dm).all()
            or not np.allclose(dm, dm.swapaxes(-2, -1), atol=1.e-11, rtol=0)):
        raise ValueError('expected a real finite restricted or two-spin density matrix')
    return np.ascontiguousarray(dm, dtype=np.float64)


def evaluate(model, device, mol, grids, dm, block_size, *, nuclear=False):
    """Return E_xc and either dE_xc/dD or the explicit dE_xc/dR."""
    import torch
    dm = _density_matrix(mol, dm)
    with torch.enable_grad():
        p = torch.as_tensor(dm, device=device)
        inputs = _features(mol, grids, p, device, block_size)
        energy, adj = _adjoint(model, inputs, nuclear)
        contract = _nuclear if nuclear else _potential
        return energy, contract(mol, grids, p, adj, block_size)
