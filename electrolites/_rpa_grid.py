"""GPU derivative of P . Vxc[D] on the actual, moving RPA reference grid."""
import ctypes
from types import SimpleNamespace

import cupy as cp

from ._td_grid import _ao, _density, _spatial


def check(mf):
    """Reject XC CPU fallback and unsupported grid rules before integration."""
    from gpu4pyscf.dft import gen_grid, libxc, radi
    from gpu4pyscf.scf.uhf import UHF

    ni, grids = mf._numint, mf.grids
    if getattr(ni, 'libxc', None) is not libxc:
        raise NotImplementedError('RPA grid response requires the GPU4PySCF libxc interface')
    kind = ni._xc_type(mf.xc)
    if mf.do_nlc() or kind not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('RPA GPU grid response requires semilocal XC')
    spin = int(isinstance(mf, UHF))
    # GPU4PySCF can silently send the entire density to CPU libxc.
    try:
        components = ni._init_xcfuns(mf.xc, spin)
    except NotImplementedError as exc:
        raise NotImplementedError('RPA GPU grid response excludes Laplacian XC') from exc
    if not components or not all(x.on_gpu for x, _ in components):
        raise NotImplementedError(f'RPA grid response requires GPU libxc support for {mf.xc}')
    if not isinstance(grids, gen_grid.Grids):
        raise NotImplementedError('RPA GPU grid response requires atom-centered GPU grids')
    if grids.radii_adjust not in (None, radi.treutler_atomic_radii_adjust):
        raise NotImplementedError('RPA GPU grid response requires Treutler or no radii adjustment')
    try:
        gen_grid.get_C_interface_scheme_id(grids.becke_scheme)
    except ValueError as exc:
        raise NotImplementedError('RPA GPU grid response: unsupported partition scheme') from exc
    return kind


def _partition(mol, block):
    """Match gen_grid.get_partition for arbitrary retained points, in SCF order."""
    from gpu4pyscf.dft import gen_grid, radi

    atoms = cp.asarray(mol.atom_coords(), order='F')
    w = block.quadrature_weights.copy()
    scheme = gen_grid.get_C_interface_scheme_id(block.becke_scheme)
    # The partition kernel and the derivative kernel use opposite conventions
    # for the antisymmetric radius offset. get_dweight_dA handles the latter.
    offsets = (None if block.radii_adjust is None else
               -radi.get_treutler_fac(mol, block.atomic_radii))

    def ptr(a):
        return ctypes.c_void_p(a.data.ptr if a is not None else None)

    status = gen_grid.libgdft.GDFTbecke_partition_weights(
        ptr(w), ptr(block.coords), ptr(atoms), ptr(offsets), ptr(block.atm_idx),
        ctypes.c_int(w.size), ctypes.c_int(mol.natm), ctypes.c_int(scheme))
    if status:
        raise RuntimeError('RPA GPU grid response: partition evaluation failed')
    return w


def _blocks(mf, size):
    """Preserve sorting and the SCF pruning mask. Never pass padding to CUDA."""
    from gpu4pyscf.hessian.rks import get_dweight_dA

    mol, grids = mf.mol, mf.grids
    if grids.coords is None:
        grids.build()
    if mf._numint.gdftopt is None:
        mf._numint.build(mol, grids.coords)
    xyz, weights = grids.coords, grids.weights
    owner = getattr(grids, 'atm_idx', None)
    raw = getattr(grids, 'quadrature_weights', None)
    if owner is None or raw is None:
        raise NotImplementedError('RPA GPU grid response requires atomic owners and quadrature weights')
    n = len(xyz)
    if (not all(isinstance(a, cp.ndarray) for a in (xyz, owner, raw, weights))
            or xyz.shape != (n, 3) or any(a.shape != (n,) for a in (owner, raw, weights))
            or owner.dtype != cp.int32 or any(a.dtype != cp.float64 for a in (xyz, raw, weights))):
        raise ValueError('RPA GPU grid response: inconsistent grid shape or dtype')
    # Global padding has owner -1, per-atom padding repeats a valid owner.
    # A point with zero *partitioned* weight can be a genuine quadrature point.
    mask = raw != 0
    bad = (owner < -1) | (owner >= mol.natm) | ((owner == -1) & mask) | (~mask & (weights != 0))
    if bool(bad.any()) or not bool(mask.any()) or not bool(cp.isfinite(xyz).all()):
        raise ValueError('RPA GPU grid response: invalid owners, coordinates or padding')
    active = cp.flatnonzero(mask)
    for i in range(0, len(active), size):
        idx = active[i:i+size]
        block = SimpleNamespace(coords=cp.asfortranarray(xyz[idx]), atm_idx=owner[idx],
                                quadrature_weights=raw[idx], radii_adjust=grids.radii_adjust,
                                atomic_radii=grids.atomic_radii, becke_scheme=grids.becke_scheme)
        w = weights[idx]
        # Reordering just coords and weights leaves plausible but stale owners.
        # A different partition or user-rescaled weights also need a different dw.
        if not bool(cp.allclose(_partition(mol, block), w, rtol=1e-12, atol=1e-14)):
            raise ValueError('RPA GPU grid response: SCF weights do not match the atomic partition')
        yield block.atm_idx, block.coords, w, get_dweight_dA(mol, block)


def xc_cross(mf, d0, p, *, block_size=8192):
    """Fixed-AO-density mixed derivative. RKS inputs are per spin as in RPA."""
    from gpu4pyscf.lib.cupy_helper import get_avail_mem

    kind = check(mf)
    mol, ni = mf.mol, mf._numint
    nspin = len(d0)
    if nspin == 1:
        d0, p = 2*d0, 2*p
    # Bound AO derivatives, spatial contractions, XC Hessian and weight response.
    per_point = 8 * (32*mol.nao + 8*mol.natm + 512)
    size = min(block_size, int(get_avail_mem() * .25 / per_point))
    if size < 1:
        raise MemoryError('Insufficient device memory for RPA grid response')
    centers = cp.zeros((3, mol.nao))
    moving = cp.zeros((mol.natm, 3))
    for owner, coords, weight, dw in _blocks(mf, size):
        ao = _ao(mf, coords, 1 if kind == 'LDA' else 2, cp)
        rho, rhop = (cp.stack([_density(ao, dm, kind, cp) for dm in group])
                     for group in (d0, p))
        arg = rho[:, 0] if kind == 'LDA' else rho
        v, f = ni.eval_xc_eff(mf.xc, arg if nspin == 2 else arg[0],
                              deriv=2, xctype=kind, spin=nspin-1)[1:3]
        v = v.reshape(rho.shape)
        # The XC Hessian acts on both spin and density-component indices.
        r = rhop.reshape(-1, len(weight))
        u = cp.einsum('ijg,jg->ig', f.reshape(len(r), len(r), -1), r).reshape(rho.shape)
        moving += dw @ (v*rhop).sum(axis=(0, 1))
        # Opposite signs for AO centers and points, with different atom assignments.
        spatial = cp.zeros((3, len(weight), mol.nao))
        for s in range(nspin):
            spatial += _spatial(ao, p[s], weight*v[s], cp)
            spatial += _spatial(ao, d0[s], weight*u[s], cp)
        centers -= spatial.sum(axis=1)
        for k, values in enumerate(spatial.sum(axis=2)):
            moving[:, k] += cp.bincount(owner, weights=values, minlength=mol.natm)
    atoms = cp.stack([centers[:, i:j].sum(axis=1) for i, j in mol.aoslice_by_atom()[:, 2:]])
    result = atoms + moving
    if not bool(cp.isfinite(result).all()):
        raise FloatingPointError('RPA GPU grid response: nonfinite XC or partition derivative')
    return result
