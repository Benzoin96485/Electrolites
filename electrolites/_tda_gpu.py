"""GPU4PySCF shell-direct derivatives for the restricted TDA Lagrangian."""
from copy import copy
import sys
from types import FunctionType

import cupy as cp
import numpy as np
from gpu4pyscf.grad import rhf as grad
from gpu4pyscf.grad import tdrhf as td_grad
from gpu4pyscf.hessian import rhf as hess
from gpu4pyscf.lib.cupy_helper import get_avail_mem

from ._tda_integrals import _derivatives, _operators


def check_reference(td, *, tda_only=True):
    """Do not mix CPU SCF actions with a CuPy orbital array."""
    from gpu4pyscf.scf.hf import RHF
    from gpu4pyscf.tdscf.rhf import TDA, TDHF
    drivers = TDA if tda_only else (TDA, TDHF)
    if not isinstance(td._scf, RHF) or not isinstance(td, drivers):
        methods = 'TDA' if tda_only else 'TDA or full TD'
        raise NotImplementedError(f'use native GPU4PySCF RHF/RKS and {methods} drivers')
    if td._scf.mo_coeff.dtype != cp.float64:
        raise NotImplementedError('GPU TD derivatives require double precision orbitals')


def _optional_queues(workers, hybrid=True):
    """Bytes still to be allocated by active Electrolites J/K patches."""
    total = 0
    # Importing these modules installs their patches. Only inspect drivers
    # already active, including those imported as dependencies of others.
    for name in ('fastk', 'fastjk', 'fasttdejk'):
        if not hybrid and name != 'fasttdejk':
            continue
        mod = sys.modules.get(f'{__package__}.{name}')
        if not getattr(mod, '_PATCHED', False) or getattr(mod, '_OFF', False):
            continue
        driver = mod.E if name == 'fasttdejk' else mod
        pool = workers*driver.BLOCKS_PER_SM*driver.POOL_STRIDE
        if not driver._workspace.cache_info().currsize:
            tail = 3 if name == 'fastjk' else 1
            total += 4*(pool+1+workers*hess.QUEUE_DEPTH+tail)
            if name == 'fasttdejk':
                total += 8*workers*hess.DD_CACHE_MAX
        if name == 'fastk' and not driver._lanes.cache_info().currsize:
            total += 4*(pool+1)*max(driver.LANES, 0)
    return total


def workspace(mol, pairs, second, hybrid=True, *, batch=None):
    """Include native Rys task queues and the Cartesian density buffers."""
    angular, primitives, contractions = mol._bas[:, 1:4].T
    lmax = angular.max()
    if lmax > hess.LMAX or lmax >= len(td_grad.DD_CACHE_MAX):
        raise NotImplementedError('GPU TDA Hessian requires angular momenta through g')
    workers = hess.gpu_specs['multiProcessorCount']
    # The TD gradient contracts three density pairs at once. For f and g
    # shells this cache can be larger than the one used in the Hessian.
    cache = max(3*td_grad.DD_CACHE_MAX[lmax], hess.DD_CACHE_MAX if second else 0)
    queue = workers*(4*hess.QUEUE_DEPTH+8*cache)+_optional_queues(workers, hybrid)
    # The sorted Cartesian basis can decontract multi-column shells.
    copies = np.where(contractions == 1, 1, np.maximum(primitives, contractions))
    n = int(copies @ ((angular+1)*(angular+2)//2))
    rows = max(batch or 3*mol.natm, min(32, pairs)) if second else 4
    return 1e-6*float(queue+8*6*rows*n*n)


def check_memory(work):
    available = get_avail_mem()
    pool = cp.get_default_memory_pool()
    if pool.get_limit():
        available = min(available, pool.get_limit()-pool.used_bytes())
    if work*1e6 > available:
        raise MemoryError(f'estimated TD workspace {work:.1f} MB exceeds available GPU memory')


def grid_blocks(mf, size, second):
    """Gather parent-atom blocks of the actual SCF grid for GDFT derivatives."""
    from gpu4pyscf.dft.radi import get_treutler_fac
    from gpu4pyscf.hessian.rks import get_dweight_dA, get_d2weight_dAdB

    mol, g = mf.mol, mf.grids
    m = 3*mol.natm
    xyz = cp.asarray(mol.atom_coords())
    distances = cp.linalg.norm(xyz[:, None]-xyz, axis=2)
    cp.fill_diagonal(distances, 1.)
    adjust = get_treutler_fac(mol, g.atomic_radii) if g.radii_adjust else cp.zeros_like(distances)
    for a in range(mol.natm):
        indices = cp.flatnonzero(g.atm_idx == a)
        for start in range(0, len(indices), size):
            idx = indices[start:start+size]
            block = copy(g)
            block.coords = cp.asfortranarray(g.coords[idx])
            block.atm_idx = g.atm_idx[idx]
            block.quadrature_weights = g.quadrature_weights[idx]
            # Check the same moving Becke partition as in the CPU path.
            r = cp.linalg.norm(block.coords-xyz[:, None], axis=2)
            x = (r[:, None]-r[None])/distances[:, :, None]
            x += adjust[:, :, None]*(1-x*x)
            for _ in range(3):
                x = .5*x*(3-x*x)
            # The redundant diagonal factor 1/2 cancels in normalization.
            product = cp.prod(.5*(1.-x), axis=1)
            expected = block.quadrature_weights*product[a]/cp.sum(product, axis=0)
            if not cp.allclose(expected, g.weights[idx], rtol=1e-9, atol=1e-12):
                raise ValueError('grid weights inconsistent with Becke partition')
            first = get_dweight_dA(mol, block).reshape(m, -1)
            h = None
            if second:
                h = get_d2weight_dAdB(mol, block).transpose(0, 2, 1, 3, 4).reshape(m, m, -1)
            yield a, block.coords, g.weights[idx], first, h


def _skew_k(mol, dm):
    """Collect the odd transpose parity of the unsymmetrized K derivative.

    The Rys driver accumulates ik <- jl, il <- jk, jk <- il and jl <- ik
    before exchanging the AO pairs. For a skew density the pair exchange
    subtracts the transpose. Bind only the last reduction in a private
    function namespace so the shared GPU4PySCF driver is never modified.
    """
    driver = hess._get_jk_ip1
    if not isinstance(driver, FunctionType) or 'transpose_sum' not in driver.__code__.co_names:
        raise NotImplementedError('unsupported GPU4PySCF K derivative reduction')
    namespace = dict(driver.__globals__, transpose_sum=lambda x: x-x.swapaxes(-1, -2))
    odd = FunctionType(driver.__code__, namespace, driver.__name__,
                       driver.__defaults__, driver.__closure__)
    return odd(mol, dm, with_j=False)[1]


def surface_first(field):
    """Direct electron/surface derivative contractions on the actual cavity."""
    from gpu4pyscf.gto.int3c1e_ip import int1e_grids_ip1
    mol = field.mol
    dv = cp.stack([int1e_grids_ip1(mol, field.grid, charge_exponents=field.exponents,
                                   dm=2*d, intopt=field.opt) for d in field.dm])
    dbq = cp.zeros((3, mol.natm, 3, mol.nao, mol.nao))
    # A grid point moves with its parent. The center derivative is
    # the opposite of the contribution from the attached points.
    for a, (i, j) in enumerate(field.slices):
        if i < j:
            for k, q in enumerate(field.q):
                dbq[k, a] = -int1e_grids_ip1(mol, field.grid[i:j],
                                             charge_exponents=None if field.exponents is None else field.exponents[i:j],
                                             charges=q[i:j], intopt=field.opt)
    total = -dbq.sum(axis=1)
    for a, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        dbq[:, a, :, lo:hi] += total[:, :, lo:hi]
    return dv, dbq


def _eri_first(mol, terms):
    for dm, target, u, v, parity in terms:
        if parity == -1:
            if v:
                target += v*_skew_k(mol, dm)
        elif u or v:
            vj, vk = hess._get_jk_ip1(mol, dm, with_j=bool(u), with_k=bool(v))
            if u:
                target += u*vj
            if v:
                target += v*vk


def first(mf, ground, diff, p, exchange, singlet):
    """Derivatives in the AO frame using the full AO identity as the MO map."""
    mol = mf.mol
    method = mf.nuc_grad_method()
    n = mol.nao
    core = grad.get_grad_hcore(method, cp.eye(n), cp.ones(n))
    ds = method.get_ovlp(mol)
    overlap = cp.zeros_like(core)
    for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        overlap[atom, :, lo:hi] = ds[:, lo:hi]
    overlap = overlap+overlap.swapaxes(-1, -2)
    values = _derivatives(mol, core, ground, diff, p, exchange, singlet, _eri_first)
    dims = (2, -1, n, n) if ground.ndim == 3 else (-1, n, n)
    return (overlap.reshape(-1, n, n), *(x.reshape(dims) for x in values))


def second(mf, d, r, p, w, exchange, singlet):
    """Evaluate the stationary quadratic forms directly with the Rys kernels."""
    mol = mf.mol
    method = mf.Hessian()
    total = d+r if d.ndim == 2 else (d+r).sum(axis=0)
    h = hess._hcore_energy(method, total, w)+cp.asarray(method.hess_nuc(mol))
    # The two-density Rys contraction takes J of the sum and twice
    # the sum of the individual K forms. Using P and P.T gives 4 J(P+)
    # and 4 [K(P+) + K(P-)] in a single pass, including skew exchange.
    if p.ndim == 3:
        channels = [((p[0]+s*p[1])/np.sqrt(2.), s == 1) for s in (1, -1)]
    else:
        channels = [(p, singlet)]
    for omega, j, k in _operators(exchange):
        with mol.with_range_coulomb(omega):
            opt = hess._VHFOpt(mol).build()
            # Q(X) = j X.J(X)/2 - k X.K(X)/4. The charge term equals
            # Q(D+R) - Q(R).
            h += hess._partial_ejk_ip2(mol, d+r, opt, j, k)
            h -= hess._partial_ejk_ip2(mol, r, opt, j, k)
            for q, charge in channels:
                if charge*j or k:
                    h += hess._partial_ejk_ip2(mol, cp.stack((q, q.T)), opt, int(charge)*j, k)
    return h.transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)
