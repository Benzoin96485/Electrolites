"""Moving-grid correction to a PySCF semilocal SCF Hessian under pressure.

PySCF 2.13 has fixed-coordinate semilocal XC terms in partial_hess_elec
and make_h1. Here only their difference from the moving-grid terms is
assembled. GPU4PySCF supplies its own moving-grid implementation.
"""
import numpy as np
from pyscf.dft import gen_grid, radi

from . import _td_grid
from ._tda_grid import _INDEX, _blocks, _density1, _dual, _pair, _potential


def motion(mf):
    """Return corrections for the explicit Hessian and the spin AO derivatives."""
    mol, grid, ni = mf.mol, mf.grids, mf._numint
    kind = ni._xc_type(mf.xc)
    if mf.do_nlc() or kind not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('moving pressure Hessians require LDA, GGA or tau meta-GGA')
    radii = (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)
    if (grid.becke_scheme is not gen_grid.original_becke or grid.radii_adjust not in radii
            or getattr(grid, 'atm_idx', None) is None
            or getattr(grid, 'quadrature_weights', None) is None):
        raise NotImplementedError('moving pressure Hessians require standard atomic Becke grids')
    dms = np.asarray(mf.make_rdm1()).reshape(-1, mol.nao, mol.nao)
    n, ns, m = mol.natm, len(dms), 3*mol.natm
    spin = ns-1
    ao_atoms = mol.aoslice_by_atom()[:, 2:]
    shift = -np.repeat(np.eye(n), ao_atoms[:, 1]-ao_atoms[:, 0], axis=1)
    h = np.zeros((m, m))
    v1 = np.zeros((ns, m, mol.nao, mol.nao))
    labels = list(_INDEX)[:1 if kind == 'LDA' else 4]
    words = 14*m*len(labels)*mol.nao+12*m*m
    size = int(min(2048, mf.max_memory*2.e5/(8*words)))
    if size < 1:
        raise MemoryError('max_memory too small for a pressure Hessian grid block')
    for owner, coords, w, dw, d2w in _blocks(mf, size):
        xyz = slice(3*owner, 3*owner+3)
        ao = _td_grid._ao(mf, coords, 2+int(kind != 'LDA'), np)

        def fields(*axes):
            return ao[[_INDEX[tuple(sorted(k+axes))] for k in labels]]

        a = fields()
        ar = np.stack([fields(i) for i in range(3)])
        a1 = (shift[:, None, None, None, :]*ar).reshape((m,)+a.shape)
        rho = np.stack([_td_grid._density(a, d, kind, np) for d in dms])
        nr = rho.shape[1]
        arg = rho[:, 0] if kind == 'LDA' else rho
        e, v, f = ni.eval_xc_eff(mf.xc, arg if spin else arg[0], deriv=2,
                                  xctype=kind, spin=spin)[:3]
        v = v.reshape(ns, nr, -1)
        f = f.reshape(ns*nr, ns*nr, -1)
        dr = np.concatenate([_density1(a, a1, d, kind) for d in dms], axis=1)
        # A spatial derivative at a grid point translates all AOs oppositely.
        ds = -dr.reshape(n, 3, ns*nr, -1).sum(axis=0)
        dv = np.einsum('ijg,xjg->xig', f, ds)
        # Spatial derivative of a fixed-grid nuclear derivative.
        mixed = _pair(dr, dv*w)
        dv = dv.reshape(3, ns, nr, -1)
        for j, d in enumerate(dms):
            u = w*v[j]
            mixed += _pair(a1, _dual(ar, u) @ d)
            adj = _dual(a, u) @ d
            for i, k in np.ndindex(3, 3):
                mixed[i::3, k] += shift @ np.einsum('qgp,qgp->p', fields(i, k), adj)
            v1[j, xyz] += _potential(a, ar, u, dv[:, j]*w)[1]
            v1[j] += _potential(a, None, u, dw[:, None]*v[j])[1]
        h[:, xyz] += mixed
        h[xyz] += mixed.T
        h[xyz, xyz] -= mixed.reshape(n, 3, 3).sum(axis=0)
        # The moving density includes the first-order displacement of its grid.
        dr[xyz] += ds
        weight = dw @ np.einsum('uig,ig->ug', dr, v.reshape(ns*nr, -1)).T
        h += weight+weight.T+d2w @ (e.reshape(-1)*rho[:, 0].sum(axis=0))
    return h.reshape(n, 3, n, 3).transpose(0, 2, 1, 3), v1.reshape(ns, n, 3, mol.nao, mol.nao)
