"""Fixed-grid RKS nuclear perturbations without in-place XC contractions.

For unpatched GPU4PySCF, keep the five-component density derivative and
its image under f_xc in separate arrays (W23). Work in the supplied
reference's MO frame, with no change to process-wide Hessian methods.
"""
import sys

import numpy as np

from ._population import array_module


def _xc(mf, d, occupied, h1, xp):
    from ._td_grid import _ao, _blocks, _density
    from ._tda_grid import _density1, _potential

    c = mf.mo_coeff
    # Four AO components and three displacements at a time. Tile the grid
    # to cap the number of AO values per derivative.
    size = max(32, min(4096, (1 << 20)//mf.mol.nao))
    slices = mf.mol.aoslice_by_atom()[:, 2:]
    for coords, weights, _, _ in _blocks(mf, xp, size, False):
        ao = _ao(mf, coords, 2, xp)
        a = ao[:4]
        rho = _density(a, d, 'MGGA', xp)
        v, f = mf._numint.eval_xc_eff(mf.xc, rho, deriv=2, xctype='MGGA', spin=0)[1:3]
        da = xp.zeros((3, *a.shape))
        for atom, (p, q) in enumerate(slices):
            for i, ix in enumerate(([1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9])):
                da[i, :, :, p:q] = -ao[ix, :, p:q]
            dr = _density1(a, da, d, 'MGGA')
            dv = xp.einsum('ijg,xjg->xig', f, dr)
            deriv = _potential(a, da, v*weights, dv*weights)[1]
            h1[atom] += c.T @ deriv @ occupied
            da[:, :, :, p:q] = 0.


def make_h1(driver, mf, exchange=None):
    """Use the local operator only for affected fixed-grid RKS drivers."""
    c, occ = mf.mo_coeff, mf.mo_occ
    patch = sys.modules.get(__package__+'.fastxchess')
    if (occ.ndim != 1 or not hasattr(mf, 'xc') or array_module(c) is np
            or getattr(driver, 'grid_response', False)
            or mf._numint._xc_type(mf.xc) != 'MGGA'
            or (patch is not None and patch.stats()['inplace_repaired'])):
        return driver.make_h1(c, occ)
    return fixed_grid(mf, exchange)


def fixed_grid(mf, exchange=None, *, h1=None):
    """Add fixed-grid XC and JK terms to the core derivative in MO pairs.

    Supplying the core block allows a different scalar ECP derivative
    without changing the grid optimizer's reference molecule. The supplied
    buffer is updated in place.
    """
    from gpu4pyscf.grad.rhf import get_grad_hcore

    if mf.do_nlc() or getattr(mf, 'only_dfj', False):
        raise NotImplementedError('fixed-grid meta-GGA needs semilocal XC and consistent J/K')
    mol = mf.mol
    c, occ = mf.mo_coeff, mf.mo_occ
    o = c[:, occ > 0]
    d = 2.*(o @ o.T)
    if exchange is None:
        exchange = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    omega, alpha, hyb = exchange[:3]
    if h1 is None:
        h1 = get_grad_hcore(mf.Gradients())
    _xc(mf, d, o, h1, array_module(c))
    fit = getattr(mf, 'with_df', None)
    if fit is None:
        _direct(mol, c, d, o, h1, omega, alpha, hyb)
    else:
        from gpu4pyscf.df.hessian.rhf import _get_veff
        if fit.intopt is None:
            fit.build(build_cderi=False)
        h1 += _get_veff(fit.intopt, c, occ, 1., hyb)
        if abs(omega) > 1.e-10 and abs(alpha-hyb) > 1.e-10:
            h1 += _get_veff(fit.intopt, c, occ, 0., alpha-hyb, omega)
    pcm = getattr(mf, 'with_solvent', None)
    if pcm is not None:
        # Fixed-density derivative only. The induced charges enter CPHF.
        from gpu4pyscf.solvent.hessian.pcm import analytical_grad_vmat
        h1 += analytical_grad_vmat(pcm, d, c, occ, atmlst=range(mol.natm))
    return h1


def _direct(mol, c, d, o, h1, omega, alpha, hyb):
    from gpu4pyscf.hessian.rhf import _get_jk_ip1
    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    from ._tda_integrals import _operators

    # Reserve at most half of the remaining memory for AO J/K derivatives.
    step = max(1, int(get_avail_mem()//(2*8*3*mol.nao_cart()**2*3)))
    for w, j, k in _operators([(hyb, 0.), (alpha-hyb, omega)]):
        if not (j or k):
            continue
        with mol.with_range_coulomb(w):
            for start in range(0, mol.natm, step):
                end = min(start+step, mol.natm)
                vj, vk = _get_jk_ip1(mol, d, with_j=bool(j), with_k=bool(k),
                                     atoms_slice=(start, end))
                for i, atom in enumerate(range(start, end)):
                    if j:
                        h1[atom] += c.T @ vj[i] @ o
                    if k:
                        h1[atom] -= (.5*k)*(c.T @ vk[i] @ o)
                del vj, vk
