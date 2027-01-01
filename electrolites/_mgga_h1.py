"""Fixed-grid RKS nuclear perturbations without in-place XC contractions.

For unpatched GPU4PySCF, keep the five-component density derivative and
its image under f_xc in separate arrays (W23). Work in the supplied
reference's MO frame, with no change to process-wide Hessian methods.
"""
import sys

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


def make_h1(driver, mf, exchange):
    """Conventional all-electron solute only. Add the solvent terms separately."""
    from gpu4pyscf.grad.rhf import get_grad_hcore
    from gpu4pyscf.hessian.rhf import _get_jk_ip1
    from gpu4pyscf.lib.cupy_helper import get_avail_mem
    from ._tda_integrals import _operators

    c, occ = mf.mo_coeff, mf.mo_occ
    patch = sys.modules.get(__package__+'.fastxchess')
    if patch is not None and patch.stats()['inplace_repaired']:
        return driver.make_h1(c, occ)
    xp = array_module(c)
    mol = mf.mol
    o = c[:, occ > 0]
    d = 2.*(o @ o.T)
    h1 = get_grad_hcore(mf.Gradients())
    _xc(mf, d, o, h1, xp)
    omega, alpha, hyb = exchange[:3]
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
    return h1
