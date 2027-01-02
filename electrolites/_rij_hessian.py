"""Fixed-density RI-J corrections to conventional nuclear derivatives."""
import numpy as np

from ._population import host


def copy_fit(obj, xp):
    """Keep Hessian cache resets local to a private copy of the SCF driver."""
    obj.with_df = obj.with_df.copy()
    if hasattr(obj.with_df, '_rsh_df'):
        obj.with_df._rsh_df = dict(obj.with_df._rsh_df)
    if xp is not np and hasattr(obj, 'grids'):
        obj.cphf_grids = obj.grids


def _cpu(mf, exact, h1, total, second):
    """Use the full auxiliary response in both the force and the energy."""
    from pyscf.df.hessian import rhf as df_rhf
    from pyscf.hessian import rhf
    if mf.mo_occ.ndim == 1:
        fit, direct = df_rhf, rhf
        terms = [h1]
    else:
        from pyscf.df.hessian import uhf as fit
        from pyscf.hessian import uhf as direct
        terms = h1

    driver = mf.Hessian()
    driver.auxbasis_response = 2
    mol = mf.mol
    slices = mol.aoslice_by_atom()
    for a, _, j, _ in fit._gen_jk(driver, mf.mo_coeff, mf.mo_occ, with_k=False):
        first, last, p, q = slices[a]
        left, right = rhf._get_jk(
            mol, 'int2e_ip1', 3, 's2kl',
            ['ji->s2kl', -total[:, p:q], 'lk->s1ij', -total],
            shls_slice=(first, last)+(0, mol.nbas)*3)
        left[:, p:q] += right
        delta = j-left-left.swapaxes(-2, -1)
        for f in terms:
            f[a] += delta
    if second:
        args = mf.mo_energy, mf.mo_coeff, mf.mo_occ
        if mf.mo_occ.ndim == 1:
            charge = args
        else:
            # PySCF 2.13's UHF J-only partial Hessian accesses an
            # unallocated K array. Factor the total density as 2CCᵀ.
            # No orbital energies enter the Coulomb term.
            occ = np.hstack([c[:, w > 0] for c, w in zip(mf.mo_coeff, mf.mo_occ)])
            charge = np.zeros(occ.shape[1]), occ/np.sqrt(2.), np.full(occ.shape[1], 2.)
        return (df_rhf._partial_hess_ejk(driver, *charge, with_k=False)[1]
                - direct._partial_hess_ejk(exact, *args)[1])


def _gpu(mf, h1, total, second):
    """Correct MO by occupied MO blocks without changing the parent DF object."""
    from gpu4pyscf.df.hessian.rhf import _jk_energy_per_atom
    from gpu4pyscf.hessian.rhf import _get_jk_ip1, _partial_ejk_ip2
    from gpu4pyscf.lib.cupy_helper import get_avail_mem

    mol = mf.mol
    c, w = mf.mo_coeff, mf.mo_occ
    fit = mf.with_df
    if fit.intopt is None:
        fit.build(build_cderi=False)
    if w.ndim == 1:
        from gpu4pyscf.df.hessian.rhf import _get_veff
        terms = [(h1, c, c[:, w > 0])]
        h1 += _get_veff(fit.intopt, c, w, 1., 0.)
    else:
        from gpu4pyscf.df.hessian.uhf import _get_veff
        terms = [(f, u, u[:, occ > 0]) for f, u, occ in zip(h1, c, w)]
        for f, x in zip(h1, _get_veff(fit.intopt, c, w, 1., 0.)):
            f += x
    block = max(1, int(get_avail_mem()//(2*8*3*mol.nao_cart()**2*3)))
    for a in range(0, mol.natm, block):
        b = min(a+block, mol.natm)
        j, _ = _get_jk_ip1(mol, total, with_k=False, atoms_slice=(a, b))
        for f, u, o in terms:
            f[a:b] -= u.T @ j @ o
        del j
    if second:
        return host(_jk_energy_per_atom(fit.intopt, total, k_factor=0.)
                    - _partial_ejk_ip2(mol, total, k_factor=0.))


def replace_coulomb(mf, exact, h1, xp, second):
    """Add RI-J minus exact J to h1 in place, returning the partial Hessian change.

    PySCF and GPU4PySCF DF Hessian drivers use fitted exchange regardless
    of only_dfj. Start from a direct driver so that K (also LR K) and XC
    remain untouched. The coupled equations use the actual fitted mf.
    """
    dm = mf.make_rdm1()
    total = dm if dm.ndim == 2 else dm.sum(axis=0)
    if xp is np:
        return _cpu(mf, exact, h1, total, second)
    return _gpu(mf, h1, total, second)
