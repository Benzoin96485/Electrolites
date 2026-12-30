"""Equilibrium SCF Hessian and solute dipole response on DRACO iSwiG spheres."""
from types import SimpleNamespace

import numpy as np
from pyscf import lib

from ._population import array_module, host
from ._pressure_hessian import _with_fock
from ._pressure_response import checked_solver


def _gpu_response(inner, solvent):
    """GPU4PySCF builds the MO CPHF potential without calling SCF.gen_response."""
    def response(mol, dms, mo_coeff, mo_occ, hermi=1, **kwargs):
        v = inner(mol, dms, mo_coeff, mo_occ, hermi=hermi, **kwargs)
        total = dms if dms.ndim == 3 else dms[0]+dms[1]
        dv = solvent._B_dot_x(total)

        def project(c, w):
            return (c.T @ dv @ c[:, w > 0]).reshape(len(total), -1)

        if mo_occ.ndim == 1:
            return v+project(mo_coeff, mo_occ)
        return v+solvent._xp.hstack([project(c, w) for c, w in zip(mo_coeff, mo_occ)])
    return response


def _gpu_rks_response(mf):
    """Project the complete equilibrium AO response, already including solvent.

    With GPU4PySCF 1.8.1 the separate Hessian MO path contracts the XC
    kernel into its own input. Repeated TPSS products can then differ
    for identical densities. Strip MO tags to keep the AO path throughout.
    """
    import cupy as cp
    vind = mf.gen_response(hermi=1)

    def response(mol, dms, mo_coeff, mo_occ, hermi=1, **kwargs):
        v = vind(cp.asarray(dms).view(cp.ndarray))
        return (mo_coeff.T @ v @ mo_coeff[:, mo_occ > 0]).reshape(len(dms), -1)
    return response


def _df_uks_partial(partial, mf):
    """Keep the complete auxiliary response on the PySCF 2.13 pure UKS path."""
    def calculate(*args, **kwargs):
        try:
            return partial(*args, **kwargs)
        except UnboundLocalError as exc:
            # PySCF 2.13.0 df/hessian/uhf.py reads a K intermediate at
            # auxbasis_response=2 even with with_k=False. Only in this
            # case request its construction, leaving the K weight zero.
            if 'rhok0a_Pl_' not in str(exc):
                raise
        ni = mf._numint

        class BuildK:
            @staticmethod
            def is_hybrid_xc(xc):
                return True

            def __getattr__(self, name):
                return getattr(ni.libxc, name)

        local = lib.view(ni, type(ni))
        local.libxc = BuildK()
        with lib.temporary_env(mf, _numint=local):
            return partial(*args, **kwargs)
    return calculate


def _apt(mf, mo1, total):
    """Atomic polar tensor of the relaxed solute, excluding apparent charges."""
    mol = mf.mol
    r = mol.intor('int1e_r')
    ip = mol.intor('int1e_irp').reshape(3, 3, mol.nao, mol.nao)
    mu = mol.atom_charges()[:, None, None]*np.eye(3)
    for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        mu[atom] += 2.*np.einsum('xyij,ij->yx', ip[:, :, :, lo:hi], total[:, lo:hi])
    unrestricted = getattr(mf.mo_occ, 'ndim', 2) == 2

    def spins(x):
        return x if unrestricted else (x,)

    for dc, c, w in zip(*map(spins, (mo1, mf.mo_coeff, mf.mo_occ))):
        c, w = host(c), host(w)
        rc = r @ (c[:, w > 0]*w[w > 0])
        if array_module(mf.mo_coeff) is not np:
            rc = c.T @ rc  # GPU solver returns MO coefficients
        mu -= 2.*np.einsum('xpi,aypi->ayx', rc, dc)
    return mu


def coupled(mf, fixed, response_tol, max_cycle, level_shift):
    """Backend one- and two-electron derivatives plus the full equilibrium solve."""
    xp = array_module(mf.mo_coeff)
    inner = mf.undo_solvent().Hessian()
    driver = SimpleNamespace(base=mf, mol=mf.mol, inner=inner, response_tol=response_tol,
                             max_memory=mf.max_memory, max_cycle=max_cycle, level_shift=level_shift)
    solve = checked_solver(driver, label='DRACO')

    def capture(*args, **kwargs):
        value = solve(*args, **kwargs)
        driver.mo1 = value[0]
        return value

    settings = dict(base=mf, atmlst=None, solve_mo1=capture)
    if hasattr(inner, 'auxbasis_response'):
        settings['auxbasis_response'] = 2
        if (xp is np and hasattr(mf, 'xc') and getattr(mf.mo_occ, 'ndim', 2) == 2
                and not mf._numint.libxc.is_hybrid_xc(mf.xc)):
            settings['partial_hess_elec'] = _df_uks_partial(inner.partial_hess_elec, mf)
    if xp is not np:
        if hasattr(mf, 'xc') and mf.mo_occ.ndim == 1:
            settings['get_veff_resp_mo'] = _gpu_rks_response(mf)
        else:
            settings['get_veff_resp_mo'] = _gpu_response(inner.get_veff_resp_mo, mf.with_solvent)
    grids, grid1, grid2 = {}, None, 0.
    if hasattr(mf, 'xc'):
        if xp is np:
            from ._pressure_grid import motion
            grid2, grid1 = motion(mf)
            settings['grid_response'] = False
        elif not hasattr(inner, 'grid_response'):
            raise NotImplementedError('GPU DRACO Hessians need moving-grid response')
        else:
            settings['grid_response'] = True
            grids['cphf_grids'] = mf.grids
    settings['make_h1'] = _with_fock(inner.make_h1, mf, fixed['fock1'], grid1)
    with lib.temporary_env(inner, **settings), lib.temporary_env(mf, **grids):
        electronic = host(inner.kernel())+grid2
    if not hasattr(driver, 'mo1'):
        raise RuntimeError('backend bypassed equilibrium DRACO CPHF/CPKS')
    dm = host(mf.with_solvent._total(mf.make_rdm1()))
    apt = _apt(mf, driver.mo1, dm)
    return electronic, apt, driver.response_residual
