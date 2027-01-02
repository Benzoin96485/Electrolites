"""Equilibrium SCF Hessian and solute dipole response in a polarizable medium."""
from types import SimpleNamespace

import numpy as np
from pyscf import lib

from ._population import array_module, host
from ._pressure_hessian import _with_fock
from ._pressure_response import checked_solver, gpu_response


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


def coupled(mf, fixed, response_tol, max_cycle, level_shift, *, reaction=None, label='DRACO',
            inner=None):
    """Equilibrium solve. A vacuum model may supply its own bare Hessian driver."""
    xp = array_module(mf.mo_coeff)
    if inner is not None:
        if (fixed is not None or reaction is not None or inner.base is not mf
                or getattr(mf, 'with_solvent', None) is not None):
            raise ValueError('a custom Hessian requires its own vacuum reference')
    elif fixed is None:
        inner = mf.Hessian()
    elif reaction is None:
        inner = mf.undo_solvent().Hessian()
        reaction = mf.with_solvent._B_dot_x
    else:
        # A private bare reference with its own equilibrium gen_response.
        inner = mf.Hessian()
    driver = SimpleNamespace(base=mf, mol=mf.mol, inner=inner, response_tol=response_tol,
                             max_memory=mf.max_memory, max_cycle=max_cycle, level_shift=level_shift)
    solve = checked_solver(driver, label=label)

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
    grids, grid1, grid2 = {}, None, 0.
    if hasattr(mf, 'xc'):
        if xp is np:
            from ._pressure_grid import motion
            grid2, grid1 = motion(mf)
            settings['grid_response'] = False
        elif not hasattr(inner, 'grid_response'):
            raise NotImplementedError(f'GPU {label} Hessians need moving-grid response')
        else:
            settings['grid_response'] = True
            grids['cphf_grids'] = mf.grids
    if xp is not np:
        gpu_response(inner, mf, settings, reaction)
    if fixed is not None or grid1 is not None:
        fock1 = None if fixed is None else fixed['fock1']
        settings['make_h1'] = _with_fock(inner.make_h1, mf, fock1, grid1)
    with lib.temporary_env(inner, **settings), lib.temporary_env(mf, **grids):
        electronic = host(inner.kernel())+grid2
    if not hasattr(driver, 'mo1'):
        raise RuntimeError(f'backend bypassed equilibrium {label} CPHF/CPKS')
    dm = host(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    apt = _apt(mf, driver.mo1, dm)
    return electronic, apt, driver.response_residual
