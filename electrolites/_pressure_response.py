"""Moving-basis orbital response for pressure and equilibrium DRACO Hessians."""
import sys

import numpy as np
from pyscf import lib

from ._population import array_module, host


def rks_ao_response(mf):
    """Project the complete equilibrium AO response, including the medium once.

    With GPU4PySCF 1.8.1 the separate Hessian MO path contracts the XC
    kernel into its own input (W16). Repeated TPSS products can then differ
    for identical densities. Strip MO tags to keep the AO path throughout.
    """
    import cupy as cp
    vind = None

    def response(mol, dms, mo_coeff, mo_occ, hermi=1, **kwargs):
        nonlocal vind
        if vind is None:
            # Build after H1, inside the backend's equilibrium PCM context.
            vind = mf.gen_response(hermi=1)
        v = vind(cp.asarray(dms).view(cp.ndarray))
        return (mo_coeff.T @ v @ mo_coeff[:, mo_occ > 0]).reshape(len(dms), -1)
    return response


def gpu_response(inner, mf, settings, reaction=None):
    """Select the CPHF potential on one private GPU Hessian driver.

    When the SCF builds the response, its pressure and solvent contributions
    are already present. Only the MO route needs the additional potential.
    """
    if (hasattr(mf, 'xc') and mf.mo_occ.ndim == 1
            and mf._numint._xc_type(mf.xc) == 'MGGA'):
        # Consult an already installed W23 repair without loading a patch.
        patched = sys.modules.get(__package__+'.fastxchess')
        if patched is None or not patched.stats()['inplace_repaired']:
            settings['get_veff_resp_mo'] = rks_ao_response(mf)
            if not settings.get('grid_response', False):
                settings['make_h1'] = _fixed_rks_h1(inner, mf)
            return
    if reaction is None:
        return
    original = inner.get_veff_resp_mo
    xp = array_module(mf.mo_coeff)

    def response(mol, dms, mo_coeff, mo_occ, hermi=1, **kwargs):
        v = original(mol, dms, mo_coeff, mo_occ, hermi=hermi, **kwargs)
        total = dms if dms.ndim == 3 else dms[0]+dms[1]
        dv = reaction(total)

        def project(c, w):
            return (c.T @ dv @ c[:, w > 0]).reshape(len(total), -1)

        if mo_occ.ndim == 1:
            return v+project(mo_coeff, mo_occ)
        return v+xp.hstack([project(c, w) for c, w in zip(mo_coeff, mo_occ)])

    settings['get_veff_resp_mo'] = response


def _fixed_rks_h1(inner, mf):
    """Explicit fixed-grid pressure diagnostic, with the SCF grid and orbitals.

    GPU4PySCF 1.8.1 also overwrites a density derivative in the fixed-grid
    H1 contraction (W23). The normal moving-grid driver never visits that
    contraction. The pressure derivative is added separately by _with_fock.
    """
    def make_h1(coeff, occ, *args, **kwargs):
        import cupy as cp
        from ._mgga_h1 import fixed_grid
        base = mf.undo_pressure()
        grid = inner.grids if inner.grids is not None else mf.grids
        if (getattr(inner, 'auxbasis_response', 2) == 2
                and not getattr(mf, 'only_dfj', False) and not mf.do_nlc()):
            # inner.make_h1 is already overridden. Bypass driver dispatch.
            base.mo_coeff, base.mo_occ, base.grids = coeff, occ, grid
            return fixed_grid(base)
        # Keep PySCF's selectable auxiliary response for nonstandard settings.
        cpu = base.to_cpu()
        cpu.grids.coords, cpu.grids.weights = host(grid.coords), host(grid.weights)
        cpu.grids.non0tab = cpu.grids.screen_index = None
        h = cpu.Hessian()
        if hasattr(inner, 'auxbasis_response'):
            h.auxbasis_response = inner.auxbasis_response
        ao = h.make_h1(host(coeff), host(occ))
        co = coeff[:, occ > 0]
        out = cp.empty((len(ao), 3, coeff.shape[1], co.shape[1]))
        for atom, block in enumerate(ao):
            out[atom] = coeff.T @ cp.asarray(block) @ co
        return out
    return make_h1


def checked_solver(hessian, label='pressure'):
    """Solve the unshifted physical equations with an optional shifted preconditioner."""
    mf, mol = hessian.base, hessian.mol

    def solve(energy, coeff, occ, h1, fx=None, *args, **kwargs):
        # The parent driver always requests the full Hessian, including
        # for a subset of output atoms. CPU h1 and mo1 are in the AO
        # representation, GPU4PySCF consumes both in MO representation.
        xp = array_module(coeff)
        restricted = getattr(occ, 'ndim', 2) == 1

        def spins(a):
            return (a,) if restricted else a

        room = hessian.max_memory*1.e6
        if xp is np:
            krylov = lib.krylov
            if fx is None:
                from pyscf.hessian import rhf, uhf
                fx = (rhf if restricted else uhf).gen_vind(mf, coeff, occ)
        else:
            from gpu4pyscf.lib.cupy_helper import get_avail_mem, krylov
            room = min(room, get_avail_mem())
            if fx is None:
                fx = hessian.inner.gen_vind(coeff, occ)
        ip = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
        ao = mol.aoslice_by_atom()[:, 2:]
        shift, tol = hessian.level_shift, hessian.response_tol
        if not (np.isfinite(shift) and shift >= 0 and np.isfinite(tol) and tol > 0):
            raise ValueError(f'invalid {label} response shift or tolerance')
        if not isinstance(hessian.max_cycle, (int, np.integer)) or hessian.max_cycle < 1:
            raise ValueError(f'a positive integer max_cycle is required for {label} response')
        channels, masks, gaps = [], [], []
        outputs = 0
        for eps, c, w, f in zip(*map(spins, (energy, coeff, occ, h1))):
            i = w > 0
            co, ei = c[:, i], eps[i]
            masks.append(xp.broadcast_to(~i[:, None], (len(eps), len(ei))).ravel())
            gaps.append((eps[:, None]-ei).ravel())
            rows = c.shape[0] if xp is np else len(eps)
            outputs += 3*mol.natm*(rows+len(ei))*len(ei)
            if 8*outputs > hessian.max_memory*5.e5:
                raise MemoryError(f'{label} orbital derivatives exceed max_memory')
            x = np.empty((mol.natm, 3, rows, len(ei)))
            e = np.empty((mol.natm, 3, len(ei), len(ei)))
            channels.append((c, co, i, ei, f, x, e))
        virt, gap = xp.hstack(masks), xp.hstack(gaps)
        if not gap.size:
            raise ValueError(f'{label} response requires occupied orbitals')
        inverse = 1./xp.where(virt, gap+shift, xp.inf)
        # For a virtual row a, precondition (eps_a-eps_i) U_ai + V_ai[U]
        # by the shifted denominator. The -shift*U term cancels the shift.
        # Occupied rows are constrained by the derivative of S.

        def operator(u):
            return (fx(u).reshape(u.shape)-shift*u)*inverse

        maximum = 0.
        words = 3*(mol.nao**2*12+2*gap.size*hessian.max_cycle)
        step = min(8, int(room*.2/(8*words)))
        if step < 1:
            raise MemoryError(f'max_memory too small for one atom in {label} response')
        for first in range(0, mol.natm, step):
            end = min(first+step, mol.natm)
            sl = slice(first, end)
            n = 3*(end-first)
            ds = xp.zeros((end-first, 3, mol.nao, mol.nao))
            for mat, (p, q) in zip(ds, ao[sl]):
                mat[:, p:q] += ip[:, p:q]
                mat[:, :, p:q] += ip[:, p:q].transpose(0, 2, 1)
            terms, overlap = [], []
            for c, co, i, ei, f, x, e in channels:
                f1 = xp.asarray(f[sl])
                if xp is np:
                    f1 = c.T @ f1 @ co
                s1 = c.T @ ds @ co
                terms.append((f1-s1*ei).reshape(n, -1))
                overlap.append(s1.reshape(n, -1))
            t = xp.hstack(terms)
            rhs = xp.where(virt, -t*inverse, -.5*xp.hstack(overlap))
            u = xp.zeros_like(rhs)
            correction = rhs
            # Dropping nearly dependent directions in a multi-RHS Krylov
            # solve can leave a larger physical residual than its internal
            # tolerance. Refine with normalized residual equations.
            for _ in range(4):
                # Normalize every equation before the block Krylov solve.
                scale = xp.max(abs(correction), axis=1, keepdims=True)
                scale[scale < 1.e-20] = 1.
                du = krylov(operator, correction/scale, tol=min(1.e-10, tol*.01),
                            max_cycle=hessian.max_cycle, lindep=1.e-22)
                u += du.reshape(rhs.shape)*scale
                u[:, ~virt] = rhs[:, ~virt]
                residual = t+fx(u).reshape(u.shape)+gap*u
                err = float(abs(residual[:, virt]).max()) if virt.any() else 0.
                if not xp.isfinite(residual).all():
                    raise RuntimeError(f'nonfinite {label} CPHF/CPKS residual')
                if err <= tol:
                    break
                correction = -residual*inverse
            maximum = max(maximum, err)
            if err > tol:
                raise RuntimeError(f'{label} CPHF/CPKS residual exceeds tolerance '
                                   f'({err:g} Eh/bohr)')
            offset = 0
            for c, co, i, ei, f, x, e in channels:
                span = len(ei)*c.shape[1]
                cols = slice(offset, offset+span)
                shape = (end-first, 3, c.shape[1], len(ei))
                part = u[:, cols].reshape(shape)
                x[sl] = c @ part if xp is np else host(part)
                e[sl] = host(residual[:, cols].reshape(shape)[:, :, i])
                offset += span
        hessian.response_residual = maximum
        xs, es = zip(*(item[-2:] for item in channels))
        return (xs[0], es[0]) if restricted else (xs, es)
    return solve
