"""Analytic SCF derivatives of contact densities and field-gradient tensors."""

from copy import copy
from numbers import Integral

import numpy as np
from pyscf.gto.mole import NUC_MOD_OF, NUC_POINT

from ._hf1e import core_only, zero_response
from ._mgga_h1 import make_h1
from ._nuclear_response import _coupled, _forces, _nuclear, _origin
from ._polar_response import _orbitals
from ._population import host
from .efg_hfc import _hyperfine_site
from .multipole import _reference


def _explicit(mol, dm, *, one_sided=False):
    """Differentiate both AOs in M at a fixed probe, in atom-sized blocks.

    Integrating the two probe derivatives by parts gives four placements
    of a,b on the AO pair. A derivative wrt the bra center adds -d_c on the
    bra. The ket-center contribution is equal for a real symmetric density.
    For one_sided, contract only B_ab = <i|F_a d_b|j>. The effective
    relativistic density need not be symmetric in that case.
    """
    slices = mol.aoslice_by_atom()
    out = np.zeros((len(dm), mol.natm, 3, 3, 3))
    other = np.zeros((len(dm), mol.nao, 3, 3, 3))
    for a, (i, j, p, q) in enumerate(slices):
        shls = (i, j, 0, mol.nbas)
        d = dm[:, p:q]
        dt = dm[:, :, p:q].swapaxes(-1, -2) if one_sided else d
        shape = (3, 3, 3, q-p, mol.nao)
        t = mol.intor('int1e_ipipiprinv', comp=27, shls_slice=shls).reshape(shape)
        out[:, a] = np.einsum('cabij,sij->scab', t, dt)
        del t
        v = mol.intor('int1e_ipiprinvip', comp=27, shls_slice=shls).reshape(shape)
        cross = np.einsum('cabij,sij->scab', v, d)
        other_cross = np.einsum('cabij,sij->scab', v, dt) if one_sided else cross
        out[:, a] += cross + other_cross.swapaxes(-1, -2)
        # For <ab|c> the differentiated AO belongs to the other atom.
        other += np.einsum('abcij,sij->sjcab', v, dt)
        del v
    for a, (_, _, p, q) in enumerate(slices):
        out[:, a] += other[:, p:q].sum(axis=1)
    return -out if one_sided else -2*out


def _directions(value, natm):
    """Orthonormal span and reconstruction for Cartesian displacements.

    Normalize rows independently before estimating rank so the choice of
    units for one mode cannot eliminate another from the block solve.
    """
    if value is None:
        return None, None
    d = host(value)
    if d.ndim == 2:
        d = d[None]
    if (d.ndim != 3 or d.shape[1:] != (natm, 3) or not len(d)
            or d.dtype.kind not in 'iuf' or not np.isfinite(d).all()):
        raise ValueError('directions must be real finite (natm, 3) or (n, natm, 3) displacements')
    flat = d.astype(float, copy=False).reshape(len(d), -1)
    scale = np.max(abs(flat), axis=1, keepdims=True)
    _, s, axes = np.linalg.svd(flat/np.where(scale == 0, 1., scale), full_matrices=False)
    axes = axes[s > s[0]*max(flat.shape)*np.finfo(float).eps]
    return axes.reshape(len(axes), natm, 3), flat @ axes.T


def _electronic(mol, k, dm, orbitals, coeff, mo1, xp, axes):
    """Explicit and relaxed derivatives of M, separately for each spin."""
    with mol.with_rinv_origin(mol.atom_coord(k)), mol.with_rinv_zeta(0.):
        grad = _explicit(mol, dm)
        # Probe translation cancels a rigid translation of the AO centers.
        # Exclude the self term before summing to avoid core cancellation.
        grad[:, k] = 0.
        grad[:, k] = -grad.sum(axis=1)
        q = mol.intor('int1e_ipiprinv', comp=9)
        q += mol.intor('int1e_iprinvip', comp=9)
    if axes is not None:
        grad = np.einsum('pax,saxij->spij', axes, grad)
    q = xp.asarray(q + q.swapaxes(-1, -2))
    co, _, _, _, fac = orbitals
    for s, (o, c, dc) in enumerate(zip(co, coeff, mo1)):
        op = q @ o
        # The shared solver returns AO coefficients on CPU and rotations
        # in MO space on GPU. Contract the response without forming dD.
        if xp is not np:
            op = c.T @ op
        count = 3*mol.natm if axes is None else len(axes)
        response = dc.reshape(count, -1) @ op.reshape(9, -1).T
        grad[s] += 2*fac*host(response).reshape(grad[s].shape)
    return .5*(grad + grad.swapaxes(-1, -2))


def _nuclear_efg(mol, k):
    """Derivative of the field gradient of the other point charges."""
    mask = np.arange(mol.natm) != k
    r = mol.atom_coords()[mask] - mol.atom_coord(k)
    d = np.linalg.norm(r, axis=1)
    u = r/d[:, None]
    eye = np.eye(3)
    v = np.einsum('ca,ib->icab', eye, u) + np.einsum('cb,ia->icab', eye, u)
    v += np.einsum('ab,ic->icab', eye, u) - 5*np.einsum('ic,ia,ib->icab', u, u, u)
    out = np.zeros((mol.natm, 3, 3, 3))
    out[mask] = (3*mol.atom_charges()[mask]/d**4)[:, None, None, None]*v
    out[k] = -out.sum(axis=0)
    return out


def _density_gradient(ao, dao, d, kind):
    """Directional derivative of (rho, grad rho, tau) as a grid point moves."""
    ad = ao[0] @ d
    dr = [2*np.einsum('gi,gi->g', ad, dao[0])]
    if kind != 'LDA':
        dad = dao[0] @ d
        dr.extend(2*(np.einsum('gi,gi->g', ad, dx) + np.einsum('gi,gi->g', dad, x))
                  for x, dx in zip(ao[1:4], dao[1:4]))
        if kind == 'MGGA':
            dr.append(np.einsum('xgi,xgi->g', ao[1:4] @ d, dao[1:4]))
    return np.stack(dr)


def _basis_gradient(ao, dao, v):
    """Differentiate the AO factors of one XC potential at fixed weights."""
    t = v[0, :, None]*ao[0]
    if len(v) > 1:
        t += np.einsum('xg,xgi->gi', v[1:4], ao[1:4])
    m = dao[0].T @ t
    if len(v) > 1:
        for i in range(1, 4):
            t = v[i, :, None]*ao[0]
            if len(v) == 5:
                t += .5*v[4, :, None]*ao[i]
            m += dao[i].T @ t
    return m + m.T


def _moving_grid(mf, kind, dm, h1):
    """Add grid-point motion and partition response to PySCF's fixed-grid F1."""
    from ._td_grid import _ao, _blocks, _density, _matrix

    ns = len(dm)
    for coords, w, center, dw in _blocks(mf, np, 4096, True):
        ao = _ao(mf, coords, 1 if kind == 'LDA' else 2, np)
        rho = np.stack([_density(ao, d, kind, np) for d in dm])
        nvar = rho.shape[1]
        if kind == 'LDA':
            rho = rho[:, 0]
        v, f = mf._numint.eval_xc_eff(mf.xc, rho[0] if ns == 1 else rho, deriv=2,
                                     xctype=kind, spin=ns-1)[1:3]
        v = v.reshape(ns, nvar, -1)
        f = f.reshape(ns*nvar, ns*nvar, -1)
        for x, ij in enumerate(((1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))):
            dao = ao[x+1:x+2] if kind == 'LDA' else ao[list(ij)]
            dr = np.vstack([_density_gradient(ao, dao, d, kind) for d in dm])
            dv = np.einsum('ijg,jg->ig', f, dr).reshape(v.shape)
            for s in range(ns):
                h1[s][center][x] += _basis_gradient(ao, dao, w*v[s])
                h1[s][center][x] += _matrix(ao, w*dv[s], np)
                for a, weight in enumerate(dw[:, x]):
                    if weight.any():
                        h1[s][a][x] += _matrix(ao, weight*v[s], np)


def _equilibrium_pcm(mf, bare, xp):
    """Attach a private equilibrium reaction field to the same SCF orbitals."""
    from pyscf.dft.gen_grid import LEBEDEV_ORDER

    if xp is np:
        from pyscf.solvent.pcm import PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM

    if any(cls.__name__ == 'HF1e' for cls in type(mf).__mro__):
        raise ValueError('HF1e ignores the solvent during SCF, use scf.uhf.UHF(mol).PCM()')
    pcm = copy(mf.with_solvent)
    conductors = ('COSMO', 'C-PCM', 'CPCM')
    if (type(pcm) is not PCM or pcm.method.upper() not in
            conductors + ('IEF-PCM', 'IEFPCM', 'SS(V)PE') or
            pcm.surface_discretization_method.upper() not in ('SWIG', 'ISWIG')):
        raise NotImplementedError('use a molecular PCM with a SWIG or ISWIG cavity')
    if pcm.frozen or getattr(pcm, 'frozen_dm0_for_finite_difference_without_response', None) is not None:
        raise ValueError('equilibrium response is incompatible with a frozen reaction field')
    # Conversion to GPU makes separate views of the same Mole for the SCF
    # and solvent, clears scf_summary and the surface, but retains the
    # converged reaction-field energy. A post-hoc PCM wrapper has none.
    if pcm.e is None or (mf.scf_summary and 'e_solvent' not in mf.scf_summary):
        raise ValueError('converge the SCF with PCM attached to the reference molecule')
    if pcm.mol is not mf.mol:
        if (pcm.mol.cart != mf.mol.cart or
                any(not np.array_equal(getattr(pcm.mol, key), getattr(mf.mol, key))
                    for key in ('_atm', '_bas', '_env'))):
            raise ValueError('inconsistent PCM and SCF molecules')
        pcm.mol = mf.mol
    eps, method = float(pcm.eps), pcm.method.upper()
    if np.isnan(eps) or eps < 1.:
        raise ValueError('invalid PCM dielectric constant')
    if pcm.lebedev_order not in LEBEDEV_ORDER:
        raise ValueError('invalid PCM Lebedev order')
    # Keep the caller's vertical-response setting, surface and charges intact.
    # A backend conversion can reset the surface while retaining the SCF.
    pcm.equilibrium_solvation = True
    pcm._intermediates = dict(pcm._intermediates or {})
    pcm.surface = copy(pcm.surface)
    if not pcm._intermediates:
        energy = pcm.e
        current = pcm.kernel(mf.make_rdm1())[0]
        if not np.isclose(host(current), host(energy), rtol=1.e-8, atol=1.e-10):
            raise ValueError('stale PCM energy, rebuild and solve again')
    surface = pcm.surface
    shift = .5 if method == 'COSMO' else (0. if method in conductors else 1.)
    factor = (eps-1)/(eps+shift) if np.isfinite(eps) else 1.
    if (not np.isclose(pcm._intermediates['f_epsilon'], factor, rtol=0., atol=1.e-14)
            or surface['ng'] != LEBEDEV_ORDER[pcm.lebedev_order]
            or ('R_sw_J' in surface) != (pcm.surface_discretization_method.upper() == 'SWIG')
            or not np.array_equal(host(surface['atom_coords']), mf.mol.atom_coords())):
        raise ValueError('stale PCM surface or dielectric, rebuild and solve again')
    if method in conductors:
        # Both conductor models have K=S and R=-f I, with different f.
        from ._raman import _fixed_cavity
        _fixed_cavity(pcm, xp)
    # Attach last so density fitting cannot shadow the solvent Hessian.
    return bare.PCM(pcm)


def _mode_response(mf, orbitals, coeff, occ, ei, ds, h1, xp, tol, max_cycle, axes, *, kernel=None):
    """Project the metric and Fock derivatives before the coupled solve."""
    slices = mf.mol.aoslice_by_atom()[:, 2:]
    residual = 0.
    rotations = [[] for _ in coeff]
    for start in range(0, len(axes), 12):
        directions = xp.asarray(axes[start:start+12])
        oo, rhs = [], []
        for c, w, e, f in zip(coeff, occ, ei, h1):
            metric = xp.zeros((len(directions), e.size, e.size))
            block = xp.zeros((len(directions), c.shape[1], e.size))
            for a, (p, q) in enumerate(slices):
                overlap, forces = _forces(ds, f[a], c, w, e, p, q, xp)
                metric += xp.tensordot(directions[:, a], overlap, axes=1)
                block += xp.tensordot(directions[:, a], forces, axes=1)
            oo.append(metric)
            rhs.append(block[:, w == 0])
        u, _, err = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo, kernel=kernel)
        residual = max(residual, err)
        for i, (c, w, e) in enumerate(zip(coeff, occ, ei)):
            dc = xp.empty((len(directions), c.shape[1], e.size))
            dc[:, w > 0], dc[:, w == 0] = oo[i], u[i]
            rotations[i].append(c @ dc if xp is np else dc)
    return [xp.concatenate(rows) for rows in rotations], residual


def _response(mf, xp, dm, kind, moving, tol, max_cycle, axes, *, replace_core=None, kernel=None):
    """One nuclear response for all probe nuclei and both observables."""
    orbitals = _orbitals(mf, xp)
    c, occ, energy = xp.asarray(mf.mo_coeff), host(mf.mo_occ), xp.asarray(mf.mo_energy)
    ds = -xp.asarray(mf.mol.intor('int1e_ipovlp', comp=3))
    if orbitals[3]:
        c, occ, energy = c[None], occ[None], energy[None]
    if not any(g.size for g in orbitals[2]):
        # With only full or empty spin spaces the density is fixed by
        # orthonormality. There is no occupied-virtual equation to solve.
        mo1 = []
        for o in orbitals[0]:
            blocks = []
            for p, q in mf.mol.aoslice_by_atom()[:, 2:]:
                left = o[p:q].T @ ds[:, p:q] @ o
                u = -.5*(left + left.swapaxes(-1, -2))
                blocks.append(o @ u if xp is np else u)
            response = xp.stack(blocks)
            if axes is not None:
                response = xp.tensordot(xp.asarray(axes), response, axes=([1, 2], [0, 1]))
            mo1.append(response)
        return orbitals, c, mo1, 0.
    rij = getattr(mf, 'only_dfj', False)
    if core_only(mf) and replace_core is None:
        if xp is not np:
            raise NotImplementedError('HF1e nuclear response needs a CPU reference')
        direct = mf.undo_df() if getattr(mf, 'with_df', None) is not None else mf
        grad = direct.nuc_grad_method().hcore_generator(mf.mol)
        h = np.array([grad(a) for a in range(mf.mol.natm)])
        h1, kernel = (h, h.copy()), zero_response
    else:
        direct = mf
        if rij:
            # The private equilibrium surface goes on top of the direct
            # driver. Only the vacuum Coulomb derivative changes.
            pcm = getattr(mf, 'with_solvent', None)
            bare = mf if pcm is None else mf.undo_solvent()
            direct = bare.undo_df()
            if pcm is not None:
                direct = direct.PCM(pcm)
        driver = direct.Hessian()
        if kind != 'HF':
            # GPU4PySCF has its own analytic moving-grid implementation.
            driver.grid_response = moving and xp is not np
        # With PCM this includes dV_solv/dR at fixed AO density. The induced
        # field B[dD_alpha+dD_beta] enters separately in mf.gen_response.
        h1 = make_h1(driver, direct)
        if rij:
            from ._rij_hessian import replace_coulomb
            replace_coulomb(bare, driver, h1, xp, False)
    if orbitals[3]:
        h1 = [h1]
    if replace_core is not None:
        replace_core(mf, h1)
    if moving and xp is np:
        _moving_grid(mf, kind, dm, h1)
    ei = [e[w > 0] for e, w in zip(energy, occ)]
    if axes is not None:
        mo1, residual = _mode_response(mf, orbitals, c, occ, ei, ds, h1, xp, tol, max_cycle, axes,
                                       kernel=kernel)
        return orbitals, c, mo1, residual
    mo1, _, residual = _nuclear(mf, orbitals, c, occ, ei, ds, h1, xp, tol, max_cycle, kernel=kernel)
    # The shared solver stores nuclear response on the host. Transfer it
    # once, outside the loop over probe sites.
    return orbitals, c, [xp.asarray(m) for m in mo1], residual


def derivatives(mf, atoms, g_factors, grid_response, tol, max_cycle, properties, directions=None):
    pcm = getattr(mf, 'with_solvent', None)
    if pcm is not None and (type(pcm).__name__ != 'PCM' or not hasattr(mf, 'undo_solvent')):
        raise NotImplementedError('only equilibrium PCM solvent derivatives are supported')
    bare = mf if pcm is None else mf.undo_solvent()
    xp = _reference(bare, tol, max_cycle)
    mol = mf.mol
    if hasattr(mf, 'field_components') or np.any(mol._atm[:, NUC_MOD_OF] != NUC_POINT):
        raise NotImplementedError('requires point nuclei and no applied field')
    if getattr(mf, 'only_dfj', False) and getattr(mf, 'with_df', None) is None:
        raise NotImplementedError('RI-J requires a fitted SCF reference')
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    axes, weights = _directions(directions, mol.natm)
    if atoms is None:
        atoms = range(mol.natm)
    sites = list(atoms)
    if any(isinstance(a, bool) or not isinstance(a, Integral) or not 0 <= a < mol.natm
           for a in sites):
        raise ValueError('expected zero-based atom indices')
    hyperfine = mol.spin > 0 and host(mf.mo_occ).ndim == 2
    if properties == 'hfc' and not hyperfine:
        raise ValueError('hyperfine derivatives require open-shell UHF/UKS with mol.spin > 0')
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    if kind not in ('HF', 'LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('unsupported exchange-correlation functional')
    if not sites:
        return []
    mf = mf.copy() if pcm is None else _equilibrium_pcm(mf, bare, xp)
    mf.chkfile = None
    if getattr(mf, 'with_df', None) is not None:
        from ._rij_hessian import copy_fit
        copy_fit(mf, xp)
    dm = host(mf.make_rdm1()).reshape(-1, mol.nao, mol.nao)
    moving = bool(grid_response and kind != 'HF')
    residual = 0.
    constant = mol.natm == 1 or (axes is not None and not len(axes))
    if not constant:
        with _origin(mol):
            orbitals, c, mo1, residual = _response(mf, xp, dm, kind, moving, tol, max_cycle, axes)
    eye = np.eye(3)
    out = []
    for k in sites:
        k = int(k)
        if constant:
            shape = (1, 3) if axes is None else (len(weights),)
            grad = np.zeros((len(dm), *shape, 3, 3))
        else:
            grad = _electronic(mol, k, dm, orbitals, c, mo1, xp, axes)
            if axes is not None:
                grad = np.einsum('np,spij->snij', weights, grad)
        result = dict(atom=k, symbol=mol.atom_pure_symbol(k), response_residual=residual,
                      grid_response=moving, backend='cpu' if xp is np else 'gpu')
        if pcm is not None:
            result['solvent'] = dict(method=pcm.method, eps=pcm.eps, equilibrium=True,
                                     surface=pcm.surface_discretization_method,
                                     lebedev_order=pcm.lebedev_order)
        if properties != 'hfc':
            total = grad.sum(axis=0)
            trace = np.trace(total, axis1=-2, axis2=-1)
            el = eye*trace[..., None, None]/3 - total
            nuc = _nuclear_efg(mol, k)
            if axes is not None:
                nuc = np.einsum('np,pax,axij->nij', weights, axes, nuc, optimize=True)
            result.update(dV=el+nuc, dV_el=el, dV_nuc=nuc, drho0=-trace/(4*np.pi))
        if hyperfine and properties != 'efg':
            iso, g_n, fac = _hyperfine_site(mol, k, g_factors)
            spin = grad[0] - grad[1]
            trace = np.trace(spin, axis1=-2, axis2=-1)
            a = fac*(spin - eye*trace[..., None, None])
            fc = -2*fac*trace/3
            result.update(isotope=iso, g_N=g_n, prefactor=fac, dA=a, dA_iso=fc,
                          dA_dip=a - eye*fc[..., None, None], drho_spin=-trace/(4*np.pi))
        out.append(result)
    return out
