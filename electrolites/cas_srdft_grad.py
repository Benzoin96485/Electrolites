"""Analytical nuclear gradients of variational CAS-srDFT energies.

The fixed-weight SA functional and a single-state CASSCF energy are
stationary. Their first derivatives need the metric term but no solution
of coupled-perturbed equations. See docs/M4_CAS_SRDFT_GRAD.md.
"""
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, df, lib, scf
from pyscf.grad import rhf, rks
from pyscf.grad.mp2 import _shell_prange
from pyscf.mcscf.df import _DFCAS

from ._population import host
from .cas_srdft import _spin_dm


def _grid_blocks(sr, size):
    """Owner, coordinates, weights and their total geometrical derivatives."""
    grids = sr.grids
    if sr.gpu:
        import cupy as cp
        from gpu4pyscf.hessian.rks import get_dweight_dA
        for i in range(0, grids.coords.shape[0], size):
            indices = cp.arange(i, min(i+size, len(grids.coords)))
            owner = grids.atm_idx[indices]
            indices = indices[(owner >= 0) & (owner < grids.mol.natm)]
            if not indices.size:
                continue
            block = SimpleNamespace(coords=grids.coords[indices], atm_idx=grids.atm_idx[indices],
                                    quadrature_weights=grids.quadrature_weights[indices],
                                    radii_adjust=grids.radii_adjust, atomic_radii=grids.atomic_radii,
                                    becke_scheme=grids.becke_scheme)
            yield (block.atm_idx, block.coords, grids.weights[indices],
                   get_dweight_dA(grids.mol, block))
    else:
        for owner, (coords, w, dw) in enumerate(rks.grids_response_cc(grids)):
            for i in range(0, len(w), size):
                yield owner, coords[i:i+size], w[i:i+size], dw[:, :, i:i+size]


def _semilocal(sr, xp, size):
    """Direct AO, point motion and partition-weight terms for LDA and GGA."""
    mol = sr.base.mol
    if sr.gpu:
        from gpu4pyscf.dft import numint
        opt = numint._GDFTOpt.from_mol(mol)
        kwargs = dict(gdftopt=opt)
    else:
        from pyscf.dft import numint
        kwargs = {}
    spin = int(sr.spin_density)
    d, m = xp.asarray(sr.dm), xp.asarray(sr.spin_dm)
    densities = [(d+m)*.5, (d-m)*.5] if spin else [d]
    gga = sr.functional.xctype == 'GGA'
    # Derivatives of (value, x, y, z) in xyz directions in eval_ao order.
    hess = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
    aoslices = mol.aoslice_by_atom()[:, 2:]
    centers, points, weights = xp.zeros((3, mol.natm, 3))
    energy = 0.
    for owner, coords, w, dw in _grid_blocks(sr, size):
        ao = numint.eval_ao(mol, coords, deriv=2 if gga else 1, **kwargs)
        phi = ao[0]
        products = [phi @ dm for dm in densities]
        rho = xp.stack([xp.einsum('xpi,pi->xp', ao[:4 if gga else 1], p) for p in products])
        if gga:
            rho[:, 1:] *= 2
        r = rho if gga else rho[:, 0]
        e, v = sr.functional.eval(host(r if spin else r[0]), spin)
        v = xp.asarray(v).reshape(rho.shape)
        f = xp.asarray(e)*rho[:, 0].sum(axis=0)
        energy += float(f @ w)
        weights += dw @ f
        # d rho = 2 d(phi) D phi. The GGA derivative also differentiates
        # the undifferentiated AO in 2 grad(phi) D phi.
        u = xp.zeros((4 if gga else 1, *phi.shape))
        for a, (dm, p) in enumerate(zip(densities, products)):
            u += v[a, :, :, None]*p
            if gga:
                u[0] += xp.einsum('xp,xpi->pi', v[a, 1:], ao[1:4]) @ dm
        u *= 2*w[None, :, None]
        for k in range(3):
            force = ao[k+1]*u[0]
            if gga:
                for j, idx in enumerate(hess[k]):
                    force += ao[idx]*u[j+1]
            # The same spatial derivative enters AO and grid motion
            # with opposite signs and different atom assignments.
            per_ao = force.sum(axis=0)
            centers[:, k] -= xp.stack([per_ao[p:q].sum() for p, q in aoslices])
            if sr.gpu:
                points[:, k] += xp.bincount(owner, weights=force.sum(axis=1), minlength=mol.natm)
            else:
                points[owner, k] += per_ao.sum()
    return energy, dict(sr_xc_ao=host(centers), sr_xc_points=host(points),
                        sr_xc_weights=host(weights))


def _active_exact(mol, c, dm2, memory):
    """Derivative of 1/2 d_uvwx (uv|wx), contracting shell blocks of ip1."""
    nao, n = c.shape
    npair = nao*(nao+1)//2
    slices = mol.aoslice_by_atom()
    out = np.zeros((mol.natm, 3))
    if not np.any(dm2):
        return out
    # Last two indices in the same lower triangle as libcint's s2kl.
    p, q = np.tril_indices(nao)
    pp = (c[p, :, None]*c[q, None, :]).reshape(npair, n*n)
    pp[p != q] *= 2
    w = .5*(dm2+dm2.transpose(0, 1, 3, 2))
    pair = (w.reshape(n*n, n*n) @ pp.T).reshape(n, n, npair)
    del pp
    width = (slices[:, 3]-slices[:, 2]).max()
    block = max(np.diff(mol.ao_loc_nr()).max(), int(memory*1.e6 / (8*6*width*npair)))
    for atom, (a, b, p, q) in enumerate(slices):
        j = 0
        for f, t, size in _shell_prange(mol, 0, mol.nbas, block):
            w = np.einsum('ijp,ui,vj->uvp', pair, c[p:q], c[j:j+size], optimize=True)
            g = mol.intor('int2e_ip1', aosym='s2kl', comp=3,
                          shls_slice=(a, b, f, t, 0, mol.nbas, 0, mol.nbas))
            out[atom] -= 2*np.einsum('xuvp,uvp->x', g.reshape(3, *w.shape), w)
            j += size
    return out


def _exact(s, memory):
    """Long-range CAS and full minus long-range short-range J/K terms."""
    sr = s.sr
    mol = sr.mc.mol
    c, a, core = s.c, s.a, s.core
    dc = 2*core @ core.T
    da = a @ s.d1 @ a.T
    d, m = sr.dm, sr.spin_dm
    if sr.exchange == 'spinfree':
        m = np.zeros_like(m)
    spins = np.array([.5*(d+m), .5*(d-m)])
    hyb = sr.functional.hyb
    # Generalized Fock from the long-range interaction alone.
    vj, vk = sr.mc.get_jk(mol, np.array([dc, da]))
    vc, va = vj-.5*vk
    fock = np.empty((c.shape[1], c.shape[1]))
    nc, na = core.shape[1], a.shape[1]
    fock[:, :nc] = 2*c.T @ (vc+va) @ core
    fock[:, nc:] = c.T @ vc @ a @ s.d1
    aapa = ao2mo.kernel(mol, (a, a, c, a), compact=False).reshape(na, na, c.shape[1], na)
    fock[:, nc:] += np.einsum('uvip,vupt->it', aapa, s.d2)
    lr = _active_exact(mol, a, s.d2, memory)
    srj, srk = np.zeros_like(lr), np.zeros_like(lr)
    for sign, obj in ((1, sr.base), (-1, sr.mc)):
        # Negative first-index electron gradients supplied by PySCF.
        dms = [d, da] if sign < 0 else [d]
        if hyb:
            dms.extend(spins)
        j, k = rhf.get_jk(obj.mol, np.asarray(dms))
        for atom, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
            def contract(v, density):
                return 2*np.einsum('xij,ij->x', v[:, p:q], density[p:q])
            srj[atom] += sign*contract(j[0], d)
            if hyb:
                srk[atom] -= sign*hyb*sum(contract(b, z) for b, z in zip(k[-2:], spins))
            if sign < 0:
                lr[atom] += contract(j[0]-.5*k[0], d) - contract(j[1]-.5*k[1], da)
    return fock, dict(long_range=lr, sr_hartree=srj, sr_exchange=srk)


def _pair_map(s, z, long, xp):
    """Pair-density action in the occupied MO space, one slice per auxiliary."""
    d, m = xp.asarray(s.d), xp.asarray(s.m)

    def coul(mat, block):
        return xp.einsum('ij,pij->p', mat, block)[:, None, None]*mat

    h = coul(d, z)
    ex = -.5*s.sr.functional.hyb*(d @ z @ d)
    if s.sr.exchange == 'spin':
        ex -= .5*s.sr.functional.hyb*(m @ z @ m)
    parts = [h, ex]
    if long:
        # Orbital-pair derivative of G(D)-G(D_active)+<W>_active,
        # with G(D) = 1/2 Tr D (J[D]-K[D]/2).
        nc = s.core.shape[1]
        lr = h-.5*(d @ z @ d)
        block = z[:, nc:, nc:]
        a = xp.asarray(s.d1)
        active = xp.asarray(s.d2).reshape(a.size, a.size)
        lr[:, nc:, nc:] += (.5*(a @ block @ a)-coul(a, block)
                            + (block.reshape(len(z), -1) @ active.T).reshape(block.shape))
        parts.append(lr)
    g = xp.stack(parts)
    return .5*(g+g.swapaxes(-1, -2))


def _fit_response(metric, raw, rank, pair_map, xp):
    """Return dE/dB and -2 dE/dV for E=1/2 Tr B^T V^+ B R.

    When a metric eigenspace was discarded, differentiate the projector
    itself using divided differences between retained and omitted modes.
    """
    naux = len(metric)
    flat = raw.reshape(naux, -1)
    if rank == naux:
        if xp is np:
            from scipy.linalg import cho_factor, cho_solve
            z = cho_solve(cho_factor(metric, lower=True), flat)
        else:
            from cupyx.scipy.linalg import solve_triangular
            lower = xp.linalg.cholesky(metric)
            z = solve_triangular(lower, flat, lower=True)
            z = solve_triangular(lower.T, z, lower=False)
        gamma = pair_map(z.reshape(raw.shape))
        lam = gamma.reshape(len(gamma), naux, -1) @ z.T
    else:
        if not 0 < rank < naux:
            raise ValueError('invalid retained auxiliary rank')
        w, u = xp.linalg.eigh(metric)
        if float(w[-rank]-w[-rank-1]) <= 1.e-14*max(1., float(w[-1])):
            raise ValueError('unresolved gap at the auxiliary rank cutoff')
        keep, drop = u[:, -rank:], u[:, :-rank]
        z = (keep.T @ flat)/w[-rank:, None]
        g = pair_map(z.reshape(rank, *raw.shape[1:]))
        g = g.reshape(len(g), rank, -1)
        gamma = (keep @ g).reshape(len(g), *raw.shape)
        block = g @ z.T
        cross = -(g @ (flat.T @ drop))/(w[-rank:, None]-w[None, :-rank])
        off = keep @ cross @ drop.T
        lam = keep @ block @ keep.T + off + off.swapaxes(-1, -2)
    return gamma, .5*(lam+lam.swapaxes(-1, -2))


def _aux_blocks(mol, aux, size):
    loc = aux.ao_loc_nr()
    for i, j, _ in _shell_prange(aux, 0, aux.nbas, size):
        yield slice(loc[i], loc[j]), (0, mol.nbas, 0, mol.nbas, i, j)


def _device_df_inputs(fit, c, xp):
    """Same raw 3c integrals and metric convention as GPUDF.lmo."""
    from gpu4pyscf.mp import dfmp2_addons
    opt, decomposition = fit._build()
    buf = xp.empty((c.shape[1], c.shape[1], fit.auxmol.nao_cart()))
    raw = dfmp2_addons.get_j3c_ovl_gpu_bdiv(fit, opt, [c], [c], [buf])[0]
    metric = dfmp2_addons.get_j2c_bdiv(opt)
    rank = fit.get_naoaux()
    if decomposition['tag'] == 'eig':
        rank = int((xp.linalg.eigvalsh(metric) > dfmp2_addons.CONFIG_THRESH_LINDEP).sum())
    return raw.transpose(2, 0, 1), metric, rank


def _device_df_derivative(mol, aux, c, gamma, lam):
    """GPU kernel convention is 2 Gamma : B' - Lambda : V'."""
    from .dfmp2_grad import _AO3c
    kit = _AO3c(mol, aux)
    out = []
    for b, v in zip(gamma, lam):
        g = kit.to_kernel(.5*b)
        l2 = kit.to_kernel(kit.to_kernel(.5*v).T).T
        out.append(kit.grad(c, c, g, l2))
    return np.stack(out)


def _df_kernel(s, obj, long, xp, memory):
    """Fitted integral gradients including primary, auxiliary and metric terms."""
    mol, fit = obj.mol, obj.with_df
    aux = fit.auxmol
    if aux.omega != mol.omega:
        raise ValueError('range parameters on the auxiliary and orbital bases differ')
    c = xp.asarray(s.c)
    na, no = aux.nao, c.shape[1]
    size = max(np.diff(aux.ao_loc_nr()).max(), min(128, int(memory*1.e6/(8*12*mol.nao**2))))
    if s.sr.gpu:
        raw, metric, rank = _device_df_inputs(fit, c, xp)
    else:
        raw = np.empty((na, no, no))
        for ix, shells in _aux_blocks(mol, aux, size):
            b = df.incore.aux_e2(mol, aux, shls_slice=shells)
            raw[ix] = c.T @ b.transpose(2, 0, 1) @ c
        metric = aux.intor('int2c2e')
        rank = fit.get_naoaux()
    gamma, lam = _fit_response(metric, raw, rank, lambda z: _pair_map(s, z, long, xp), xp)
    energies = .5*host(xp.einsum('tpij,pij->t', gamma, raw))
    fock = host(xp.einsum('pij,ptj->it', raw, gamma[-1])) if long else None
    if s.sr.gpu:
        return fock, _device_df_derivative(mol, aux, c, gamma, lam), energies
    # The differentiated primary AO occurs on two equivalent sides, the
    # auxiliary center on one. For the metric, its two sides cancel 1/2.
    n = len(gamma)
    ao = xp.zeros((n, 3, mol.nao))
    auxgrad = xp.zeros((n, 3, na))
    for ix, shells in _aux_blocks(mol, aux, size):
        density = c @ gamma[:, ix] @ c.T
        ip = xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', comp=3, shls_slice=shells))
        ao -= 2*xp.einsum('xijp,tpij->txi', ip, density)
        del ip
        ip = xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e_ip2', comp=3, shls_slice=shells))
        auxgrad[:, :, ix] -= xp.einsum('xijp,tpij->txp', ip, density)
        del ip, density
        ip = xp.asarray(aux.intor('int2c2e_ip1', comp=3, shls_slice=(*shells[4:], 0, aux.nbas)))
        auxgrad[:, :, ix] += xp.einsum('xpq,tpq->txp', ip, lam[:, ix])
    result = np.zeros((n, mol.natm, 3))
    for basis, values in [(mol, host(ao)), (aux, host(auxgrad))]:
        for atom, (_, _, p, q) in enumerate(basis.aoslice_by_atom()):
            result[:, atom] += values[:, :, p:q].sum(axis=2)
    return fock, result, energies


def _fitted(s, xp, memory):
    sr = s.sr
    _, full, e_full = _df_kernel(s, sr.base, False, xp, memory)
    fock, lr, e_lr = _df_kernel(s, sr.mc, True, xp, memory)
    el = sr.e_lr - np.sum(sr.dm*sr.mc.h_bare) - sr.mc.e_nuc
    if max(abs(e_lr[2]-el), abs(e_full[0]-e_lr[0]-sr.e_srh),
           abs(e_full[1]-e_lr[1]-s.exx)) > 2.e-7:
        raise ValueError('fitted integrals do not reproduce the optimized energy')
    return fock, dict(long_range=lr[2], sr_hartree=full[0]-lr[0], sr_exchange=full[1]-lr[1])


def _state(sr, tol):
    """Recheck stationarity and consistency at the current orbitals and CI."""
    mc, mol = sr.mc, sr.base.mol
    if not sr.is_scf:
        raise NotImplementedError('CASCI needs orbital response. Use a variational CASSCF.')
    if getattr(mc, 'frozen', None) is not None:
        raise NotImplementedError('frozen orbitals require additional orbital response')
    if not sr.converged or not mc.converged:
        raise ValueError('converge the CAS-srDFT calculation before nuclear gradients')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('the stationarity tolerance must be finite and positive')
    if (sr.mu != sr.functional.mu or sr.mu != mc.mol.omega or mol.omega
            or not np.array_equal(mc.mol.atom_coords(), mol.atom_coords())):
        raise ValueError('geometry or range has changed. Rebuild and converge CAS-srDFT.')
    if (not np.allclose(scf.hf.get_hcore(mol), mc.h_bare, atol=1.e-10, rtol=0)
            or abs(mc.energy_nuc()-mol.energy_nuc()) > 1.e-10):
        raise NotImplementedError('use a standard molecular core Hamiltonian and nuclear energy')
    mo = sr.mo_coeff
    if np.iscomplexobj(mo) or any(np.iscomplexobj(c) for c in sr._list(sr.ci)):
        raise NotImplementedError('real orbitals and CI coefficients are required')
    if (mo.shape != (mol.nao, mol.nao) or
            not np.allclose(mo.T @ mol.intor_symmetric('int1e_ovlp') @ mo,
                            np.eye(mol.nao), atol=1.e-7, rtol=0)):
        raise ValueError('a complete orthonormal MO basis is required')
    cs = np.array([host(c).ravel() for c in sr._list(sr.ci)])
    if not np.allclose(cs @ cs.T, np.eye(len(cs)), atol=1.e-7, rtol=0):
        raise ValueError('orthonormal CI vectors are required')
    sr._check_spin(sr.ci)
    n, nc = mc.ncas, mc.ncore
    a = mo[:, nc:nc+n]
    d1, d2 = map(host, mc.fcisolver.make_rdm12(sr.ci, n, mc.nelecas))
    ma = _spin_dm(d1, d2, mc.nelecas) if sr.spin_density else np.zeros_like(d1)
    d = np.zeros((nc+n, nc+n))
    d[:nc, :nc] = 2*np.eye(nc)
    d[nc:, nc:] = d1
    m = np.zeros_like(d)
    m[nc:, nc:] = ma
    c = mo[:, :nc+n]
    if any(not np.allclose(c @ mat @ c.T, target, rtol=0, atol=1.e-8)
           for mat, target in ((d, sr.dm), (m, sr.spin_dm))):
        raise ValueError('density and current orbitals or CI disagree. Re-run CAS-srDFT.')
    residual, (eh, exc, vc, vs, exx), linear = sr._gradient_data(mo, sr.ci)
    norms = {k: float(np.max(abs(np.asarray(v)), initial=0.)) for k, v in residual.items()}
    if not all(np.isfinite(r) and r <= tol for r in norms.values()):
        raise ValueError(f'nonstationary CAS-srDFT solution {norms}. Tighten and reconverge.')
    lr = sr.weights @ linear - np.sum(sr.dm*vc)
    if vs is not None:
        lr -= np.sum(sr.spin_dm*vs)
    if not np.allclose([lr, eh, exc, lr+eh+exc], [sr.e_lr, sr.e_srh, sr.e_srxc, sr.e_tot],
                       rtol=0, atol=1.e-8):
        raise ValueError('energy and current state disagree. Re-run CAS-srDFT.')
    return SimpleNamespace(sr=sr, c=c, core=mo[:, :nc], a=a, d1=d1, d2=d2, d=d, m=m,
                           vc=vc, vs=vs, exx=exx, norms=norms)


def _one_body(s, fock):
    """h' D and the Pulay term with both charge and spin potentials."""
    sr = s.sr
    mc, c = sr.mc, s.c
    mol = sr.base.mol
    fock = fock + c.T @ (mc.h_bare+s.vc) @ c @ s.d
    if s.vs is not None:
        fock += c.T @ s.vs @ c @ s.m
    weighted = c @ (.5*(fock+fock.T)) @ c.T
    grad = scf.RHF(mol).nuc_grad_method()
    h1, s1 = grad.hcore_generator(mol), grad.get_ovlp(mol)
    one, pulay = np.zeros((2, mol.natm, 3))
    for atom, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
        one[atom] = np.einsum('xij,ij->x', h1(atom), sr.dm)
        pulay[atom] = -2*np.einsum('xij,ij->x', s1[:, p:q], weighted[p:q])
    return dict(one_electron=one, overlap=pulay, nuclear=grad.grad_nuc())


class Gradients(lib.StreamObject):
    """Nuclear gradients of sr.e_tot in Hartree/Bohr, including grid response."""

    def __init__(self, sr):
        self.base = sr
        self.mol = sr.base.mol
        self.stdout, self.verbose = self.mol.stdout, self.mol.verbose
        self.max_memory = sr.mc.max_memory
        self.stationarity_tol = 2.e-5
        self.components = self.de = self.residuals = None

    def kernel(self, atmlst=None):
        sr = self.base
        self.de = self.components = self.residuals = None
        s = _state(sr, self.stationarity_tol)
        self.residuals = s.norms
        if sr.gpu:
            import cupy as xp
        else:
            xp = np
        memory = max(1., self.max_memory - lib.current_memory()[0])
        size = max(1, min(8192, int(memory*1.e6/(8*32*self.mol.nao))))
        e_grid, terms = _semilocal(sr, xp, size)
        if not abs(e_grid+s.exx-sr.e_srxc) < 1.e-8:
            raise ValueError('grid response differs from the converged energy. Use atom-centered grids.')
        # A GPU direct CASSCF holds a DF object just for preconditioning.
        if not isinstance(sr.mc, _DFCAS):
            fock, coul = _exact(s, memory)
        else:
            fock, coul = _fitted(s, xp, memory)
        terms.update(coul)
        terms.update(_one_body(s, fock))
        if atmlst is not None:
            indices = np.asarray(list(atmlst))
            if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                    or np.any(indices < 0) or np.any(indices >= self.mol.natm)):
                raise ValueError('invalid atom indices')
            terms = {k: a[indices] for k, a in terms.items()}
        gradient = sum(terms.values())
        if not np.isfinite(gradient).all():
            raise ValueError('nonfinite nuclear gradient')
        self.components, self.de = terms, gradient
        return gradient

    grad = kernel
