"""Analytic polar and axial tensors of single determinants in a London basis."""
from contextlib import contextmanager

import numpy as np
from pyscf.gto.mole import AS_RINV_ORIG_ATOM

from ._polar_response import _orbitals, _solve
from ._population import host


def _xc_cpu(mf, dm, centers):
    """London derivative of the LDA/GGA potential at fixed density matrix.

    The product of AOs i,j acquires the phase (R_i - R_j) x r / 2.
    For GGA differentiate the phase as well as both AOs in the gradient.
    """
    from pyscf import lib

    mol, ni = mf.mol, mf._numint
    kind = ni._xc_type(mf.xc)
    deriv = int(kind == 'GGA')
    rho, nspin, nao = ni._gen_rho_evaluator(mol, dm, hermi=1)
    out = np.zeros((nspin, 3, nao, nao))
    mem = max(1, mf.max_memory*.5 - lib.current_memory()[0])
    for ao, mask, weight, coords in ni.block_loop(mol, mf.grids, nao, deriv, mem):
        density = [rho(i, ao, mask, kind) for i in range(nspin)]
        if nspin == 1:
            density = density[0]
        v = ni.eval_xc_eff(mf.xc, np.asarray(density), deriv=1, xctype=kind, spin=nspin-1)[1]
        phi = ao[0] if deriv else ao
        for mat, w in zip(out, v.reshape(nspin, -1, len(weight))*weight):
            # Symmetrize the gradient contributions by exchanging bra and ket.
            left = .5*w[0, :, None]*phi
            if deriv:
                left += np.einsum('xp,xpi->pi', w[1:], ao[1:4])
            for i in range(3):
                buf = coords[:, i, None]*left
                if deriv:
                    buf += .5*w[i+1, :, None]*phi
                mat[i] += buf.T @ phi
    out += out.swapaxes(-1, -2)
    half = .5*np.cross(centers[:, None, :], out, axisb=1, axisc=1)
    return half-half.swapaxes(-1, -2)


def _jk(mol, dm, with_k, xp):
    """Explicit London derivatives, with one Coulomb matrix per spin density."""
    if xp is not np:
        from . import giao_jk
        if giao_jk.use_gpu(mol):
            return giao_jk.get_jk(mol, dm, with_k=with_k)
    from pyscf.scf import _vhf
    intor = mol._add_suffix('int2e_ig1')
    args = host(dm), 3, mol._atm, mol._bas, mol._env
    if not with_k:
        j = _vhf.direct_mapdm(intor, 'a4ij', 'lk->s1ij', *args)
        return -xp.asarray(j), None
    j, k = _vhf.direct_mapdm(intor, 'a4ij', ('lk->s1ij', 'jk->s1il'), *args)
    return -xp.asarray(j), xp.asarray(k.swapaxes(-1, -2)-k)


def _fock(mf, centers, hyb, xp):
    """Imaginary first-order Fock matrix without the induced density."""
    mol = mf.mol
    dm = mf.make_rdm1()
    restricted = dm.ndim == 2
    h = -.5*mol.intor('int1e_giao_irjxp', 3)
    h -= mol.intor_asymmetric('int1e_ignuc', 3)
    h -= mol.intor('int1e_igkin', 3)
    j, k = _jk(mol, dm[None] if restricted else dm, hyb != 0, xp)
    h = xp.asarray(h) + j.sum(axis=0)
    result = xp.broadcast_to(h, j.shape).copy()
    if k is not None:
        result -= (.5 if restricted else 1.)*hyb*k
    if hasattr(mf, 'xc') and mf._numint._xc_type(mf.xc) != 'HF':
        if xp is np:
            result += _xc_cpu(mf, dm, centers)
        elif restricted:
            from .fastnmr import nr_rks
            result[0] += nr_rks(mf._numint, mol, mf.grids, mf.xc, dm)
        else:
            from .nmr_uks import get_vxc_giao
            result += get_vxc_giao(mf._numint, mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ)
    return result


def _coupled(mf, orbitals, rhs, xp, tol, max_cycle, *, oo=None, odd=False):
    """Solve for spin-dependent VO perturbations, including magnetic overlap."""
    co, cv, gaps, restricted, fac = orbitals
    kernel = mf.gen_response(hermi=2 if odd else 1)
    gap = xp.concatenate([e.ravel() for e in gaps])
    if not gap.size or not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
        raise ValueError('positive finite orbital gaps required for VCD')

    def pack(blocks):
        return xp.hstack([u.reshape(len(u), -1) for u in blocks])

    def unpack(u):
        start = 0
        for e in gaps:
            yield u[:, start:start+e.size].reshape(len(u), *e.shape)
            start += e.size

    def potential(dc):
        dm = xp.stack([(c @ o.T)*fac for c, o in zip(dc, co)])
        dm = dm-dm.swapaxes(-1, -2) if odd else dm+dm.swapaxes(-1, -2)
        return xp.asarray(kernel(dm[0]))[None] if restricted else xp.asarray(kernel(dm))

    def vo(f):
        return pack(v.T @ a @ o for o, v, a in zip(co, cv, f))

    def apply(u):
        return potential(v @ a for v, a in zip(cv, unpack(u)))

    b = -pack(rhs)
    if oo is not None:
        f_occ = potential(o @ m for o, m in zip(co, oo))
        b -= vo(f_occ)

    def aop(x):
        return vo(apply(x.reshape(-1, gap.size)))/gap

    u = _solve(aop, b/gap, xp, tol, max_cycle)
    f = apply(u)
    residual = float(abs(u*gap + vo(f)-b).max())
    if not np.isfinite(residual) or residual > max(1.e-8, 20*tol):
        raise RuntimeError(f'unconverged VCD orbital response (max residual {residual:.3g})')
    if oo is not None:
        f += f_occ
    return list(unpack(u)), f, residual


def _london(r, centers, xp):
    """Imaginary ket derivative -R_ket x r / 2. Keep any leading batch axes."""
    return .5*xp.stack([r[..., (i+1) % 3, :, :]*centers[:, (i+2) % 3]
                        - r[..., (i+2) % 3, :, :]*centers[:, (i+1) % 3]
                        for i in range(3)], axis=-3)


def _forces(ds, block, coeff, occ, energy, p, q, xp):
    """Return -S_R/2 in the occupied block and F_R - S_R eps in MO/occupied order."""
    o = coeff[:, occ > 0]
    left = ds[:, p:q]
    so = left.swapaxes(-1, -2) @ o[p:q]
    so[:, p:q] += left @ o
    f = xp.asarray(block)
    if xp is np:
        f = coeff.T @ f @ o
    return -.5*(o.T @ so), f - (coeff.T @ so)*energy


def _nuclear(mf, orbitals, coeff, occ, ei, ds, h1, xp, tol, max_cycle):
    """Relax nuclear perturbations in blocks for both the spectrum and Hessian."""
    co = orbitals[0]
    slices = mf.mol.aoslice_by_atom()[:, 2:]
    n = len(slices)
    mo1 = [np.empty((n, 3, c.shape[0 if xp is np else 1], o.shape[1]))
           for c, o in zip(coeff, co)]
    e1 = [np.empty((n, 3, o.shape[1], o.shape[1])) for o in co]
    residual = 0.
    for start in range(0, n, 4):
        stop = min(n, start+4)
        oo, hs = [], []
        for c, w, e, f in zip(coeff, occ, ei, h1):
            blocks = [_forces(ds, f[a], c, w, e, *slices[a], xp) for a in range(start, stop)]
            oo.append(xp.concatenate([x[0] for x in blocks]))
            hs.append(xp.concatenate([x[1] for x in blocks]))
        rhs = [a[:, w == 0] for a, w in zip(hs, occ)]
        u, induced, err = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo)
        residual = max(residual, err)
        for i, (c, o, w, e) in enumerate(zip(coeff, co, occ, ei)):
            de = hs[i][:, w > 0] + (o.T @ induced[i] @ o)
            de += oo[i]*(e[:, None]-e)
            dc = xp.empty_like(hs[i])
            dc[:, w > 0], dc[:, w == 0] = oo[i], u[i]
            if xp is np:
                dc = c @ dc
            mo1[i][start:stop] = host(dc).reshape(stop-start, 3, *dc.shape[1:])
            e1[i][start:stop] = host(de).reshape(stop-start, 3, *de.shape[1:])
    return mo1, e1, residual


def tensors(mf, h1, hyb, xp, tol, max_cycle, native):
    """With a supplied Hessian solve six adjoint equations. With a native
    Hessian reuse the relaxed nuclear response for both tensors.
    """
    mol = mf.mol
    orbitals = _orbitals(mf, xp)
    co, cv, _, restricted, fac = orbitals
    coeff, occ, energy = xp.asarray(mf.mo_coeff), host(mf.mo_occ), xp.asarray(mf.mo_energy)
    if restricted:
        coeff = coeff[None]
        occ, energy, h1 = occ[None], energy[None], [h1]
    ei = [e[w > 0] for e, w in zip(energy, occ)]
    slices = mol.aoslice_by_atom()[:, 2:]
    positions = mol.atom_coords()
    centers = np.repeat(positions, slices[:, 1]-slices[:, 0], axis=0)
    f1 = _fock(mf, centers, hyb, xp)
    centers = xp.asarray(centers)
    s = xp.asarray(mf.get_ovlp())
    r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    london = _london(r, centers, xp)
    sb = london-london.swapaxes(-1, -2)
    oo = [-.5*(o.T @ sb @ o) for o in co]
    rhs = [v.T @ (f @ o - (sb @ o)*e) for o, v, e, f in zip(co, cv, ei, f1)]
    ub, _, magnetic_residual = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo, odd=True)
    # Project the full ket derivative out of the occupied space, including
    # the derivative of the basis. The arbitrary occupied rotation cancels.
    cb = [v @ u - o @ (o.T @ london @ o) for o, v, u in zip(co, cv, ub)]
    t = [xp.concatenate([r @ o, s @ b + london @ o]) for o, b in zip(co, cb)]
    ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    dr = -xp.asarray(mol.intor('int1e_irp', comp=9)).reshape(3, 3, mol.nao, mol.nao)
    dr = dr.transpose(1, 0, 3, 2)
    el = xp.zeros((mol.natm, 3, 6))
    hessian_args = {}
    if native:
        mo1, e1, residual = _nuclear(mf, orbitals, coeff, occ, ei, ds, h1, xp, tol, max_cycle)
        hessian_args = dict(mo1=mo1[0] if restricted else mo1,
                            mo_e1=e1[0] if restricted else e1)
    else:
        rhs = [v.T @ m for v, m in zip(cv, t)]
        z, vz, residual = _coupled(mf, orbitals, rhs, xp, tol, max_cycle)
    for spin, (o, c, w, b) in enumerate(zip(co, coeff, occ, cb)):
        if not native:
            # By self-adjointness V[U_oo] dotted into Z equals V[Z]
            # dotted into U_oo. Include both bra and ket derivatives.
            occ_term = o.T @ (t[spin] + vz[spin] @ o)
        for atom, (p, q) in enumerate(slices):
            if native:
                dc = xp.asarray(mo1[spin][atom])
                if xp is not np:
                    dc = c @ dc
                el[atom] += xp.einsum('xmi,ymi->xy', dc, t[spin])
            else:
                uoo, hs = _forces(ds, h1[spin][atom], c, w, ei[spin], p, q, xp)
                el[atom] += xp.einsum('xvi,yvi->xy', hs[:, w == 0], z[spin])
                el[atom] += xp.einsum('xji,yji->xy', uoo, occ_term)
            left = ds[:, p:q]
            # Explicit derivative of the bra AO against the electric and
            # projected magnetic kets. Include the mixed London overlap.
            grad = dr[:, :, p:q]
            el[atom, :, :3] += xp.einsum('xypi,pi->xy', grad @ o, o[p:q])
            mixed = left[:, None] @ b + _london(grad, centers, xp) @ o
            el[atom, :, 3:] += xp.einsum('xypi,pi->xy', mixed, o[p:q])
    el = host(el)*fac
    polar_nuc = mol.atom_charges()[:, None, None]*np.eye(3)
    axial_nuc = .25*np.cross(positions[:, None, :], polar_nuc)
    return dict(apt=polar_nuc-2*el[:, :, :3], aat=axial_nuc+el[:, :, 3:],
                magnetic_residual=magnetic_residual, response_residual=residual), hessian_args


@contextmanager
def _origin(mol):
    # PySCF resets the coordinates after with_rinv_at_nucleus, but leaves
    # the last atom index in the integral environment after a Hessian.
    atom = mol._env[AS_RINV_ORIG_ATOM]
    with mol.with_common_orig((0, 0, 0)):
        try:
            yield
        finally:
            mol._env[AS_RINV_ORIG_ATOM] = atom


def response(mf, native, tol, max_cycle):
    from .multipole import _reference

    xp = _reference(mf, tol, max_cycle)
    if hasattr(mf, 'field_components') or getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('VCD requires an unperturbed reference without density fitting')
    if mf.mol.natm < 2:
        raise ValueError('VCD requires a molecule with at least two atoms')
    hyb = 1.
    if hasattr(mf, 'xc'):
        omega, _, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
        if omega != 0 or mf._numint._xc_type(mf.xc) not in ('HF', 'LDA', 'GGA'):
            raise NotImplementedError('VCD supports LDA, GGA and global hybrids')
    obj = mf.copy()
    obj.chkfile = None
    driver = obj.Hessian()
    with _origin(obj.mol):
        h1 = driver.make_h1(obj.mo_coeff, obj.mo_occ)
        result, relaxed = tensors(obj, h1, hyb, xp, tol, max_cycle, native)
        result['backend'] = 'cpu' if xp is np else 'gpu'
        h = None
        if native:
            # Share the force terms with the analytic Hessian. PySCF stores
            # them in AO pairs, GPU4PySCF in MO by occupied MO pairs.
            kwargs = dict(h1ao=h1) if xp is np else dict(h1mo=h1)
            h = host(driver.hess_elec(**kwargs, **relaxed)) + driver.hess_nuc(obj.mol)
            if obj.do_disp():
                h += driver.get_dispersion()
    return result, h
