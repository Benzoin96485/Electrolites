"""Analytic polar and axial tensors of single determinants in a London basis."""
import numpy as np

from ._hf1e import core_only, zero_response
from ._nuclear_response import _coupled, _forces, _nuclear, _origin
from ._polar_response import _orbitals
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


def _fock(mf, centers, hyb, xp, *, semilocal=True, potential=None):
    """Imaginary first-order Fock matrix without the induced density.

    semilocal=False omits the XC potential, for functionals treated elsewhere.
    potential can supply the complete explicit two-electron derivative.
    """
    mol = mf.mol
    dm = mf.make_rdm1()
    restricted = dm.ndim == 2
    h = -.5*mol.intor('int1e_giao_irjxp', 3)
    h -= mol.intor_asymmetric('int1e_ignuc', 3)
    h -= mol.intor('int1e_igkin', 3)
    if potential is not None:
        result = xp.asarray(h) + potential
    else:
        j, k = _jk(mol, dm[None] if restricted else dm, hyb != 0, xp)
        h = xp.asarray(h) + j.sum(axis=0)
        result = xp.broadcast_to(h, j.shape).copy()
        if k is not None:
            result -= (.5 if restricted else 1.)*hyb*k
    if semilocal and hasattr(mf, 'xc') and mf._numint._xc_type(mf.xc) != 'HF':
        if xp is np:
            result += _xc_cpu(mf, dm, centers)
        elif restricted:
            from .fastnmr import nr_rks
            result[0] += nr_rks(mf._numint, mol, mf.grids, mf.xc, dm)
        else:
            from .nmr_uks import get_vxc_giao
            result += get_vxc_giao(mf._numint, mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ)
    return result


def _london(r, centers, xp):
    """Imaginary ket derivative -R_ket x r / 2. Keep any leading batch axes."""
    return .5*xp.stack([r[..., (i+1) % 3, :, :]*centers[:, (i+2) % 3]
                        - r[..., (i+2) % 3, :, :]*centers[:, (i+1) % 3]
                        for i in range(3)], axis=-3)


def _equations(mf, h1, xp, field):
    """Build the real nuclear perturbations shared by the vibrational drivers."""
    mol = mf.mol
    orbitals = _orbitals(mf, xp)
    co, _, _, restricted, _ = orbitals
    coeff, occ, energy = xp.asarray(mf.mo_coeff), host(mf.mo_occ), xp.asarray(mf.mo_energy)
    if restricted:
        coeff = coeff[None]
        occ, energy, h1 = occ[None], energy[None], [h1]
    ei = [e[w > 0] for e, w in zip(energy, occ)]
    kernel = zero_response if core_only(mf) else None
    if field is not None:
        # Both spins see the field from the total density. This static
        # derivative applies to the six adjoints and nuclear motion alike.
        vacuum = kernel or mf.gen_response(hermi=1)

        def kernel(dm):
            return vacuum(dm)+field.response(dm if restricted else dm.sum(axis=0))

        dv = field.fock1().reshape(mol.natm, 3, mol.nao, mol.nao)
        for f, c, o in zip(h1, coeff, co):
            for a, matrix in enumerate(dv):
                f[a] += matrix if xp is np else c.T @ matrix @ o
    ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    return orbitals, coeff, occ, ei, ds, h1, kernel


def _relax(mf, equations, xp, tol, max_cycle):
    """Nuclear orbital response and contractions needed by the Hessian."""
    orbitals, coeff, occ, ei, ds, h1, kernel = equations
    restricted = orbitals[3]
    mo1, e1, residual = _nuclear(mf, orbitals, coeff, occ, ei, ds, h1, xp, tol,
                                 max_cycle, kernel=kernel)
    args = dict(mo1=mo1[0] if restricted else mo1, mo_e1=e1[0] if restricted else e1)
    return args, mo1, residual


def tensors(mf, h1, exchange, xp, tol, max_cycle, native, *, tau, field=None, f1=None,
            magnetic=True):
    """Use the relaxed nuclear response or three adjoints per tensor."""
    mol = mf.mol
    slices = mol.aoslice_by_atom()[:, 2:]
    positions = mol.atom_coords()
    equations = _equations(mf, h1, xp, field)
    orbitals, coeff, occ, ei, ds, h1, kernel = equations
    co, cv, _, restricted, fac = orbitals
    r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    if magnetic:
        from .magnetizability import _first_order
        ub, magnetic_residual = _first_order(mf, xp, exchange, tol, max_cycle, f1,
                                             virtual_only=True, tau=tau)
        centers = xp.asarray(np.repeat(positions, slices[:, 1]-slices[:, 0], axis=0))
        s = xp.asarray(mf.get_ovlp())
        london = _london(r, centers, xp)
        # Project the full ket derivative out of the occupied space, including
        # the derivative of the basis. The arbitrary occupied rotation cancels.
        cb = [v @ u - o @ (o.T @ london @ o) for o, v, u in zip(co, cv, ub)]
        t = [xp.concatenate([r @ o, s @ b + london @ o]) for o, b in zip(co, cb)]
    else:
        t = [r @ o for o in co]
    dr = -xp.asarray(mol.intor('int1e_irp', comp=9)).reshape(3, 3, mol.nao, mol.nao)
    dr = dr.transpose(1, 0, 3, 2)
    el = xp.zeros((mol.natm, 3, 6 if magnetic else 3))
    hessian_args = {}
    if native:
        hessian_args, mo1, residual = _relax(mf, equations, xp, tol, max_cycle)
    else:
        rhs = [v.T @ m for v, m in zip(cv, t)]
        z, vz, residual = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, kernel=kernel)
    for spin, (o, c, w) in enumerate(zip(co, coeff, occ)):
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
            # Explicit derivative of the bra AO against the electric and
            # projected magnetic kets. Include the mixed London overlap.
            grad = dr[:, :, p:q]
            el[atom, :, :3] += xp.einsum('xypi,pi->xy', grad @ o, o[p:q])
            if magnetic:
                mixed = ds[:, None, p:q] @ cb[spin] + _london(grad, centers, xp) @ o
                el[atom, :, 3:] += xp.einsum('xypi,pi->xy', mixed, o[p:q])
    el = host(el)*fac
    polar_nuc = mol.atom_charges()[:, None, None]*np.eye(3)
    result = dict(apt=polar_nuc-2*el[:, :, :3], response_residual=residual)
    if magnetic:
        axial_nuc = .25*np.cross(positions[:, None, :], polar_nuc)
        result.update(aat=axial_nuc+el[:, :, 3:], magnetic_residual=magnetic_residual)
    else:
        electronic = sum(xp.einsum('xmi,mi->x', u, o) for u, o in zip(t, co))
        result['dipole'] = mol.atom_charges() @ positions - fac*host(electronic)
    return result, hessian_args


def _perturbations(driver, mf, exchange, xp, native, moving):
    """Return first-order Hamiltonians and an optional explicit grid Hessian."""
    kind = exchange[-1]
    if xp is not np and moving:
        if mf.small_rho_cutoff > 1.e-20:
            raise NotImplementedError('GPU moving grids require small_rho_cutoff=0 before SCF')
        if not hasattr(driver, 'grid_response'):
            raise NotImplementedError('GPU backend lacks grid response')
        driver.grid_response = True
    if (xp is not np and kind == 'MGGA' and mf.mo_occ.ndim == 1 and not moving):
        from ._mgga_h1 import fixed_grid, make_h1
        if len(mf.mol._ecpbas):
            # fixed_grid builds the core directly, bypassing the Hessian
            # mixin. Keep the contracted scalar derivative in this branch.
            from pyscf import lib
            from gpu4pyscf.grad.rhf import get_grad_hcore
            from ._scalar_ecp import _without_ecp, ecp_derivative_generator
            bare = lib.view(mf, type(mf))
            bare.mol = _without_ecp(mf.mol)
            h1 = get_grad_hcore(bare.Gradients())
            ecp = ecp_derivative_generator(mf.mol)
            c = mf.mo_coeff
            o = c[:, mf.mo_occ > 0]
            for i in range(mf.mol.natm):
                h1[i] += c.T @ xp.asarray(ecp(i)) @ o
            return fixed_grid(mf, exchange, h1=h1), None
        return make_h1(driver, mf, exchange), None
    h1 = driver.make_h1(mf.mo_coeff, mf.mo_occ)
    if not moving or xp is not np:
        return h1, None
    # PySCF 2.13 fixes the XC quadrature. Add back point and partition
    # motion, using only first derivatives when a Hessian is supplied.
    spin_h1 = [h1] if np.ndim(mf.mo_occ) == 1 else h1
    if native:
        from ._pressure_grid import motion
        grid2, grid1 = motion(mf)
        for matrices, correction in zip(spin_h1, grid1, strict=True):
            for a, term in enumerate(correction):
                matrices[a] += term
        return h1, grid2
    from ._efg_hfc_grad import _moving_grid
    dm = np.asarray(mf.make_rdm1()).reshape(-1, mf.mol.nao, mf.mol.nao)
    _moving_grid(mf, kind, dm, spin_h1)
    return h1, None


def _ecp_driver(obj, xp):
    """Use the same contracted scalar potential in both nuclear orders."""
    from pyscf import lib
    from ._scalar_ecp import DeviceScalarECPHess, ScalarECPGrad, ScalarECPHess

    if xp is np:
        # CPU make_h1 fetches the gradient driver from the reference.
        # Keep this change on the private copy used in response().
        make_grad = obj.nuc_grad_method

        def gradient():
            grad = make_grad()
            if not isinstance(grad, ScalarECPGrad):
                lib.set_class(grad, (ScalarECPGrad, type(grad)))
            return grad

        obj.nuc_grad_method = gradient
    elif hasattr(obj, 'grids'):
        obj.cphf_grids = obj.grids
    driver = obj.Hessian()
    mixin = ScalarECPHess if xp is np else DeviceScalarECPHess
    if not isinstance(driver, mixin):
        lib.set_class(driver, (mixin, type(driver)))
    return driver


def response(mf, native, tol, max_cycle, tau='dobson', grid_response=False, *, ecp_path=None):
    return _compute(mf, native, tol, max_cycle, tau, grid_response, ecp_path, task='vcd')


def infrared(mf, native, tol, max_cycle, grid_response):
    """Ground-state solute dipole and its analytic nuclear derivatives."""
    return _compute(mf, native, tol, max_cycle, 'dobson', grid_response, None, task='ir')


def nuclear_hessian(mf):
    """Ground-state force constants with moving grids and no magnetic solve."""
    return _compute(mf, True, 1.e-10, 80, 'dobson', True, None, task='hessian')[1]


def _pair_virtuals(obj, kind, xp, pcm, *, align_occupied=False):
    """Align the virtual Fock block with the kernel of a two-electron RKS state.

    One real occupied spatial orbital has tau=tau_W. At this boundary
    (e.g., TPSS correlation) the virtual block can change between the
    last SCF build and the density used for response, even at negligible
    occupied gradients. Keep the occupied orbital exactly. The analytic
    Raman driver also needs its scalar energy in the reduced functional.
    Work on a private driver, with the solved reaction potential held fixed.
    """
    if kind != 'MGGA' or obj.mo_occ.ndim != 1 or obj.mol.nelectron != 2:
        return None
    virtual = obj.mo_occ == 0
    if not bool(virtual.any()):
        return None
    c, e = obj.mo_coeff, obj.mo_energy
    v, ev = c[:, virtual], e[virtual]
    eo = e[~virtual][0]
    if not bool(xp.all(xp.isfinite(ev) & (ev > eo))):
        raise ValueError('positive finite orbital gaps required for orbital response')
    f = obj.get_fock(dm=obj.make_rdm1())
    if pcm is not None:
        f = f+xp.asarray(pcm[0].with_solvent.v)
    if align_occupied:
        occupied = c[:, ~virtual]
        eo = (occupied.T @ f @ occupied)[0, 0]
        if not bool(xp.all(xp.isfinite(eo) & (ev > eo))):
            raise ValueError('positive finite orbital gaps required for orbital response')
        obj.mo_energy = e = e.copy()
        e[~virtual] = eo
    fv = v.T @ f @ v
    fv = (fv+fv.T)*.5
    delta = float(abs(fv-xp.diag(ev)).max())
    if not np.isfinite(delta):
        raise ValueError('nonfinite virtual Fock matrix')
    if delta > 1.e-10:
        # No divisions by virtual-virtual gaps, including exact degeneracies.
        levels, rotation = xp.linalg.eigh(fv)
        if not bool(xp.all(xp.isfinite(levels) & (levels > eo))):
            raise ValueError('positive finite orbital gaps required for orbital response')
        obj.mo_coeff, obj.mo_energy = c.copy(), e.copy()
        obj.mo_coeff[:, virtual] = v @ rotation
        obj.mo_energy[virtual] = levels
    return delta


def _compute(mf, native, tol, max_cycle, tau, grid_response, ecp_path, *, task):
    from .magnetizability import _reference, _solvent_reference

    bare, pcm = _solvent_reference(mf)
    vcd = task == 'vcd'
    ecp = bool(len(bare.mol._ecpbas))
    if ecp and vcd and ecp_path is None:
        raise NotImplementedError("scalar ECP VCD requires ecp_path='center' or 'straight'")
    xp, exchange = _reference(bare, tol, max_cycle, ecp_path=ecp_path,
                              allow_df=not ecp, scalar_ecp=ecp and not vcd)
    if tau not in ('dobson', 'ms', 'gi'):
        raise ValueError('tau must be dobson, ms or gi')
    if tau != 'dobson' and exchange[-1] != 'MGGA':
        raise ValueError('alternative tau prescriptions require a meta-GGA')
    if mf.mol.natm < 2:
        raise ValueError('vibrational response requires a molecule with at least two atoms')
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    moving = bool(grid_response and exchange[-1] != 'HF')
    obj = bare.copy()
    obj.chkfile = None
    fitted = getattr(obj, 'with_df', None) is not None
    if fitted:
        from ._rij_hessian import copy_fit
        copy_fit(obj, xp)
    _pair_virtuals(obj, exchange[-1], xp, pcm)
    # Also route pure UKS J-only Hessians around PySCF's UHF
    # with_k=False path, which accesses unallocated exchange arrays.
    pure_uks = xp is np and native and obj.mo_occ.ndim == 2 and not any(exchange[1:3])
    rij = fitted and (getattr(obj, 'only_dfj', False) or pure_uks)
    core = core_only(obj)
    direct = obj.undo_df() if fitted and (rij or core) else obj
    driver = _ecp_driver(obj, xp) if ecp else direct.Hessian()
    with _origin(obj.mol):
        if core:
            if xp is not np:
                raise NotImplementedError('HF1e VCD needs a CPU reference')
            grad = direct.nuc_grad_method().hcore_generator(obj.mol)
            h1 = np.array([grad(a) for a in range(obj.mol.natm)])
            h1, extra2 = (h1, h1.copy()), None
        else:
            h1, extra2 = _perturbations(driver, direct, exchange, xp, native, moving)
            if rij:
                from ._rij_hessian import replace_coulomb
                j2 = replace_coulomb(obj, driver, h1, xp, native)
                if native:
                    extra2 = j2 if extra2 is None else extra2+j2
        field, f1 = None, None
        if pcm is not None:
            from ._magnetic_pcm import response as field_response
            # A scalar ESP has zero first magnetic derivative. The
            # existing surface charges contribute through the AO phases.
            f1, _ = field_response(*pcm, order=int(vcd))
            dm = obj.make_rdm1()
            d = dm if dm.ndim == 2 else dm.sum(axis=0)
            if mf.with_solvent.method.upper() in ('C-PCM', 'CPCM'):
                from ._tda_cpcm import ground_field
                field = ground_field(mf, second=native)
                zero = xp.zeros_like(d)
                field.first(d, zero, zero)
            else:
                from ._vcd_pcm import GaussianField
                field = GaussianField(mf.with_solvent, d, xp)
        if ecp_path is not None:
            # AATs contain an overlap of first derivatives of the
            # determinant. Only the first magnetic derivative is needed.
            from ._magnetic_ecp import derivatives
            potential, _ = derivatives(obj.mol, None, ecp_path)
            f1 = potential if f1 is None else f1+potential
        if task != 'hessian':
            result, relaxed = tensors(obj, h1, exchange, xp, tol, max_cycle, native,
                                      tau=tau, field=field, f1=f1, magnetic=vcd)
            result['backend'] = 'cpu' if xp is np else 'gpu'
            result['grid_response'] = moving
            if ecp_path is not None:
                result['ecp_path'] = ecp_path
        else:
            equations = _equations(obj, h1, xp, field)
            relaxed = _relax(obj, equations, xp, tol, max_cycle)[0]
            result = None
        h = None
        if native:
            # Share the force terms with the analytic Hessian. PySCF stores
            # them in AO pairs, GPU4PySCF in MO by occupied MO pairs.
            kwargs = dict(h1ao=h1) if xp is np else dict(h1mo=h1)
            h = host(driver.hess_elec(**kwargs, **relaxed)) + driver.hess_nuc(obj.mol)
            if extra2 is not None:
                h += extra2
            if field is not None:
                h += host(field.ground_hessian())
            if obj.do_disp():
                h += driver.get_dispersion()
    return result, h
