"""Mixed electric-field and nuclear derivatives for molecular Raman activities."""
from copy import copy
from numbers import Integral, Real

import numpy as np

from ._hf1e import core_only
from ._polar_response import static_response
from ._population import array_module, host, real_array


def reference(mf, *, ground_state=False):
    """Isolate mutable SCF and PCM state at the fixed geometry."""
    if not mf.converged:
        raise ValueError('converge the reference before computing Raman activities')
    mol = mf.mol
    ecp = bool(len(mol._ecpbas))
    if (hasattr(mol, 'lattice_vectors') or (mol.has_ecp() and not (ecp and ground_state))
            or getattr(mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None or hasattr(mf, 'field_components')
            or getattr(mf, 'mm_mol', None) is not None or getattr(mf, 'electric_field', None) is not None):
        raise NotImplementedError('Raman requires an all-electron molecule without external fields')
    xp = array_module(mf.mo_coeff)
    coeff = real_array(xp, mf.mo_coeff, 'orbitals')
    occ = host(mf.mo_occ)
    if (occ.ndim not in (1, 2) or (occ.ndim == 2 and len(occ) != 2)
            or coeff.shape != (*occ.shape[:-1], mol.nao, occ.shape[-1])
            or not np.isin(occ, (0, 2 if occ.ndim == 1 else 1)).all()
            or occ.sum() != mol.nelectron):
        raise NotImplementedError('Raman requires integer RHF/RKS or UHF/UKS occupations')
    if hasattr(mf, 'xc') and mf.do_nlc():
        raise NotImplementedError('nonlocal XC Raman derivatives')
    obj = mf.copy()
    obj.scf_summary = {}
    obj.chkfile = None
    pcm = getattr(mf, 'with_solvent', None)
    fitted = getattr(obj, 'with_df', None) is not None
    if ecp:
        from ._magnetic_ecp import check_scalar
        check_scalar(mol)
        if fitted:
            raise NotImplementedError('scalar ECP Raman requires SCF without density fitting')
    if core_only(mf):
        # HF1e never solves for a reaction field and diagonalizes h even
        # with only_dfj=True. Its derivatives must use the same Hamiltonian.
        if pcm is not None:
            raise NotImplementedError('HF1e has no solvent SCF, use an iterative UHF driver')
        if fitted:
            obj = obj.undo_df()
    elif fitted:
        from ._rij_hessian import copy_fit
        copy_fit(obj, xp)
    if pcm is not None:
        if xp is np:
            from pyscf.solvent.pcm import PCM
        else:
            from gpu4pyscf.solvent.pcm import PCM
        frozen_dm = getattr(pcm, 'frozen_dm0_for_finite_difference_without_response', None)
        from .td_point_potential import _is_point
        point = _is_point(pcm)
        if point and not ground_state:
            raise NotImplementedError('point potentials require ground-state Raman')
        if ecp and (point or type(pcm) is not PCM or pcm.method.upper() not in ('C-PCM', 'CPCM')):
            raise NotImplementedError('scalar ECP Raman supports vacuum and Gaussian C-PCM')
        if point or ecp or (ground_state and type(pcm) is PCM and pcm.method.upper() not in ('C-PCM', 'CPCM')):
            # Only opt in for the ground-state Raman entry points.
            # Recheck the stationary charges, energy and AO potential.
            from ._magnetic_pcm import prepare, response
            _, state = prepare(mf)
            response(mf, state, order=0)
            if point:
                # _PointSCF.copy() has already cloned the matched driver
                # and model, including the surface configuration and grids.
                obj.with_solvent.equilibrium_solvation = True
                return obj
            if np.any(mol.atom_charges() == 0):
                raise NotImplementedError('Gaussian PCM derivatives require real atoms')
        elif (not isinstance(pcm, PCM) or pcm.method.upper() not in ('C-PCM', 'CPCM')
              or pcm.frozen or frozen_dm is not None):
            raise NotImplementedError('requires unfrozen equilibrium C-PCM')
        obj.with_solvent = copy(pcm)
        obj.with_solvent.surface = copy(pcm.surface)
        obj.with_solvent._intermediates = copy(pcm._intermediates)
        obj.with_solvent.equilibrium_solvation = True
    return obj


def hessian(mf, obj):
    """Use the same force model for field and nuclear perturbations."""
    pcm = getattr(mf, 'with_solvent', None)
    if (hasattr(mf, 'xc') or getattr(mf, 'only_dfj', False) or mf.mol.nelectron == 1
            or hasattr(mf, '_point_model') or len(mf.mol._ecpbas)
            or (pcm is not None and pcm.method.upper() not in ('C-PCM', 'CPCM'))):
        # The native CPU KS driver holds its integration grid fixed.
        # Keep the original stationary field for solution validation.
        from ._vcd import nuclear_hessian
        return nuclear_hessian(mf)
    return obj.Hessian().kernel()


def _fixed_cavity(pcm, xp, *, point=None):
    """Reuse PCM integrals and factorization on a private fixed cavity."""
    from scipy.linalg import lu_factor, lu_solve

    if not pcm._intermediates:
        pcm.build()
    cache = pcm._intermediates
    mol = pcm.mol
    nao = mol.nao
    coords = pcm.surface['grid_coords']
    # Bound this optional cache. Larger cavities use the backend's blocked
    # contractions throughout, with the same charge solver.
    if point is not None:
        # The derivative workspace already holds the electronic potential
        # integrals, including the electron sign, at the unsmeared centers.
        surface = point.b.reshape(nao**2, len(coords))
        pcm._get_v = lambda d: -(d.reshape(-1, nao**2) @ surface)
        pcm._get_vmat = lambda q: (q @ surface.T).reshape(-1, nao, nao)
    elif len(coords)*nao**2*8 <= min(64*1024**2, mol.max_memory*1.e5):
        exponents = pcm.surface['charge_exp']**2
        if xp is np:
            from pyscf import df, gto
            fake = gto.fakemol_for_charges(coords, expnt=exponents)
            fake.cart = mol.cart
            ints = df.incore.aux_e2(mol, fake, intor='int3c2e', aosym='s1').transpose(2, 0, 1)
        else:
            from gpu4pyscf.gto.int3c1e import int1e_grids
            ints = int1e_grids(mol, coords, charge_exponents=exponents, intopt=pcm.intopt)
        surface = xp.asarray(ints).reshape(len(coords), -1)
        pcm._get_v = lambda d: d.reshape(-1, nao**2) @ surface.T
        pcm._get_vmat = lambda q: -(q @ surface).reshape(-1, nao, nao)
    if xp is not np:
        return
    # GPU4PySCF already caches its LU. For IEF-PCM and SS(V)PE the
    # forward charge and the variational charge are different.
    lu = lu_factor(cache['K'])
    conductor = pcm.method.upper() in ('C-PCM', 'CPCM', 'COSMO')
    # Keep the closures independent of the object they are attached to so
    # the surface integrals and LU can be released after the last field.
    ops = copy(pcm)

    def charges(potential):
        if conductor:
            q = -cache['f_epsilon']*lu_solve(lu, potential.T).T
            return q, q
        r = cache['R']
        q = lu_solve(lu, r @ potential.T)
        adjoint = r.T @ lu_solve(lu, potential.T, trans=1)
        return q.T, .5*(q+adjoint).T

    def potential(dm):
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        v = ops.v_grids_n - ops._get_v(dm[None])[0]
        q, variational = charges(v)
        cache.update(dm=dm[None], q=q, q_sym=variational, v_grids=v)
        return .5*(variational @ v), ops._get_vmat(variational)[0]

    def response(dms):
        v = -ops._get_v(dms.reshape(-1, nao, nao))
        return ops._get_vmat(charges(v)[1]).reshape(dms.shape)

    pcm._get_vind = potential
    pcm._B_dot_x = response


def _point_response(mf, point):
    """Provide only the equilibrium, real kernel needed for an initial guess."""
    vacuum = mf.undo_solvent().gen_response(hermi=1)
    restricted = mf.mo_occ.ndim == 1

    def kernel(hermi):
        if hermi != 1:
            raise NotImplementedError('point potential requires a static electric perturbation')

        def apply(dm):
            d = dm if restricted else dm.sum(axis=0)
            return vacuum(dm)+point.response(d)

        return apply

    # Leave the point SCF guard in force on the actual field solver.
    response = copy(mf)
    response.gen_response = kernel
    return response


def _polish(mf, xp, h, s, tol):
    """Converge the commutator before the second difference amplifies SCF noise."""
    from pyscf.lib.diis import DIIS

    diis = DIIS()
    core = core_only(mf)
    for _ in range(24):
        dm = mf.make_rdm1()
        if core:
            fock = xp.broadcast_to(h, dm.shape)
        else:
            v = mf.get_veff(mf.mol, dm)
            fock = mf.get_fock(h, s, v, dm)
        err = fock @ dm @ s
        err = err - err.swapaxes(-1, -2)
        norm = float(abs(err).max())
        if not np.isfinite(norm):
            raise RuntimeError('nonfinite Raman field residual')
        # Keep the original SCF orthogonal space even for a rectangular C.
        c = xp.asarray(mf.mo_coeff)
        if norm > tol:
            fock = xp.asarray(diis.update(host(fock), xerr=host(err)*1e8))
        energy, rotation = xp.linalg.eigh(c.swapaxes(-1, -2) @ fock @ c)
        mf.mo_energy, mf.mo_coeff = energy, c @ rotation
        if norm <= tol:
            return norm
    raise RuntimeError(f'unconverged Raman field SCF (commutator {norm:.3g})')


def derivative(mf, step, extrapolate, *, conv_tol=1e-10, conv_tol_grad=1e-6,
               max_cycle=100, first_order_guess=True):
    """Evaluate -d²g/dF² for a private SCF driver from reference()."""
    for arg in (step, conv_tol, conv_tol_grad):
        if not isinstance(arg, Real) or isinstance(arg, bool) or not np.isfinite(arg) or arg <= 0:
            raise ValueError('positive finite field step and tolerances required')
    if (not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1
            or not isinstance(extrapolate, (bool, np.bool_))):
        raise ValueError('expected a positive max_cycle and a boolean extrapolate')
    mol = mf.mol
    xp = array_module(mf.mo_coeff)
    point = None
    if hasattr(mf, '_point_model'):
        from .td_point_potential import _ground_field
        point = _ground_field(mf)
    if getattr(mf, 'with_solvent', None) is not None:
        _fixed_cavity(mf.with_solvent, xp, point=point)
    with mol.with_common_orig((0, 0, 0)):
        mu = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
        dmu = -xp.asarray(mol.intor('int1e_irp')).reshape(3, 3, mol.nao, mol.nao)
    h0, s = xp.asarray(mf.get_hcore()), xp.asarray(mf.get_ovlp())
    dm0 = xp.asarray(mf.make_rdm1())
    if first_order_guess:
        source = mf if point is None else _point_response(mf, point)
        r = static_response(source, mu, xp, 1e-9, 80)
        pdm = r['dms'][0] if r['restricted'] else xp.stack(r['dms'], axis=1)
        del r
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = max_cycle
    slices = mol.aoslice_by_atom()[:, 2:]
    cycles = []
    residuals = []
    polish_tol = 2.e-11
    if len(mol._ecpbas) and step < .0005:
        # Reducing a field difference amplifies residual gradient noise
        # as 1 / step**2. Follow that scaling down to the SCF noise floor.
        polish_tol = max(5.e-13, polish_tol*(step/.0005)**2)

    def gradient(field):
        e = xp.asarray(field)
        h = h0 + xp.einsum('d,dij->ij', e, mu)
        mf.get_hcore = lambda *args, **kwargs: h
        guess = dm0 + xp.einsum('d,d...->...', e, pdm) if first_order_guess else dm0
        mf.kernel(dm0=guess)
        cycles.append(getattr(mf, 'cycles', -1))
        if not mf.converged:
            raise RuntimeError(f'unconverged Raman field SCF at {field}')
        residuals.append(_polish(mf, xp, h, s, polish_tol))
        if point is not None:
            grad = mf.undo_solvent().Gradients()
        elif xp is not np and getattr(mf, 'only_dfj', False):
            # Always use direct K for RI-J, also for decorated references.
            if getattr(mf, 'with_solvent', None) is not None:
                from ._moist_ri import gpu_gradient
                grad = gpu_gradient(mf)
            else:
                from ._rij_gradient import gradient as fitted_gradient
                grad = fitted_gradient(mf, mf.undo_df().Gradients())
        else:
            grad = mf.Gradients()
        if (point is None and getattr(mf, 'with_solvent', None) is not None
                and not hasattr(grad, 'de_solvent')):
            raise NotImplementedError('attached gradient driver does not include the solvent')
        if len(mol._ecpbas):
            # Differentiate the contracted potential seen by each field
            # calculation. The effective ionic field term is added below.
            from pyscf import lib
            from ._scalar_ecp import DeviceScalarECPGrad, ScalarECPGrad
            mixin = ScalarECPGrad if xp is np else DeviceScalarECPGrad
            if not isinstance(grad, mixin):
                lib.set_class(grad, (mixin, type(grad)))
            if xp is np and hasattr(mf, 'grids'):
                # The atomic partition uses element radii. Only its
                # derivative needs the full-Z view on affected releases.
                from ._ecp_grid import response_grid
                grad.grids = response_grid(mf.grids)
        if hasattr(grad, 'grid_response'):
            grad.grid_response = True
        g = xp.asarray(grad.kernel())
        dm = xp.asarray(mf.make_rdm1())
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        if point is not None:
            zero = xp.zeros_like(dm)
            g += point.first(dm, zero, zero)
        # Explicit derivative of the electronic and nuclear field energy.
        # int1e_irp differentiates the ket. The bra contributes equally.
        t = 2*xp.einsum('d,dxij,ij->xj', e, dmu, dm)
        for a, (p0, p1) in enumerate(slices):
            g[a] += t[:, p0:p1].sum(axis=1) - mol.atom_charge(a)*e
        return host(g).copy()

    g0 = gradient(np.zeros(3))
    changes = []

    def second(direction):
        def central(h):
            return (2*g0-gradient(h*direction)-gradient(-h*direction))/h**2

        large = central(step)
        if not extrapolate:
            return large
        small = central(step/2)
        if len(mol._ecpbas):
            # Strongly polarizable sites can leave the perturbative
            # regime before the field SCF shows any sign of trouble.
            changes.append(abs(small-large).max()/max(abs(small).max(), 1.e-4))
        return (4*small-large)/3

    da = np.empty((mol.natm, 3, 3, 3))
    unit = np.eye(3)
    for i in range(3):
        da[:, :, i, i] = second(unit[i])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        total = second(unit[i]+unit[j])
        da[:, :, i, j] = da[:, :, j, i] = (total-da[:, :, i, i]-da[:, :, j, j])/2
    if not np.isfinite(da).all():
        raise RuntimeError('nonfinite polarizability derivative')
    if changes and max(changes) > .01:
        import warnings
        warnings.warn(f'ECP Raman field curvature changed by {max(changes):.1%} when halving '
                      f'the step from {step:g}. Check convergence at smaller field steps.',
                      RuntimeWarning, stacklevel=3)
    return da, cycles, max(residuals)
