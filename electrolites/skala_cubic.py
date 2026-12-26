"""Static Skala hyperpolarizability and Raman response by the 2n+1 rule.

Differentiate a stationary Lagrangian with occupied coefficients and
orthonormality multipliers linear in the field and nuclear perturbations.
The density on this trial path is quadratic.  Only first-order response
equations are needed, even for the nonlocal XC contribution.
"""
from itertools import permutations
import warnings

import numpy as np
from pyscf.data import nist

from . import _skala
from ._nuclear_response import _origin
from ._polar_response import _orbitals, static_response
from ._skala_moving_grid import _moving_features, explicit_xc
from .skala_hessian import Hessian, _j_deriv, _modes, _solve_nuclear


def _xc(mf, dm, orbitals, moving):
    """Differentiate E_xc[P(C+t C'), R+t R'] twice in F and once in t."""
    import torch
    mol, device = mf.mol, mf.device
    size = 3 + (3*mol.natm if moving else 0)
    with torch.enable_grad():
        p = torch.as_tensor(dm, device=device)
        t = p.new_zeros(size, requires_grad=True)
        densities = []
        for co, dc, _ in orbitals:
            o = torch.as_tensor(co, device=device)
            c = torch.einsum('x,xmi->mi', t, torch.as_tensor(dc, device=device))
            densities.append(c @ o.T + o @ c.T + c @ c.T)
        p = p + (2*densities[0] if p.ndim == 2 else torch.stack(densities))
        if moving:
            features = _moving_features(mf, p, t[3:].reshape(mol.natm, 3))
        else:
            features = _skala._features(mol, mf.grids, p, device, mf.block_size)
        exc = mf._model.get_exc(features)
        grad, = torch.autograd.grad(exc, t, create_graph=True)
        result = p.new_zeros(size, 3, 3)
        if grad.requires_grad:
            for i in range(3):
                row, = torch.autograd.grad(grad[i], t, create_graph=True)
                if row.requires_grad:
                    for j in range(3):
                        result[:, i, j], = torch.autograd.grad(
                            row[j], t, retain_graph=(i, j) != (2, 2))
                del row
    if not torch.isfinite(result).all():
        raise FloatingPointError('non-finite Skala third derivative')
    return result.cpu().numpy()


def _first(field, r, nuclear):
    """Combine orbital and occupied-energy derivatives in (field, nuclei) order."""
    blocks = []
    for spin, (o, v, u) in enumerate(zip(field['co'], field['cv'], field['us'])):
        dc = v @ u
        de = o.T @ (r+field['v1'][spin]) @ o
        if nuclear is not None:
            n = nuclear.s1.shape[0]*3
            # An unrestricted one-electron reference has an empty spin block.
            dc = np.concatenate((dc, nuclear.dc[spin].reshape(n, *o.shape)))
            de = np.concatenate((de, nuclear.de[spin].reshape(n, *de.shape[1:])))
        blocks.append((o, dc, .5*(de+de.swapaxes(-2, -1))))
    return blocks


def _lagrangian(mf, r, orbitals, fac, nuclear):
    """Non-XC third derivatives on the linear trial path, with Pulay terms."""
    mol = mf.mol
    s = mf.get_ovlp()
    d = fac*sum(dc @ o.T for o, dc, _ in orbitals)
    d = d+d.swapaxes(-2, -1)
    # First derivative of the core plus J on the trial path.
    f = mf.get_j(mol, d)
    f[:3] += r
    out = np.zeros((len(d), 3, 3))
    if nuclear is not None:
        f[3:] += nuclear.core_j.reshape(-1, mol.nao, mol.nao)
        s1 = nuclear.s1.reshape(-1, mol.nao, mol.nao)
        # Explicit derivatives of <mu|r_i|nu> and J[D_i].  The latter
        # comes from differentiating both density factors in 1/2 D:J[D].
        ip = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
        for a, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
            dr = -2*np.einsum('ixmn,jmn->xij', ip[:, :, :, lo:hi], d[:3, :, lo:hi])
            out[3+3*a:6+3*a] += dr+dr.swapaxes(1, 2)
        for i in range(3):
            j1 = _j_deriv(mol, d[i]).reshape(-1, mol.nao, mol.nao)
            out[3:, i] += np.einsum('amn,jmn->aj', j1, d[:3])

    def term(h, multiplier, b, c):
        return (np.einsum('amn,bmi,cni->abc', h, b, c, optimize=True)
                - np.einsum('aij,bmi,cmj->abc', multiplier, b, s @ c, optimize=True))

    for spin, (o, dc, de) in enumerate(orbitals):
        v = dc[:3]
        # Cyclic placements of the perturbed Fock matrix or multiplier.
        value = term(f, de, v, v)
        cross = term(f[:3], de[:3], dc, v).transpose(1, 0, 2)
        if nuclear is not None:
            # -Tr eps C_F^T S_R C_F and -Tr eps_F C^T S_R C_F.
            value[3:] -= np.einsum('i,amn,bmi,cni->abc', nuclear.energies[spin],
                                    s1, v, v, optimize=True)
            cross[3:] -= np.einsum('bij,ami,cmj->abc', de[:3], s1 @ o, v, optimize=True)
        out += 2*fac*(value + cross + cross.swapaxes(1, 2))
    return out, -np.einsum('imn,jmn->ij', r, d[:3])


def _rotation(xyz, alpha, derivative):
    """Compare the grid derivative with rigid rotation of the two field indices."""
    omega = np.cross(np.eye(3)[:, None], np.eye(3)[None]).transpose(0, 2, 1)
    shift = (omega @ (xyz-xyz.mean(axis=0)).T).transpose(0, 2, 1)
    residual = np.einsum('kax,axij->kij', shift, derivative)-(omega @ alpha-alpha @ omega)
    error = float(abs(residual).max())
    span = float(np.ptp(np.linalg.eigvalsh(alpha)))
    # For any unit rotation generator the norm of [omega, alpha] is
    # at most the full eigenvalue span of alpha. Exceeding even this
    # scale in the *defect* flags severe orientation sensitivity.
    if error > span + 1.e-5*max(1., abs(alpha).max()):
        warnings.warn(f'Skala angular-grid sensitivity: rigid rotation defect {error:.4g} '
                      f'exceeds the polarizability span {span:.4g} a.u. Check the '
                      'grid dependence before interpreting Raman activities.',
                      RuntimeWarning, stacklevel=4)
    return error, span


def _calculate(mf, dm, nuclear, tol, max_cycle):
    mol = mf.mol
    if any(np.any(g <= 1.e-7) for g in _orbitals(mf, np)[2]):
        raise ValueError('Skala third derivatives need a positive occupied-virtual gap above 1.e-7 Eh')
    r = mol.intor_symmetric('int1e_r', comp=3)
    field = static_response(mf, r, np, tol, max_cycle)
    orbitals = _first(field, r, nuclear)
    e3, alpha = _lagrangian(mf, r, orbitals, field['occ_fac'], nuclear)
    e3 += _xc(mf, dm, orbitals, nuclear is not None)
    if not np.isfinite(e3).all() or not np.isfinite(alpha).all():
        raise FloatingPointError('non-finite Skala response')
    # Report unsymmetrized residuals, including mixed field permutations.
    orders = [-e3[:3].transpose(order) for order in permutations(range(3))]
    beta = sum(orders)/6
    result = dict(polarizability=.5*(alpha+alpha.T), hyperpolarizability=beta,
                  field_residual=field['residual'], alpha_skew=float(abs(alpha-alpha.T).max()),
                  beta_skew=float(max(abs(b-orders[0]).max() for b in orders)))
    if (result['alpha_skew'] > 1.e-5 or
            result['beta_skew'] > 1.e-5*max(1., abs(beta).max())):
        raise RuntimeError('inconsistent Skala field derivative permutations')
    if nuclear is not None:
        raw = -e3[3:].reshape(mol.natm, 3, 3, 3)
        da = .5*(raw+raw.swapaxes(-2, -1))
        rotation, span = _rotation(mol.atom_coords(), result['polarizability'], da)
        result.update(derivative=da, nuclear_residual=nuclear.residual,
                      derivative_skew=float(abs(raw-raw.swapaxes(-2, -1)).max()),
                      translation_residual=float(abs(raw.sum(0)).max()),
                      rotation_residual=rotation, polarizability_span=span)
        if max(result['translation_residual'], result['derivative_skew']) > 1.e-5*max(1., abs(da).max()):
            raise RuntimeError('inconsistent Skala polarizability derivative symmetry or translation')
    return result


def cubic(mf, tol, max_cycle, *, moving, hessian=False):
    """Static cubic tensors with optional analytic force constants in the same solve."""
    driver = Hessian(mf, tol=tol, max_cycle=max_cycle)
    dm = driver._check()
    with _origin(mf.mol):
        nuclear = None
        if moving:
            if mf.mol.natm < 2:
                raise ValueError('Raman response requires at least two atoms')
            if hessian:
                _, nuclear = driver._kernel()
            else:
                mixed = explicit_xc(mf, dm)[2]
                nuclear = _solve_nuclear(mf, dm, mixed, tol, max_cycle)
        result = _calculate(mf, dm, nuclear, tol, max_cycle)
    if hessian:
        result.update(hessian=driver.de, dipole_derivative=driver.dipole_derivative)
    return result


def raman(mf, hessian, mass, laser_nm, temperature, tol, max_cycle):
    """Project d(alpha)/dR onto the same mass-normalized modes used for IR."""
    from .vibrations import _positive

    if laser_nm is not None:
        laser = 1.e7/_positive(laser_nm, 'laser_nm')
        kt = nist.BOLTZMANN*_positive(temperature, 'temperature')/(nist.PLANCK*nist.LIGHT_SPEED_SI*100)
    if hessian is not None:
        freq, modes, h, skew = _modes(mf.mol, hessian, mass)
    result = cubic(mf, tol, max_cycle, moving=True, hessian=hessian is None)
    if hessian is None:
        freq, modes, h, skew = _modes(mf.mol, result['hessian'], mass)
    tensor = nist.BOHR**2*np.einsum('max,axij->mij', modes, result['derivative'])
    mean = np.trace(tensor, axis1=-2, axis2=-1)/3
    traceless = tensor - mean[:, None, None]*np.eye(3)
    gamma2 = 1.5*np.einsum('mij,mij->m', traceless, traceless)
    denom = 45*mean**2 + 4*gamma2
    depol = np.divide(3*gamma2, denom, out=np.zeros_like(freq), where=denom > 0)
    result.update(frequency=freq, modes=modes, tensor=tensor, hessian=h, hessian_asymmetry=skew,
                  activity=45*mean**2 + 7*gamma2, depolarization=depol)
    if laser_nm is not None:
        active = (freq > 0) & (freq < laser)
        w = freq[active]
        stokes = np.zeros_like(freq)
        stokes[active] = result['activity'][active]*(1-w/laser)**4/(w*(-np.expm1(-w/kt)))
        result['stokes'] = stokes
    return result
