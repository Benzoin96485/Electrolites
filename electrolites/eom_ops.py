"""One-photon strengths from two ordered, real EOM-EE transition densities.

See docs/M3_EOM_OPS.md for signs, units, model and independent checks.
"""
import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from . import ops
from ._population import array_module, host, real_array
from .ecd import AU2CGS_R


def _trace(dm, overlap, xp, name):
    values = xp.einsum('npq,qp->n', dm, overlap)
    norms = xp.linalg.norm(dm.reshape(len(dm), -1), axis=1)
    # Spin-forbidden transitions can cancel down to rounding noise
    # after summing the two individually finite spin blocks.
    if bool(xp.any(abs(values) > 1.e-8*norms+1.e-12)):
        raise ValueError(f'{name} must have zero transition charge')


def _tensor(moment, weight):
    n = len(weight)
    p = moment[:n, :, None]*moment[n:, None, :]
    return weight[:, None, None]*(p+p.swapaxes(1, 2))


def from_ao(mol, energy, dm_0k, dm_k0, *, origin='mass', multipoles=True,
            semiclassical=False, angular_points=110):
    """Analyze spin-summed transition density matrices in the original AO basis.

    Use one positive energy (Hartree) per biorthonormal EE pair and two real
    arrays [root,p,q] in the PySCF order D[p,q] = <bra|q† p|ket>.
    For both directions a one-body operator contracts as Tr(O D).
    Do not transpose dm_k0 before calling. NumPy or CuPy input determines
    the contraction backend. The result contains host arrays.
    """
    if (mol.cart or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or hasattr(mol, 'lattice_vectors')):
        raise NotImplementedError('requires spherical all-electron molecular orbitals')
    point = ops._origin(mol, origin, multipoles, semiclassical, angular_points)
    e = real_array(np, host(energy), 'energy')
    if e.ndim != 1 or not e.size or np.any(e <= 0.):
        raise ValueError('positive EE excitation energies required')
    n = len(e)
    xp = array_module(dm_0k)
    overlap = xp.asarray(mol.intor_symmetric('int1e_ovlp'))

    def ordered(dm, name):
        d = real_array(xp, dm, name)
        if d.shape != (n, mol.nao, mol.nao):
            raise ValueError(f'{name} requires one square AO matrix per EE root')
        _trace(d, overlap, xp, name)
        return d

    # Use the 0k orientation on both sides, including the odd operators.
    forward = ordered(dm_0k, 'dm_0k').swapaxes(1, 2)
    reverse = ordered(dm_k0, 'dm_k0')
    pair = xp.concatenate((forward, reverse)).reshape(2*n, -1)

    def contract(integrals, odd):
        return host(pair @ xp.asarray(integrals.reshape(len(integrals), -1)).T)

    d, v, tensors = ops._moments(mol, point, contract, multipoles)
    length = _tensor(d, e)
    velocity = _tensor(v, 1./e)
    result = dict(energy=e, energy_ev=e*HARTREE2EV, origin=point,
                  backend='cpu' if xp is np else 'gpu', dipole=d, velocity=v,
                  f_length_tensor=length, f_velocity_tensor=velocity,
                  f_length=length.trace(axis1=1, axis2=2)/3,
                  f_velocity=velocity.trace(axis1=1, axis2=2)/3)
    if multipoles:
        ops._expansion(result, *tensors, paired=True)
    if semiclassical:
        f, df = ops._plane_wave(mol, e, forward.__getitem__, angular_points, xp,
                                 circular=True, dual=reverse.__getitem__)
        rot = 3*df/(4*ALPHA*e)
        result.update(f_semiclassical=f, df_semiclassical=df, R_semiclassical=rot,
                      R_semiclassical_cgs=rot*AU2CGS_R, angular_points=int(angular_points))

    # Report the raw k0 moments in their original order. Odd operators
    # change sign under transposition of the real AO matrix.
    for key in ('dipole', 'velocity', 'angular_momentum', 'quadrupole_length', 'quadrupole_velocity'):
        if key in result:
            m = result.pop(key)
            result[key+'_0k'] = m[:n]
            result[key+'_k0'] = m[n:] if key in ('dipole', 'quadrupole_length') else -m[n:]
    if not all(np.isfinite(x).all() for x in result.values() if isinstance(x, np.ndarray)):
        raise RuntimeError('nonfinite EOM transition moments or strengths')
    return result


def analyze(cc, properties, *, origin='mass', multipoles=True, semiclassical=False,
            angular_points=110, gpu=None):
    """Analyze paired restricted singlet or spin-conserving unrestricted EE roots.

    Pass the properties dictionary from a solve with with_density=True.
    The active MO masks and the two orientations of the transition are
    kept distinct. By default use the backend of the CC singles amplitudes.
    """
    if not all(k in properties for k in ('e', 'dm_0k', 'dm_k0')):
        raise ValueError('compute EE properties with with_density=True')
    if not cc.converged or not np.all(host(properties.get('converged', True))):
        raise RuntimeError('converge CC and both EE directions before analysis')
    if gpu is not None and not isinstance(gpu, (bool, np.bool_)):
        raise ValueError('gpu must be a boolean or None')
    if gpu is None:
        t1 = cc.t1[0] if isinstance(cc.t1, (tuple, list)) else cc.t1
        gpu = array_module(t1) is not np
    if gpu:
        import cupy as xp
    else:
        xp = np

    def real(data, name):
        return real_array(xp, host(data) if xp is np else data, name)

    coeff, masks = cc.mo_coeff, cc.get_frozen_mask()
    if getattr(coeff, 'ndim', None) == 2:
        coeff, masks = (coeff, coeff), (masks, masks)
    if len(coeff) != 2 or len(masks) != 2:
        raise ValueError('expected alpha and beta orbital coefficients and masks')
    mo = [real(c, 'MO coefficients')[:, xp.asarray(host(mask))] for c, mask in zip(coeff, masks)]
    energy = host(properties['e'])

    def ao(key):
        blocks = properties[key]
        if len(blocks) != 2:
            raise ValueError(f'{key} requires two spin blocks')
        total = 0.
        for c, block in zip(mo, blocks):
            dm = real(block, key)
            if dm.shape != (energy.size, c.shape[1], c.shape[1]):
                raise ValueError(f'{key} does not match the active MO dimensions')
            total = total + c @ dm @ c.T
        return total

    return from_ao(cc.mol, energy, ao('dm_0k'), ao('dm_k0'), origin=origin,
                   multipoles=multipoles, semiclassical=semiclassical, angular_points=angular_points)
