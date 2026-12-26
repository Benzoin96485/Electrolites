"""Finite electric fields and molecular SCF multipole response (A13, I11, I12).

All quantities are in atomic units. Quadrupoles use XX, YY, ZZ, XY, XZ, YZ.
See docs/M3_MULTIPOLE_RESPONSE.md for the field and tensor conventions.
"""
from numbers import Integral, Real

import numpy as np
from pyscf import lib

from ._polar_response import static_response, susceptibility
from ._population import array_module, host, real_array, spin_dm

__all__ = ['with_field', 'moments', 'polarizability', 'hyperpolarizability']

_I = [0, 1, 2, 0, 0, 1]
_J = [0, 1, 2, 1, 2, 2]
# Project a packed Cartesian quadrupole onto its traceless part.
_PROJECT = np.eye(6)
_PROJECT[:3, :3] -= 1./3


def _vector(value, size, name):
    if value is None:
        return np.zeros(size)
    a = real_array(np, host(value), name)
    if a.shape != (size,):
        raise ValueError(f'{name} must have {size} components')
    return a.copy()


def _origin(mf, origin):
    if origin is None and isinstance(mf, _Field):
        return mf.field_origin.copy()
    return _vector(origin, 3, 'origin')


def _check(mf):
    mol = mf.mol
    if (hasattr(mol, 'lattice_vectors') or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'with_solvent', None) is not None
            or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'electric_field', None) is not None):
        raise NotImplementedError('requires all-electron molecular HF/KS in vacuum')


def _operators(mol, origin):
    with mol.with_common_orig(origin):
        r = mol.intor_symmetric('int1e_r', comp=3)
        rr = mol.intor_symmetric('int1e_rr', comp=9)
    return np.concatenate((r, rr[[0, 4, 8, 1, 2, 5]]))


def _nuclear(mol, origin):
    x = mol.atom_coords()-origin
    return mol.atom_charges() @ np.hstack((x, x[:, _I]*x[:, _J]))


class _Field:
    """SCF mixin for a fixed external potential, including the nuclear term."""
    _keys = {'field_origin', 'field_components'}

    def get_hcore(self, mol=None):
        if mol is None:
            mol = self.mol
        h = super().get_hcore(mol)
        xp = array_module(h)
        ops = xp.asarray(_operators(mol, self.field_origin))
        return h + xp.einsum('a,aij->ij', xp.asarray(self.field_components), ops)

    def energy_nuc(self):
        return super().energy_nuc() - float(self.field_components @ _nuclear(
            self.mol, self.field_origin))

    def nuc_grad_method(self, *args, **kwargs):
        raise NotImplementedError('nuclear derivatives of the external field are unavailable')

    Gradients = Hessian = nuc_grad_method

    def _convert(self, backend):
        bare = lib.view(self, lib.drop_class(type(self), _Field))
        del bare.field_origin, bare.field_components
        converted = getattr(bare, backend)()
        return _attach(converted, self.field_origin, self.field_components)

    def to_gpu(self):
        return self._convert('to_gpu')

    def to_cpu(self):
        return self._convert('to_cpu')


def _attach(mf, origin, components):
    obj = lib.set_class(mf.copy(), (_Field, type(mf)))
    obj.field_origin = origin.copy()
    obj.field_components = components.copy()
    return obj


def with_field(mf, qfield=None, *, efield=None, origin=None):
    """Return an independent SCF driver for an applied electric potential.

    Use the backend of mf. The one-electron perturbation is E.r + q.R,
    with r in bohr relative to origin (default zero) and R = (xx, yy, zz,
    xy, xz, yz). Each monomial occurs once. The nuclear term has opposite
    sign. Call kernel() on the result before using energies or moments.
    """
    _check(mf)
    if isinstance(mf, _Field):
        raise ValueError('apply the field once to the original reference')
    field = np.concatenate((_vector(efield, 3, 'efield'), _vector(qfield, 6, 'qfield')))
    obj = _attach(mf, _origin(mf, origin), field)
    obj.converged = False
    obj.mo_energy = obj.mo_coeff = obj.mo_occ = obj.e_tot = None
    obj.scf_summary = {}
    obj.chkfile = None
    return obj


def moments(mf, *, origin=None, dm=None):
    """Total dipole and raw and traceless quadrupoles at the selected origin."""
    _check(mf)
    origin = _origin(mf, origin)
    xp, pair = spin_dm(mf, dm)
    ops = xp.asarray(_operators(mf.mol, origin))
    electronic = host(xp.einsum('xij,ji->x', ops, pair.sum(axis=0)))
    m = _nuclear(mf.mol, origin)-electronic
    return dict(dipole=m[:3], quadrupole=m[3:], traceless_quadrupole=1.5*_PROJECT@m[3:],
                origin=origin, backend='cpu' if xp is np else 'gpu')


def _reference(mf, tol, max_cycle):
    _check(mf)
    if not mf.converged:
        raise ValueError('converge the SCF reference first')
    if (not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1):
        raise ValueError('use a positive tolerance and iteration count')
    if hasattr(mf, 'xc') and mf.do_nlc():
        raise NotImplementedError('nonlocal XC response')
    xp = array_module(mf.mo_coeff)
    c = real_array(xp, mf.mo_coeff, 'orbitals')
    occ = host(mf.mo_occ)
    if (occ.ndim not in (1, 2) or (occ.ndim == 2 and len(occ) != 2)
            or c.shape != (*occ.shape[:-1], mf.mol.nao, occ.shape[-1])
            or not np.isin(occ, (0, 2 if occ.ndim == 1 else 1)).all()
            or occ.sum() != mf.mol.nelectron):
        raise NotImplementedError('requires integer RHF/RKS or UHF/UKS occupations')
    return xp


def polarizability(mf, freq=0., *, origin=None, velocity=None, tol=1e-10, max_cycle=80):
    """Return Cartesian dipole and quadrupole response tensors on the host.

    freq is real or purely imaginary in atomic units, e.g. 0.08 or 0.08j.
    By default also compute the ORCA momentum response for static fields.
    The first tensor index labels the measured moment, the second the field.
    The origin is a fixed point in bohr, by default the applied field origin
    or coordinate zero. Use frequencies away from response poles.
    """
    xp = _reference(mf, tol, max_cycle)
    if (not isinstance(freq, (int, float, complex, np.number)) or isinstance(freq, bool)
            or not np.isfinite(freq) or (freq.real and freq.imag)):
        raise ValueError('expected a real or purely imaginary frequency')
    if velocity is None:
        velocity = freq == 0
    if not isinstance(velocity, (bool, np.bool_)) or (velocity and freq):
        raise ValueError('velocity is a boolean option for static response only')
    origin = _origin(mf, origin)
    ops = xp.asarray(_operators(mf.mol, origin))
    a, residual = susceptibility(mf, ops, xp, tol, max_cycle, freq)
    a = host(a)
    dq, qq = a[:3, 3:], a[3:, 3:]
    result = dict(origin=origin, frequency=freq, backend='cpu' if xp is np else 'gpu',
                  dipole_dipole=a[:3, :3], dipole_quadrupole=dq,
                  quadrupole_dipole=a[3:, :3], quadrupole_quadrupole=qq,
                  traceless_dipole_quadrupole=1.5*dq@_PROJECT,
                  traceless_quadrupole_quadrupole=.75*_PROJECT@qq@_PROJECT,
                  residual=residual, reciprocity_error=float(abs(a-a.T).max()))
    if velocity:
        p = xp.asarray(mf.mol.intor('int1e_ipovlp', comp=3))
        v, residual = susceptibility(mf, p, xp, tol, max_cycle, velocity=True)
        result.update(velocity=host(v), velocity_residual=residual)
    return result


def _kxc_term(mf, response, kind, xp, block_size):
    """Contract k_xc with all triples of the given densities, retaining spin, gradient and tau."""
    from . import _td_grid

    dm = xp.asarray(mf.make_rdm1())
    if response['restricted']:
        dm = dm[None]
    n = len(response['dms'][0])
    result = xp.zeros((n, n, n))
    for coords, w, _, _ in _td_grid._blocks(mf, xp, block_size, False):
        ao = _td_grid._ao(mf, coords, int(kind != 'LDA'), xp)

        def rho(d):
            return _td_grid._density(ao, d, kind, xp)

        ground = xp.stack([rho(d) for d in dm])
        if kind == 'LDA':
            ground = ground[:, 0]
        if response['restricted']:
            ground = ground[0]
        k = mf._numint.eval_xc_eff(mf.xc, ground, deriv=3, xctype=kind, spin=len(dm)-1)[3]
        # Some correlation functionals (r2SCAN) overflow at vanishing density.
        total = ground.reshape(len(dm), -1, len(w))[:, 0].sum(axis=0)
        k = xp.where(xp.isfinite(k) | (total > 1e-12), k, 0.)
        # Use a combined spin/component index and contract one axis at a
        # time to bound intermediates on the grid, especially for UKS MGGA.
        first = xp.stack([xp.stack([rho(d) for d in spin]) for spin in response['dms']])
        first = first.swapaxes(0, 1).reshape(n, -1, len(w))
        k = k.reshape((first.shape[1],)*3+(len(w),))
        k1 = xp.einsum('abcg,xag->xbcg', k, first)
        k2 = xp.einsum('xbcg,ybg->xycg', k1, first)
        result += xp.einsum('xycg,zcg->xyz', k2, first*w)
    return result


def hyperpolarizability(mf, *, origin=None, tol=1e-10, max_cycle=80, block_size=4096):
    """Static electric beta[i,j,k] = d alpha[i,j] / d E[k] in atomic units.

    Uses first-order orbitals and the 2n+1 rule. For KS the functional must
    supply third derivatives in the density, gradient and (for MGGA) tau.
    """
    xp = _reference(mf, tol, max_cycle)
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    if kind != 'HF':
        from pyscf.dft import libxc
        if (kind not in ('LDA', 'GGA', 'MGGA') or
                (kind == 'MGGA' and libxc.needs_laplacian(mf.xc))):
            raise NotImplementedError('requires density, gradient and tau only')
        mf._numint.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    with mf.mol.with_common_orig(_origin(mf, origin)):
        r = xp.asarray(mf.mol.intor_symmetric('int1e_r', comp=3))
    response = static_response(mf, r, xp, tol, max_cycle)
    v1 = response['v1']
    e3 = xp.zeros((3, 3, 3))
    for u, o, v, f in zip(response['us'], response['co'], response['cv'], v1):
        h = r + f
        e3 += xp.einsum('xab,yai,zbi->xyz', v.T @ h @ v, u, u)
        e3 -= xp.einsum('xai,yaj,zij->xyz', u, u, o.T @ h @ o)
    e3 *= response['occ_fac']
    e3 = (e3 + e3.transpose(1, 2, 0) + e3.transpose(2, 0, 1)
          + e3.transpose(0, 2, 1) + e3.transpose(1, 0, 2) + e3.transpose(2, 1, 0))
    if hasattr(mf, '_adft_kxc'):
        e3 += mf._adft_kxc(response['dms'])
    elif kind != 'HF':
        e3 += _kxc_term(mf, response, kind, xp, block_size)
    if not bool(xp.isfinite(e3).all()):
        raise RuntimeError('nonfinite first hyperpolarizability')
    return host(-e3)
