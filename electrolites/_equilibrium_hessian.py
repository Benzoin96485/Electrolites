"""Common checks, stencils and SCF interface for equilibrium medium Hessians."""
from numbers import Integral, Real
import warnings

import numpy as np
from pyscf import gto, lib

from ._population import host


def orbitals(source):
    c, w, e = map(host, (source.mo_coeff, source.mo_occ, source.mo_energy))
    if c.dtype.kind == 'c' or not np.isfinite(c).all() or not np.isfinite(e).all():
        raise ValueError('finite real orbitals and energies are required')
    if w.ndim == 1:
        w, e = w[None]*.5, e[None]
    if not np.isin(w, [0., 1.]).all():
        raise NotImplementedError('integer occupations are required for equilibrium response')
    for occ, eps in zip(w, e):
        if np.any(occ) and np.any(occ == 0) and eps[occ == 0].min()-eps[occ > 0].max() < 1.e-7:
            raise ValueError('a positive occupied-virtual gap is required')
    return c, e


def canonical(mf, c, e):
    # The solvent alone cannot detect stale orbital energies, occupied
    # rotations, or a different electronic model with the same density.
    overlap = mf.mol.intor_symmetric('int1e_ovlp')
    fock = host(mf.get_fock())
    if c.ndim == 2:
        c, fock = c[None], fock[None]
    if fock.shape != (len(c), mf.mol.nao, mf.mol.nao):
        raise NotImplementedError('equilibrium response requires full AO Fock matrices')
    ct = c.swapaxes(1, 2)
    norm = abs(ct @ overlap @ c-np.eye(c.shape[-1])).max()
    residual = abs(ct @ fock @ c-np.stack([np.diag(a) for a in e])).max()
    tol = min(1.e-4, max(1.e-6, 10.*(mf.conv_tol_grad or np.sqrt(mf.conv_tol))))
    if not np.isfinite(norm+residual) or norm > 1.e-7 or residual > tol:
        raise ValueError('stale or noncanonical orbitals, reconverge the SCF')


def _gradient(mf):
    method = mf.nuc_grad_method()
    if hasattr(mf, 'xc'):
        method.grid_response = True
    if hasattr(method, 'auxbasis_response'):
        method.auxbasis_response = True
    return host(method.kernel())


def _geometry(mol, index, delta):
    x = mol.atom_coords()
    x.flat[index] += delta
    return mol.set_geom_(x, unit='Bohr', symmetry=False, inplace=False)


def bare(mf):
    """Unwrap the continuum and pressure models without changing the orbitals."""
    s, p = getattr(mf, 'with_solvent', None), getattr(mf, 'with_pressure', None)
    out = mf.undo_pressure() if p is not None else mf
    return out.undo_solvent() if s is not None else out


def displace(mf, mol):
    """Fresh SCF on a displaced geometry, seeded with the reference density."""
    from . import moist
    solvent, load = getattr(mf, 'with_solvent', None), getattr(mf, 'with_pressure', None)
    other = bare(mf)
    for key in ('with_df', 'grids', 'nlcgrids', 'cphf_grids', '_numint'):
        value = getattr(other, key, None)
        if value is not None:
            setattr(other, key, lib.view(value, type(value)))
    other.chkfile = other.diis_file = None
    other.reset(mol)
    if solvent is not None:
        other = moist.attach(other, **solvent.settings())
    if load is not None:
        other = mf._moved(other)
    other.conv_tol = min(mf.conv_tol, 1.e-12)
    other.conv_tol_grad = min(mf.conv_tol_grad or np.sqrt(mf.conv_tol), 1.e-9)
    other.kernel(dm0=mf.make_rdm1())
    if not other.converged or not np.isfinite(float(other.e_tot)):
        raise RuntimeError('displaced SCF failed to converge')
    return other


def _overlap(mf, other):
    """Smallest singular value between corresponding occupied subspaces."""
    overlap = gto.intor_cross('int1e_ovlp', mf.mol, other.mol)
    best = 1.

    def occupied(obj):
        c, w = host(obj.mo_coeff), host(obj.mo_occ)
        if w.ndim == 1:
            c, w = c[None], w[None]
        return [cs[:, ws > 0] for cs, ws in zip(c, w)]

    for c, d in zip(occupied(mf), occupied(other)):
        if d.shape != c.shape:
            raise RuntimeError('occupation changed on the displacement stencil')
        if c.shape[1]:
            sv = np.linalg.svd(c.T @ overlap @ d, compute_uv=False)
            best = min(best, float(sv.min()))
    if best < .9:
        raise RuntimeError('occupied space changed on the displacement stencil')
    return best


def _differentiate(mol, value, step, order):
    rows = []
    for index in range(3*mol.natm):
        def sample(multiplier):
            return value(_geometry(mol, index, multiplier*step), index, multiplier)
        x = sample(1)-sample(-1)
        if order == 4:
            x = (8.*x-sample(2)+sample(-2))/6.
        rows.append(x/(2.*step))
    return np.stack(rows)


def _dipole(mf):
    mol = mf.mol
    dm = host(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    return mol.atom_charges() @ mol.atom_coords()-np.einsum('xij,ij->x', mol.intor('int1e_r'), dm)


def _residuals(mol, h, gradient, apt):
    # At a nonstationary structure H(omega x R) = omega x grad for a
    # rotationally invariant energy. Finite angular grids can break this.
    n = mol.natm
    x = mol.atom_coords()
    x -= x.mean(axis=0)
    rotation = np.cross(np.eye(3)[:, None], x)
    expected = np.cross(np.eye(3)[:, None], gradient)
    rigid = rotation.reshape(3, -1) @ h.T-expected.reshape(3, -1)
    return dict(asymmetry=float(abs(h-h.T).max()),
                translation=float(abs(h.reshape(3*n, n, 3).sum(axis=1)).max()),
                rotation=float(abs(rigid).max()),
                dipole_translation=float(abs(apt.sum(axis=0)-mol.charge*np.eye(3)).max()))


def validate(method, step, order, strict_surface, response_tol, max_cycle, level_shift):
    if method not in ('response', 'gradient'):
        raise ValueError("method must be 'response' or 'gradient'")
    if (order not in (2, 4) or not isinstance(step, Real) or isinstance(step, bool)
            or not np.isfinite(step) or step <= 0.):
        raise ValueError('use order 2 or 4 and a finite positive step in bohr')
    if not isinstance(strict_surface, (bool, np.bool_)):
        raise ValueError('strict_surface must be boolean')
    if method == 'response':
        if (not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1
                or not isinstance(response_tol, Real) or isinstance(response_tol, bool)
                or not isinstance(level_shift, Real) or isinstance(level_shift, bool)
                or not np.isfinite([response_tol, level_shift]).all()
                or response_tol <= 0 or level_shift < 0):
            raise ValueError('invalid response tolerance, shift or iteration limit')


def finish(mf, result, h, apt, label):
    n = mf.mol.natm
    if not all(np.isfinite(x).all() for x in (h, apt, result['gradient'], result['dipole'])):
        raise FloatingPointError(f'nonfinite {label} Hessian or response')
    result.update(_residuals(mf.mol, h, result['gradient'], apt))
    if result['asymmetry'] > max(1.e-7, 1.e-4*abs(h).max()):
        warnings.warn(f'large {label} Hessian asymmetry, check convergence, surface and step',
                      RuntimeWarning, stacklevel=3)
    result.update(hessian=((h+h.T)*.5).reshape(n, 3, n, 3).transpose(0, 2, 1, 3),
                  dipole_derivative=apt)
    return result


class EquilibriumHessian(lib.StreamObject):
    """PySCF interface to the all-analytic subset. Both backends return NumPy arrays."""

    def __init__(self, mf):
        self.require(mf)
        self.base, self.mol = mf, mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.max_memory, self.max_cycle = mf.max_memory, 80
        self.response_tol, self.level_shift = 1.e-9, 0.
        self.de = self.atmlst = self.dipole_derivative = self.response_residual = None
        self._keys = set(vars(self))

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        """All or selected atom blocks of the full equilibrium response, Eh/bohr²."""
        self.de = self.dipole_derivative = self.response_residual = None
        mf = self.base
        self.require(mf)
        if mf.mol is not self.mol:
            raise ValueError('construct a new Hessian after changing the molecule')
        for block, ref in zip((mo_energy, mo_coeff, mo_occ), (mf.mo_energy, mf.mo_coeff, mf.mo_occ)):
            if block is not None and block is not ref and not np.array_equal(host(block), host(ref)):
                raise ValueError('the Hessian requires the converged SCF orbitals')
        if atmlst is None:
            atmlst = self.atmlst
        if atmlst is not None:
            index = np.asarray(atmlst)
            if (index.ndim != 1 or index.dtype.kind not in 'iu' or not index.size
                    or len(index) != len(np.unique(index))
                    or index.min() < 0 or index.max() >= self.mol.natm):
                raise ValueError('atmlst must contain distinct atom indices')
        reference = mf.copy()
        reference.max_memory = self.max_memory
        result = self.analyze(reference, response_tol=self.response_tol, max_cycle=self.max_cycle,
                              level_shift=self.level_shift)
        h, apt = result['hessian'], result['dipole_derivative']
        if atmlst is not None:
            h, apt = h[np.ix_(index, index)], apt[index]
        self.de, self.dipole_derivative = h, apt
        self.response_residual = result['response_residual']
        return self.de

    hess = kernel
