"""Equilibrium DRACO Hessians and relaxed-solute IR modes; see docs/M6_DRACO_HESSIAN.md."""
from numbers import Integral, Real
import warnings

import numpy as np
from pyscf import gto, lib

from . import _draco_integrals, _draco_response, _draco_surface, _eeq, draco, moist
from ._population import host

__all__ = ['Hessian', 'analyze', 'kernel', 'vibrational']


def _reference(source, method):
    """Check the SCF and rebuild a private solvent at precisely this geometry."""
    s = getattr(source, 'with_solvent', None)
    if not isinstance(s, moist._Continuum) or type(s.radii) not in (draco.Draco, draco.ExternalDraco):
        raise NotImplementedError('use DRACO radii with moist.attach or draco.attach')
    if (s.frozen or s.method not in ('C-PCM', 'COSMO')
            or s.surface_discretization_method not in ('ISWIG', 'DROP')
            or s.nonelectrostatic is not None and type(s.nonelectrostatic) is not draco._CDS):
        raise NotImplementedError('equilibrium C-PCM or COSMO, optionally with SMD CDS, required')
    if method == 'response':
        if s.surface_discretization_method != 'ISWIG':
            raise NotImplementedError("analytic DRACO requires iSwiG spheres, use method='gradient'")
        if type(s.radii) is not draco.Draco or s.radii.charges is not _eeq.charges:
            raise NotImplementedError("analytic radii require native EEQ, use method='gradient'")
    if any(cls.__name__ in ('ROHF', 'ROKS') for cls in type(source).__mro__):
        raise NotImplementedError('use RHF, UHF, RKS or UKS for a DRACO Hessian')
    if (source.do_disp() or getattr(source, 'with_x2c', None) is not None
            or getattr(source, 'with_pressure', None) is not None
            or getattr(source, 'mm_mol', None) is not None):
        raise NotImplementedError('no dispersion correction, X2C, pressure or MM in a DRACO Hessian')
    if 'get_hcore' in vars(source) or hasattr(source, 'field_components'):
        raise NotImplementedError('unperturbed molecular core Hamiltonian required')
    if hasattr(source, 'xc') and (source.do_nlc() or source.small_rho_cutoff > 1.e-20):
        raise NotImplementedError('DRACO Hessians exclude NLC and require small_rho_cutoff=0')
    if not source.converged or s.mol is not source.mol or s.model is None:
        raise ValueError('converge the DRACO SCF before computing its Hessian')
    c, w, e = map(host, (source.mo_coeff, source.mo_occ, source.mo_energy))
    if c.dtype.kind == 'c' or not np.isfinite(c).all() or not np.isfinite(e).all():
        raise ValueError('finite real orbitals and energies are required')
    if w.ndim == 1:
        w, e = w[None]*.5, e[None]
    if not np.isin(w, [0., 1.]).all():
        raise NotImplementedError('integer occupations are required for DRACO response')
    for occ, eps in zip(w, e):
        if np.any(occ) and np.any(occ == 0) and eps[occ == 0].min()-eps[occ > 0].max() < 1.e-7:
            raise ValueError('a positive occupied-virtual gap is required')
    mf = source.copy()
    mf.scf_summary = dict(source.scf_summary)
    new = mf.with_solvent = type(s)(mf.mol, **s.settings())
    energy = new.kernel(mf.make_rdm1())[0]
    previous = mf.scf_summary.get('e_solvent', s.e)
    if (previous is None or not np.isfinite([float(previous), float(energy)]).all()
            or abs(float(previous)-float(energy)) > max(1.e-10, min(1.e-7, 10.*mf.conv_tol))
            or any(not np.array_equal(s._host[k], new._host[k]) for k in
                   ('atom_coords', 'R_J', 'grid_coords', 'charge_exp', 'switch_fun'))
            or s.model.f != new.model.f or not np.array_equal(s._exponent, new._exponent)):
        raise ValueError('stale DRACO settings or geometry, reset and converge the SCF again')
    # The solvent alone cannot detect stale orbital energies, occupied
    # rotations, or a different electronic model with the same density.
    overlap = mf.mol.intor_symmetric('int1e_ovlp')
    fock = host(mf.get_fock())
    if c.ndim == 2:
        c, fock = c[None], fock[None]
    if fock.shape != (len(c), mf.mol.nao, mf.mol.nao):
        raise NotImplementedError('DRACO response requires full AO Fock matrices')
    ct = c.swapaxes(1, 2)
    norm = abs(ct @ overlap @ c-np.eye(c.shape[-1])).max()
    residual = abs(ct @ fock @ c-np.stack([np.diag(a) for a in e])).max()
    tol = min(1.e-4, max(1.e-6, 10.*(mf.conv_tol_grad or np.sqrt(mf.conv_tol))))
    if not np.isfinite(norm+residual) or norm > 1.e-7 or residual > tol:
        raise ValueError('stale or noncanonical DRACO orbitals, reconverge the SCF')
    return mf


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


def _displace(mf, mol):
    """Isolate all state reset by an SCF calculation, including its checkpoint."""
    other = mf.undo_solvent()
    for key in ('with_df', 'grids', 'nlcgrids', 'cphf_grids', '_numint'):
        value = getattr(other, key, None)
        if value is not None:
            setattr(other, key, lib.view(value, type(value)))
    other.chkfile = other.diis_file = None
    other.reset(mol)
    other = moist.attach(other, **mf.with_solvent.settings())
    # Avoid amplifying loose SCF defaults by 1/step. Preserve any
    # tighter criteria chosen for the reference.
    other.conv_tol = min(mf.conv_tol, 1.e-12)
    other.conv_tol_grad = min(mf.conv_tol_grad or np.sqrt(mf.conv_tol), 1.e-9)
    other.kernel(dm0=mf.make_rdm1())
    if not other.converged or not np.isfinite(float(other.e_tot)):
        raise RuntimeError('displaced DRACO SCF failed to converge')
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
            raise RuntimeError('occupation changed on the DRACO stencil')
        if c.shape[1]:
            sv = np.linalg.svd(c.T @ overlap @ d, compute_uv=False)
            best = min(best, float(sv.min()))
    if best < .9:
        raise RuntimeError('occupied space changed on the DRACO stencil')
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
    dm = host(mf.with_solvent._total(mf.make_rdm1()))
    return mol.atom_charges() @ mol.atom_coords()-np.einsum('xij,ij->x', mol.intor('int1e_r'), dm)


def _stencil(mf, labels, step, order, strict_surface, result):
    n = mf.mol.natm
    changes = []
    result['minimum_overlap'] = 1.

    def value(mol, index, multiplier):
        other = _displace(mf, mol)
        result['minimum_overlap'] = min(result['minimum_overlap'], _overlap(mf, other))
        active, margin = _draco_surface.topology(other.with_solvent)
        result['minimum_margin'] = min(result['minimum_margin'], margin)
        if not np.array_equal(active, labels):
            changes.append((index, multiplier))
            if strict_surface:
                raise ValueError(f'surface changed at coordinate {index}, step {multiplier:+d}; '
                                 'reduce the displacement or inspect the cutoff')
        return np.r_[_gradient(other).ravel(), _dipole(other)]

    data = _differentiate(mf.mol, value, step, order)
    if changes:
        warnings.warn('changed DRACO surface on the gradient stencil', RuntimeWarning, stacklevel=3)
    result.update(surface_changes=tuple(changes), stencil_evaluations=order*3*n)
    return data[:, :3*n], data[:, 3*n:].reshape(n, 3, 3)


def _analytic(mf, step, order, response_tol, max_cycle, level_shift, result):
    s, mol = mf.with_solvent, mf.mol
    n = mol.natm
    dm = mf.make_rdm1()
    fixed = _draco_integrals.fixed(s, dm, mf.max_memory)
    check = s.grad(dm)-s._terms(True)['gradient']
    error = abs(check-fixed['gradient']).max()
    if not np.isfinite(error) or error > 1.e-7:
        raise RuntimeError(f'inconsistent electrostatic gradient ({error:g} Eh/bohr)')
    h, apt, residual = _draco_response.coupled(mf, fixed, response_tol, max_cycle, level_shift)
    h = h.transpose(0, 2, 1, 3).reshape(3*n, 3*n)+fixed['hessian']
    del fixed['fock1']
    result.update(electrostatic=fixed, electrostatic_check=float(error),
                  response_residual=residual, stencil_evaluations=0)
    if s.nonelectrostatic is not None:
        def cds(mol, index, multiplier):
            return s.nonelectrostatic(mol, gradient=True)['gradient'].ravel()
        extra = _differentiate(mol, cds, step, order)
        h += extra
        result.update(cds_hessian=extra, stencil_evaluations=order*3*n)
    return h, apt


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


def analyze(mf, *, method='response', step=.001, order=2, strict_surface=True,
            response_tol=1.e-9, max_cycle=80, level_shift=0.):
    """Equilibrium Hessian (Eh/bohr²) and solute dipole derivative (e).

    method='response' differentiates native EEQ iSwiG electrostatics and
    solves CPHF/CPKS. If SMD CDS is present only its geometry gradient
    is differenced. method='gradient' instead reoptimizes all displaced
    densities, including for DROP and external charge/radius providers.
    step (bohr) and order (2 or 4) refer to these centered differences.
    strict_surface rejects changes to active surface labels on the stencil.

    Hessian axes are (atom, atom, xyz, xyz). The dipole derivative has
    (atom, displacement, dipole component) order. Hessians in the optional
    fixed-density electrostatic breakdown and CDS block have (3N,3N)
    order. Their first derivatives use the same flattened Cartesian axis.
    """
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
            raise ValueError('invalid DRACO response tolerance, shift or iteration limit')
    mf = _reference(mf, method)
    n = mf.mol.natm
    labels, margin = _draco_surface.topology(mf.with_solvent)
    result = dict(method=method, points=len(labels), minimum_margin=margin,
                  gradient=_gradient(mf), dipole=_dipole(mf))
    if method == 'gradient':
        h, apt = _stencil(mf, labels, step, order, strict_surface, result)
    else:
        h, apt = _analytic(mf, step, order, response_tol, max_cycle, level_shift, result)
    if not all(np.isfinite(x).all() for x in (h, apt, result['gradient'], result['dipole'])):
        raise FloatingPointError('nonfinite DRACO Hessian or response')
    result.update(_residuals(mf.mol, h, result['gradient'], apt))
    if result['asymmetry'] > max(1.e-7, 1.e-4*abs(h).max()):
        warnings.warn('large DRACO Hessian asymmetry, check convergence, surface and step',
                      RuntimeWarning, stacklevel=2)
    result.update(hessian=((h+h.T)*.5).reshape(n, 3, n, 3).transpose(0, 2, 1, 3),
                  dipole_derivative=apt)
    return result


def kernel(mf, **kwargs):
    """Return only the symmetric Hessian in (atom, atom, xyz, xyz) order."""
    return analyze(mf, **kwargs)['hessian']


def vibrational(mf, *, mass=None, cutoff=0., **kwargs):
    """Return the analysis and projected harmonic modes and solute IR intensities."""
    from .vibrations import ir_modes
    result = analyze(mf, **kwargs)
    result['modes'] = ir_modes(mf.mol, result['hessian'], result['dipole_derivative'],
                               mass=mass, cutoff=cutoff)
    return result


def _require_analytic(mf):
    s = getattr(mf, 'with_solvent', None)
    if (not isinstance(s, moist._Continuum) or s.frozen
            or type(s.radii) is not draco.Draco or s.radii.charges is not _eeq.charges
            or s.method not in ('C-PCM', 'COSMO') or s.surface_discretization_method != 'ISWIG'
            or s.nonelectrostatic is not None):
        raise NotImplementedError('the analytic MOIST Hessian requires EEQ DRACO iSwiG '
                                  'C-PCM or COSMO without nonelectrostatic corrections')


class Hessian(lib.StreamObject):
    """PySCF interface to the all-analytic subset. Both backends return NumPy arrays."""

    def __init__(self, mf):
        _require_analytic(mf)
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
        _require_analytic(mf)
        if mf.mol is not self.mol:
            raise ValueError('construct a new DRACO Hessian after changing the molecule')
        for block, ref in zip((mo_energy, mo_coeff, mo_occ), (mf.mo_energy, mf.mo_coeff, mf.mo_occ)):
            if block is not None and block is not ref and not np.array_equal(host(block), host(ref)):
                raise ValueError('the DRACO Hessian requires the converged SCF orbitals')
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
        result = analyze(reference, response_tol=self.response_tol, max_cycle=self.max_cycle,
                         level_shift=self.level_shift)
        h, apt = result['hessian'], result['dipole_derivative']
        if atmlst is not None:
            h, apt = h[np.ix_(index, index)], apt[index]
        self.de, self.dipole_derivative = h, apt
        self.response_residual = result['response_residual']
        return self.de

    hess = kernel
