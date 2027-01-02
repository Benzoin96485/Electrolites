"""Relaxed spin-summed densities, dipoles and nuclear gradients for RHF ADC(2).

Call kernel(adc, index=0) after a converged restricted ADC(2) solve with
at least one additional root above the desired state. See docs/M3_RADC_GRAD.md.
"""
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import scf
from pyscf.adc import radc, radc_ip_cvs

from . import excited_population
from ._population import array_module, host
from ._radc_charged import _full_vectors
from ._radc_relax import response
from ._radc_response import _spin, normalize
from ._state_population import NDO, _metric
from .ecd import gauge_origin

__all__ = ['Result', 'kernel']


@dataclass(frozen=True)
class _Result:
    """Host energies, derivatives and response diagnostics in atomic units."""

    sector: str
    indices: tuple
    gap: float
    energy: float
    omega: float
    origin: np.ndarray
    dm1: np.ndarray
    dipole: np.ndarray
    gradient: np.ndarray | None
    reference_dm1: np.ndarray
    reference_dipole: np.ndarray
    reference_gradient: np.ndarray | None
    density_error: float
    root_residual: float
    z_residual: float
    orbital_residual: float
    mol: object
    backend: str
    correlation_fitted: bool
    reference_fitted: bool
    reference_mode: str

    @property
    def reference_energy(self):
        return self.energy - self.omega

    @property
    def difference_dm1(self):
        return self.dm1 - self.reference_dm1

    @property
    def field_derivative(self):
        """Derivative of total energy w.r.t. a uniform static electric field."""
        return -self.dipole

    @property
    def relative_dipole(self):
        return self.dipole - self.reference_dipole

    @property
    def relative_gradient(self):
        if self.gradient is not None:
            return self.gradient - self.reference_gradient


@dataclass(frozen=True)
class Result(_Result):
    """Host results in atomic units. Densities are spin-summed AO matrices.

    The energy is E(RHF)+E(MP2 correlation)+omega. For EA, omega is
    E(N+1)-E(N), the negative of the affinity. By default the reference
    uses the same correlated orbitals as the ADC solve. For a group,
    the derivative is that of its centroid.
    """
    def _ndo(self, root, inverse):
        d = root @ self.difference_dm1 @ root
        w, v = np.linalg.eigh(.5*(d+d.T))
        return NDO(w, inverse @ v)

    def ndo(self):
        """Natural difference orbitals of the relaxed spin-summed AO density."""
        _, root, inverse = _metric(self.mol, np)
        return self._ndo(root, inverse)

    def analyze(self, *, methods=('mulliken', 'lowdin'), grids=None, level=3,
                proatoms='auto', block_size=32768):
        """Relaxed atomic charges and attachment/detachment populations."""
        methods = excited_population._methods(methods, block_size)
        s, root, inverse = _metric(self.mol, np)
        ndo = self._ndo(root, inverse)
        stack = np.stack([self.reference_dm1, self.dm1, *ndo.split()])
        z = self.mol.atom_charges()
        out = dict(density='relaxed', indices=self.indices, sector=self.sector,
                   attachment_weight=float(ndo.occupations.clip(min=0).sum()),
                   detachment_weight=float((-ndo.occupations).clip(min=0).sum()))
        for method, (g, e, a, d), model in excited_population._partitions(
                self.mol, stack, np, methods, lambda: s, grids, level, block_size,
                proatoms, root=root):
            out[method] = dict(ground_charges=z-g, charges=z-e, delta_charges=g-e,
                               attachment=a, detachment=d)
            if method == 'hirshfeld':
                out[method]['proatoms'] = model
        return out


def _reference(adc):
    if not isinstance(adc, radc.RADC):
        raise TypeError('pass a restricted ADC solver')
    es = getattr(adc, '_adc_es', None)
    if es is None or es is adc or es.E is None:
        raise RuntimeError('run the parent RADC kernel first')
    mf, mol = adc._scf, adc.mol
    if not mf.converged:
        raise RuntimeError('converge RHF before the ADC calculation')
    if (es.method != 'adc(2)' or es.method_type not in ('ip', 'ea', 'ee')
            or es.method != adc.method or es.method_type != adc.method_type
            or not isinstance(mf, scf.hf.RHF) or mf.istype('KohnShamDFT') or mf.istype('ROHF')
            or mol.spin or hasattr(mol, 'lattice_vectors') or mol.omega
            or mol.has_ecp() or getattr(mol, 'pseudo', None) or any(mol.atom_charges() == 0)
            or any(getattr(mf, name, None) is not None
                   for name in ('with_x2c', 'with_solvent', 'mm_mol'))):
        raise NotImplementedError('requires molecular all-electron RHF ADC(2) in vacuum')
    if mol.cart and (adc.with_df is not None or getattr(mf, 'with_df', None) is not None):
        raise NotImplementedError('Cartesian ADC derivatives require conventional integrals')
    if mf is not es._scf or mol is not mf.mol or adc.with_df is not es.with_df:
        raise ValueError('reference or fit changed after the ADC calculation')
    if getattr(mf, 'only_dfj', False) or getattr(getattr(mf, 'with_df', None), 'only_dfj', False):
        raise NotImplementedError('Coulomb-only SCF fits are unsupported')
    n = mol.nelectron//2
    c, e = mf.mo_coeff, mf.mo_energy
    if any(not np.isrealobj(a) or not np.isfinite(a).all()
           for a in (c, e, mf.e_tot, es.E, es.U, es.e_corr)):
        raise ValueError('expected finite real RHF and ADC data')
    if (c.shape != (mol.nao, mol.nao) or e.shape != (mol.nao,)
            or not np.array_equal(mf.mo_occ, 2*(np.arange(len(e)) < n))
            or not 0 < n < len(e) or min(e[n:])-max(e[:n]) <= 1.e-7):
        raise ValueError('use a complete occupied-first RHF space with a positive gap')
    mask = adc.get_frozen_mask()
    xp = array_module(es.t2[0])
    if (not np.array_equal(es.mo_coeff, c[:, mask])
            or not np.array_equal(host(es.mo_energy), e[mask])
            or not np.array_equal(es.mo_occ, mf.mo_occ)
            or abs(mf.e_tot-adc.scf_energy) > 1.e-9):
        raise ValueError('frozen space or RHF reference changed since the ADC solve')
    if (es.E.ndim != 1 or es.U.ndim != 2 or es.U.shape[1] != len(es.E)
            or len(es.E) == 0 or min(es._nocc, es._nvir) <= 0):
        raise ValueError('inconsistent restricted ADC dimensions')
    if xp is not np:
        mf = mf.to_gpu()
    f = mf.get_fock(dm=mf.make_rdm1())
    c = xp.asarray(c)
    if (not bool(xp.allclose(c.T @ mf.get_ovlp() @ c, xp.eye(len(e)), atol=1.e-7, rtol=0.))
            or not bool(xp.allclose(c.T @ f @ c, xp.diag(xp.asarray(e)), atol=2.e-7, rtol=0.))):
        raise ValueError('use tightly converged canonical RHF orbitals')
    return mf, es, xp


def _cluster(energies, index, group_degenerate, tol, *, tracked=None):
    if (not isinstance(index, Integral) or isinstance(index, bool)
            or not 0 <= index < len(energies)):
        raise ValueError('select a computed zero-based ADC root')
    order = np.argsort(energies)
    groups = np.split(order, np.flatnonzero(np.diff(energies[order]) > tol)+1)
    indices = next(group for group in groups if index in group)
    if len(indices) > 1 and not group_degenerate:
        raise ValueError('select an isolated root or request the group centroid')
    if tracked is not None:
        # A previously degenerate subspace may split on displacement.
        # Differentiate the trace over that same set of physical states.
        from .uadc_population import _groups
        if not group_degenerate or index not in tracked:
            raise ValueError('use a complete tracked group containing the selected root')
        complete = _groups(energies, tracked, True, tol)
        indices = np.array([i for group in complete for i in group])
    other = np.delete(energies, indices)
    gap = float(abs(other[:, None]-energies[indices]).min(initial=np.inf))
    return order, indices, gap


def _group(adc, es, index, group_degenerate, tol, *, tracked=None):
    order, indices, gap = _cluster(es.E, index, group_degenerate, tol, tracked=tracked)
    if hasattr(es, 'conv') and not np.asarray(es.conv)[indices].all():
        raise RuntimeError('requested ADC roots did not converge')
    if order[-1] in indices:
        o, v = es._nocc, es._nvir
        if isinstance(es, radc_ip_cvs.RADCIPCVS):
            dim = es.ncvs*(1+v*(2*o-es.ncvs))
        elif hasattr(es, 'cvs_core_orbitals'):
            dim = adc.dimension
        else:
            dim = {'ee': o*v*(o*v+3)//2, 'ip': o*(1+o*v),
                   'ea': v*(1+o*v)}[es.method_type]
        if len(es.E) < dim or getattr(es, 'truncated_multiplet', False):
            raise ValueError('request a buffer root above the selected state or group')
    return tuple(sorted(map(int, indices))), gap


def _block_residual(vectors, errors, tol, xp):
    """Largest projected residual over *all* normalized linear combinations.

    The errors are (M - mean_omega) v, with the same CVS reduction as
    the single-column checks. Work in their native Euclidean residual
    norm. The physical spin metric is applied separately for the response.
    """
    w, q = xp.linalg.eigh(vectors.T @ vectors)
    if not float(w[0]) > 1.e-16:
        raise ValueError('linearly dependent ADC roots')
    y = xp.column_stack(errors) @ (q/xp.sqrt(w))
    bound = float(xp.sqrt(xp.linalg.eigvalsh(y.T @ y)[-1]))
    if not bound <= tol:
        raise RuntimeError(f'ADC block residual {bound:.3g} exceeds {tol:.3g}')
    return bound


def _validate(adc, es, xp, indices, tol, *, check_block=False):
    """Check the actual residual in the selected space, then normalize there."""
    o, v = es._nocc, es._nvir
    eris = (adc._conventional(False) if xp is not np and adc.with_df is None
            else es.transform_integrals())
    g = xp.asarray(eris.ovvo[:]).transpose(0, 3, 1, 2)
    e = xp.asarray(es.mo_energy)
    gap = e[:o, None]-e[o:]
    denom = gap[:, None, :, None]+gap[None, :, None, :]
    excluded = np.empty(0, dtype=int)
    core = np.empty(0, dtype=int)
    space = None
    if isinstance(es, radc_ip_cvs.RADCIPCVS):
        if adc.ncvs != es.ncvs:
            raise ValueError('CVS selection changed after the solve')
        core = np.flatnonzero(adc.get_frozen_mask())[:es.ncvs]
    elif hasattr(es, 'cvs_core_orbitals'):
        if es.cvs_core_orbitals != adc.core_orbitals or adc.ncvs != adc._selector:
            raise ValueError('CVS selection changed after the solve')
        core = np.asarray(es.cvs_core_orbitals)
        space = adc._space if xp is np else adc._space.device()
        if not adc.correlate_core:
            excluded = adc._holes
    elif adc.ncvs is not None:
        raise ValueError('CVS selection changed after the solve')
    t = g/denom
    if len(excluded):
        t[excluded] = 0.
        t[:, excluded] = 0.
    if not bool(xp.allclose(t, xp.asarray(es.t2[0]), atol=1.e-9, rtol=1.e-9)):
        raise ValueError('inconsistent MP1 doubles, orbitals or fit')
    sigma = es.matvec(es.get_imds(eris), eris)
    residual = 0.
    if check_block:
        omega = float(np.mean(es.E[list(indices)]))
        errors = []
    for i in indices:
        u = xp.asarray(es.U[:, i])
        y = sigma(u.copy())-es.E[i]*u
        if check_block:
            z = y+(es.E[i]-omega)*u
            errors.append(space.reduce(z) if space else z)
        if space:
            y = space.projected_residual(u, y)
        norm = float(xp.linalg.norm(y) / xp.linalg.norm(u))
        if not norm <= tol:
            raise RuntimeError(f'ADC residual {norm:.3g} exceeds {tol:.3g}')
        residual = max(residual, norm)
    vectors = normalize(es.method_type, _full_vectors(es, indices, xp), o, v, xp)
    if check_block:
        bound = _block_residual(xp.asarray(es.U[:, list(indices)]), errors, tol, xp)
        residual = max(residual, bound)
    return vectors, g, denom, excluded, core, residual


def _settings(reference, gradient, group_degenerate, degeneracy_tol, root_tol, z_tol):
    if not isinstance(reference, str) or reference not in ('solver', 'all-active'):
        raise ValueError("reference must be 'solver' or 'all-active'")
    if not all(isinstance(x, (bool, np.bool_)) for x in (gradient, group_degenerate)):
        raise ValueError('gradient and group_degenerate must be booleans')
    if not all(isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x) and x > 0
               for x in (degeneracy_tol, root_tol, z_tol)):
        raise ValueError('use positive finite tolerances')


@dataclass(frozen=True)
class _Problem:
    """Prepared and validated root space shared by scalar and matrix derivatives."""
    indices: tuple
    gap: float
    root_residual: float
    vectors: object
    evaluate: Callable[[object], tuple]
    assemble: Callable[[tuple, tuple], _Result]
    reference_energy: float

    def centroid(self):
        return self.assemble(self.evaluate(self.vectors), self.evaluate(None))


def kernel(adc, index=0, *, gradient=True, origin=(0., 0., 0.), group_degenerate=False,
           degeneracy_tol=1.e-7, root_tol=1.e-6, z_tol=1.e-9, reference='solver'):
    """Total and relative first derivatives after a restricted ADC(2) solve.

    Use a zero-based index with a buffer root above the desired state.
    Set group_degenerate=True for an equal-weight centroid of a complete
    cluster. The tolerance for consecutive energies is in hartree. Use
    gradient=False to omit nuclear derivatives. The dipole origin can be
    a point in bohr, 'charge' or 'mass'. No transition moments are needed.
    With reference='all-active', restore core pairs in the MP2 energy and
    its derivatives for CVS with correlate_core=False, keeping the same
    excitation matrix. Frozen orbitals remain frozen in either mode.
    """
    return _prepare(adc, index, gradient, origin, group_degenerate, degeneracy_tol,
                    root_tol, z_tol, reference).centroid()


def _prepare(adc, index, gradient, origin, group_degenerate, degeneracy_tol,
             root_tol, z_tol, reference, *, check_block=False, tracked=None):
    _settings(reference, gradient, group_degenerate, degeneracy_tol, root_tol, z_tol)
    mf, es, xp = _reference(adc)
    mol = adc.mol
    if gradient and not np.allclose(adc._scf.get_hcore(), scf.hf.get_hcore(mol),
                                    rtol=0., atol=1.e-10):
        raise NotImplementedError('nuclear derivatives require the standard molecular Hamiltonian')
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('use a finite dipole origin in bohr')
    indices, gap = _group(adc, es, index, group_degenerate, degeneracy_tol, tracked=tracked)
    vectors, g, denom, excluded, core, res = _validate(
        adc, es, xp, indices, root_tol, check_block=check_block)
    corr = float(es.e_corr)
    reference_t = None
    if reference == 'all-active' and len(excluded):
        reference_t = g/denom
        corr = float(xp.vdot(g, _spin(reference_t)))
    kind = es.method_type
    omega = float(np.mean(es.E[list(indices)]))
    n = mol.nelectron
    delta = {'ip': -1, 'ea': 1, 'ee': 0}[kind]
    with mol.with_common_orig(point):
        electronic = mol.intor_symmetric('int1e_r', comp=3)
    nuclear = mol.atom_charges() @ (mol.atom_coords()-point)
    s = mol.intor_symmetric('int1e_ovlp')

    def evaluate(u):
        shift, count = (0., n) if u is None else (omega, n+delta)
        dm, de, energy, z, skew = response(adc, mf, g, denom, excluded, core, u,
                                           gradient, z_tol, xp, reference_t)
        error = abs(energy-corr-shift)
        if not error <= 1.e-7 or not abs(np.sum(s*dm)-count) <= 1.e-7:
            raise ArithmeticError('ADC densities fail energy or electron-count reconstruction')
        if not skew <= max(1.e-7, 5*root_tol):
            raise ArithmeticError(f'ADC orbital stationarity residual {skew:.3g}')
        if gradient and not np.isfinite(de).all():
            raise ArithmeticError('nonfinite nuclear derivative')
        return dm, nuclear-np.einsum('xpq,pq->x', electronic, dm), de, error, z, skew

    def assemble(state, ground):
        dm, mu, de, err, z, skew = state
        ref, mu0, de0, err0, z0, skew0 = ground
        label = ('CVS-' if len(core) else '') + kind.upper()
        return Result(label, indices, gap, float(adc.scf_energy+corr)+omega, omega,
                      point, dm, mu, de, ref, mu0, de0, max(err, err0), res,
                      max(z, z0), max(skew, skew0), mol.copy(), 'cpu' if xp is np else 'gpu',
                      adc.with_df is not None, getattr(mf, 'with_df', None) is not None,
                      reference)

    return _Problem(indices, gap, res, vectors, evaluate, assemble, float(adc.scf_energy+corr))
