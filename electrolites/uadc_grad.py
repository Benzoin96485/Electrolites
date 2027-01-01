"""Relaxed UHF ADC(2) densities, populations, dipoles and nuclear gradients.

Call kernel(adc, index=0) after a converged unrestricted ADC(2) solve.
See docs/M3_UADC_GRAD.md for root selection and reference conventions.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from pyscf import scf
from pyscf.adc import uadc_ip_cvs

from . import _uadc_response as spin
from . import radc_grad, uadc_population
from ._population import host
from ._state_population import _metric
from ._uadc_relax import response
from .ecd import gauge_origin

__all__ = ['Result', 'kernel']


@dataclass(frozen=True)
class Result(radc_grad._Result):
    """Host results in atomic units. Each AO density has alpha and beta blocks.

    Energy = UHF + MP2 correlation + omega. The EA sign is E(N+1)-E(N).
    For a complete group the energy and the derivatives are arithmetic means.
    """
    delta_occupations: tuple

    @property
    def total_dm1(self):
        return self.dm1.sum(0)

    @property
    def spin_dm1(self):
        return self.dm1[0]-self.dm1[1]

    def ndo(self, *, spin_resolved=False):
        """Signed occupations and AO columns of the relaxed difference density."""
        _, root, inverse = _metric(self.mol, np)
        return uadc_population._natural_difference(self.difference_dm1, spin_resolved,
                                                   root, inverse)

    def analyze(self, *, methods=('mulliken', 'lowdin'), spin_resolved=False,
                grids=None, level=3, proatoms='auto', block_size=32768):
        """Atomic charges, spin, and attachment/detachment of the relaxed state."""
        out = uadc_population._tables(self.mol, self.reference_dm1, self.dm1, methods,
                                      spin_resolved, grids, level, proatoms, block_size)
        out.update(method=self.sector+'-UADC(2)', sector=self.sector, density='relaxed',
                   indices=self.indices, index=self.indices[0] if len(self.indices) == 1 else None,
                   energy=self.energy, excitation=self.omega, backend=self.backend,
                   delta_occupations=self.delta_occupations)
        return out


def _reference(adc, es, xp, gradient):
    mf, mol = adc._scf, adc.mol
    if (mol.omega or mol.has_ecp() or getattr(mol, 'pseudo', None) or any(mol.atom_charges() == 0)
            or any(getattr(mf, k, None) is not None for k in ('with_x2c', 'with_solvent', 'mm_mol'))
            or getattr(mf, 'only_dfj', False) or getattr(getattr(mf, 'with_df', None), 'only_dfj', False)):
        raise NotImplementedError('requires all-electron UHF in vacuum with full J/K')
    if mol.cart and (adc.with_df is not None or getattr(mf, 'with_df', None) is not None):
        raise NotImplementedError('Cartesian ADC derivatives require conventional integrals')
    if (mf is not es._scf or mol is not mf.mol or adc.with_df is not es.with_df
            or not abs(mf.e_tot-adc.scf_energy) < 1.e-9):
        raise ValueError('UHF reference or fit changed since the ADC calculation')
    if gradient and not np.allclose(mf.get_hcore(), scf.hf.get_hcore(mol), rtol=0., atol=1.e-10):
        raise NotImplementedError('nuclear derivatives require the standard molecular Hamiltonian')
    masks = adc.get_frozen_mask()
    for s, (n, mask) in enumerate(zip(mf.nelec, masks)):
        c, e = mf.mo_coeff[s], mf.mo_energy[s]
        if (not np.isrealobj(c) or not np.isrealobj(e) or not np.isfinite(c).all()
                or not np.isfinite(e).all() or c.shape != (mol.nao, mol.nao)
                or not 0 < n < mol.nao or min(e[n:])-max(e[:n]) <= 1.e-7
                or not np.array_equal(mf.mo_occ[s], np.arange(len(e)) < n)):
            raise ValueError('use real complete occupied-first UHF orbitals with a positive gap')
        eps = es.mo_energy_a if s == 0 else es.mo_energy_b
        if (not np.array_equal(host(es.mo_coeff[s]), c[:, mask])
                or not np.array_equal(host(eps), e[mask])
                or not np.array_equal(es.mo_occ[s], mf.mo_occ[s])
                or not np.array_equal(host(es.mo_coeff_hf[s]), c)):
            raise ValueError('frozen space or UHF reference changed after the ADC solve')
    if xp is not np:
        mf = mf.to_gpu()
    f, overlap = mf.get_fock(dm=mf.make_rdm1()), mf.get_ovlp()
    for c, e, a in zip(mf.mo_coeff, mf.mo_energy, f):
        if (not bool(xp.allclose(c.T @ overlap @ c, xp.eye(len(e)), atol=1.e-7, rtol=0.))
                or not bool(xp.allclose(c.T @ a @ c, xp.diag(e), atol=2.e-7, rtol=0.))):
            raise ValueError('use tightly converged canonical UHF orbitals')
    return mf


def _expand_cvs(vectors, occ, vir, ncvs):
    """Native PySCF IP-CVS groups cc/cv/vc by block. Restore full UADC order.

    A same-spin cv pair has core first. In the full packed lower triangle
    it is represented by the negative of the transposed valence-core row.
    """
    k, start = vectors.shape[1], 0

    def take(*shape):
        nonlocal start
        n = int(np.prod(shape))
        a = vectors[start:start+n].reshape(*shape, k)
        start += n
        return a

    parts = []
    for n in occ:
        a = np.zeros((n, k))
        a[:ncvs] = take(ncvs)
        parts.append(a)
    for s, u in ((0, 0), (1, 0), (0, 1), (1, 1)):
        m, n, v = occ[s], occ[u], vir[s]
        q = np.zeros((v, m, n, k))
        if s == u:
            i, j = np.tril_indices(ncvs, -1)
            q[:, i, j] = take(v, len(i))
            q[:, ncvs:, :ncvs] = -take(v, ncvs, m-ncvs).swapaxes(1, 2)
            i, j = np.tril_indices(m, -1)
            q = q[:, i, j]
        else:
            q[:, :ncvs, :ncvs] = take(v, ncvs, ncvs)
            q[:, :ncvs, ncvs:] = take(v, ncvs, n-ncvs)
            q[:, ncvs:, :ncvs] = take(v, m-ncvs, ncvs)
        parts.append(q.reshape(-1, k))
    if start != len(vectors):
        raise ValueError('invalid native UADC IP-CVS vector layout')
    return np.vstack(parts)


def _vectors(adc, es, module, xp, positions, tol, *, check_block=False):
    """Recheck the selected ADC residual and the MP1 spin blocks."""
    occ, vir = es._nocc, es._nvir
    excluded = ((), ())
    core = (np.empty(0, dtype=int),)*2
    native = isinstance(es, uadc_ip_cvs.UADCIPCVS)
    keep = None
    if xp is np:
        if native:
            if es.ncvs != adc.ncvs or not 0 < es.ncvs <= min(occ):
                raise ValueError('invalid IP-CVS selection')
            core = tuple(np.flatnonzero(a)[:es.ncvs] for a in adc.get_frozen_mask())
        elif adc.ncvs is not None:
            raise ValueError('CVS selection changed after the solve')
        eris = adc.transform_integrals()
    else:
        from .uadc_gpu import _eris
        if (not adc.conv[positions].all() or not bool(es.conv[positions].all())
                or not np.array_equal(adc.E, host(es.E))
                or not np.array_equal(adc.U[:, positions], host(es.U[:, positions]))):
            raise RuntimeError('unconverged or changed UADC roots')
        es = copy(es)
        es.approx_trans_moments = True
        eris = _eris(es)
    if hasattr(es, 'triplet_dimension'):
        from .radc_triplet import _check_vectors
        _check_vectors(adc, xp, es.U[:, positions])
    projection = adc._projection() if xp is not np or hasattr(es, 'cvs_core_orbitals') else None
    if projection is not None:
        keep = xp.asarray(np.concatenate(projection))
        core = tuple(np.asarray(c, dtype=int) for c in adc.core_orbitals)
        if not getattr(adc, 'correlate_core', True):
            excluded = tuple(np.flatnonzero(a) for a in adc._core_masks)
    t, g, den = spin.amplitudes(eris, (es.mo_energy_a, es.mo_energy_b), occ, excluded, xp)
    for k, row in zip(spin._PAIRS, es.t2[0], strict=True):
        if not bool(xp.allclose(t[k], xp.asarray(row[:]), rtol=1.e-9, atol=1.e-9)):
            raise ValueError('inconsistent UADC doubles, orbitals or fit')
    if not abs(spin.correlation(t, g, xp)-float(es.e_corr)) < 1.e-8:
        raise ValueError('inconsistent UADC correlation energy')
    imds = module.get_imds(es, eris)
    if xp is np and es.method_type in ('ee', 'ea'):
        from . import _uadc_ee
        sigma = _uadc_ee.matvec(es, imds, eris)
    else:
        sigma = module.matvec(es, imds, eris)
    residual = 0.
    if check_block:
        omega = float(host(es.E)[positions].mean())
        errors = []
    for i in positions:
        a = es.U[:, i]
        image = sigma(a.copy())-es.E[i]*a
        if check_block:
            z = image+(es.E[i]-omega)*a
            errors.append(z[keep] if keep is not None else z)
        if keep is not None:
            outside = a.copy()
            outside[keep] = 0.
            if float(xp.linalg.norm(outside)) > 1.e-9:
                raise ValueError('vector outside the selected CVS space')
            image = image[keep]
        err = float(xp.linalg.norm(image) / xp.linalg.norm(a))
        if not err <= tol:
            raise RuntimeError(f'UADC residual {err:.3g} exceeds {tol:.3g}')
        residual = max(residual, err)
    vectors = es.U[:, positions]
    w, q = xp.linalg.eigh(vectors.T @ vectors)
    if not float(w[0]) > max(1.e-16, 1.e-8*float(w[-1])):
        raise ValueError('linearly dependent ADC roots')
    if check_block:
        bound = radc_grad._block_residual(vectors, errors, tol, xp)
        residual = max(residual, bound)
    vectors = vectors @ ((q/xp.sqrt(w)) @ q.T)
    if native:
        vectors = _expand_cvs(vectors, occ, vir, es.ncvs)
    return vectors, t, g, den, excluded, core, residual


def _change(es, vectors, xp, *, complete=True):
    """Spin counts for a complete subspace or a normalized vector inside it."""
    if es.method_type == 'ee':
        return 0., 0.
    # The alpha sector comprises the first singles and the adjacent
    # aaa and bab doubles. Trace alone can miss two incomplete spin pairs.
    ip = es.method_type == 'ip'
    (i, j), (a, b) = (es._nocc, es._nvir) if ip else (es._nvir, es._nocc)
    singles = vectors[:i]
    doubles = vectors[i+j:i+j+i*(i-1)//2*a+i*j*b]
    p = singles.T @ singles + doubles.T @ doubles
    n, alpha = vectors.shape[1], float(xp.trace(p))
    if complete:
        if not bool(xp.allclose(p @ p, p, atol=1.e-7, rtol=0.)):
            raise ValueError('incomplete or mixed charged spin manifold')
        alpha = round(alpha)
    sign = -1 if ip else 1
    return sign*alpha/n, sign*(n-alpha)/n


def kernel(adc, index=0, *, gradient=True, origin=(0., 0., 0.), group_degenerate=False,
           degeneracy_tol=1.e-7, root_tol=1.e-6, z_tol=1.e-9, reference='solver'):
    """Total and relative first derivatives after a spin-resolved UADC(2) solve.

    Select a zero-based isolated root or a complete cluster with
    group_degenerate=True. Include a higher buffer root unless the
    solver retains a triplet guard or the verified neutral CVS window
    brackets the requested tolerance. Set gradient=False to omit
    nuclear derivatives. Dipole origins are points in bohr, 'mass'
    or 'charge'. The reference='all-active' option restores MP2 core pairs
    for CVS-IP or CVS-EE with correlate_core=False, leaving the secular
    matrix fixed.
    """
    return _prepare(adc, index, gradient, origin, group_degenerate, degeneracy_tol,
                    root_tol, z_tol, reference).centroid()


def _prepare(adc, index, gradient, origin, group_degenerate, degeneracy_tol,
             root_tol, z_tol, reference, *, check_block=False, tracked=None):
    radc_grad._settings(reference, gradient, group_degenerate, degeneracy_tol, root_tol, z_tol)
    xp, es, module, label = uadc_population._backend(adc, energy_only=True)
    mf = _reference(adc, es, xp, gradient)
    energies = host(es.E)
    if (not np.isrealobj(energies) or not np.isfinite(energies).all() or energies.ndim != 1
            or es.U.ndim != 2 or es.U.shape[1] != len(energies) or es.U.dtype.kind != 'f'
            or min(*es._nocc, *es._nvir) <= 0):
        raise ValueError('invalid UADC eigenpairs or orbital dimensions')
    order, cluster, gap = radc_grad._cluster(energies, index, group_degenerate, degeneracy_tol,
                                            tracked=tracked)
    dim = len(adc.configuration_indices) if hasattr(adc, 'configuration_indices') else len(es.U)
    if order[-1] in cluster and len(energies) < dim:
        triplet = hasattr(es, 'triplet_dimension')
        report = getattr(adc, 'rank_check', None)
        checked_core = (hasattr(es, 'cvs_core_orbitals') and hasattr(es, 'next_energy')
                        and report is not None and report['complete']
                        and report['bounds'][-1, 1] >= energies[order[-1]]+degeneracy_tol)
        if triplet or checked_core:
            gap = min(gap, es.next_energy - float(energies[order[-1]]))
            if gap <= degeneracy_tol:
                label = 'triplet' if triplet else 'CVS'
                raise ValueError(f'increase nroots to include the complete {label} group')
        else:
            raise ValueError('request a buffer root above the selected state or group')
    positions = np.sort(cluster)
    vectors, t, g, den, excluded, core, res = _vectors(
        adc, es, module, xp, positions, root_tol, check_block=check_block)
    delta = _change(es, vectors, xp)
    corr, reference_t = float(es.e_corr), None
    if reference == 'all-active' and any(map(len, excluded)):
        reference_t = {k: g[k]/den[k] for k in spin._PAIRS}
        corr = spin.correlation(reference_t, g, xp)
    omega = float(energies[positions].mean())
    mol = adc.mol
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('use a finite dipole origin in bohr')
    with mol.with_common_orig(point):
        electronic = mol.intor_symmetric('int1e_r', comp=3)
    nuclear = mol.atom_charges() @ (mol.atom_coords()-point)
    overlap = mol.intor_symmetric('int1e_ovlp')

    def evaluate(u):
        shift, count = 0., mf.nelec
        if u is not None:
            change = delta if u is vectors else _change(es, u, xp, complete=False)
            shift, count = omega, np.asarray(count)+change
        dm, de, energy, z, skew = response(adc, mf, t, g, den, excluded, core, u,
                                           gradient, z_tol, xp, reference_t)
        error = abs(energy-corr-shift)
        numbers = np.einsum('pq,spq->s', overlap, dm)
        if not error <= 1.e-7 or not np.allclose(numbers, count, atol=1.e-7, rtol=0.):
            raise ArithmeticError('UADC densities fail energy or spin-count reconstruction')
        if not skew <= max(1.e-7, 5*root_tol):
            raise ArithmeticError(f'UADC orbital stationarity residual {skew:.3g}')
        if gradient and not np.isfinite(de).all():
            raise ArithmeticError('nonfinite nuclear derivative')
        return dm, nuclear-np.einsum('xpq,spq->x', electronic, dm), de, error, z, skew

    indices = tuple(map(int, positions))

    def assemble(state, ground):
        dm, mu, de, err, z, skew = state
        ref, mu0, de0, err0, z0, skew0 = ground
        return Result(label.removesuffix('-UADC(2)'), indices, gap,
                      float(adc.scf_energy+corr)+omega, omega, point, dm, mu, de, ref, mu0, de0,
                      max(err, err0), res, max(z, z0), max(skew, skew0), mol.copy(),
                      'cpu' if xp is np else 'gpu', adc.with_df is not None,
                      getattr(mf, 'with_df', None) is not None, reference, delta)

    return radc_grad._Problem(indices, gap, res, vectors, evaluate, assemble,
                              float(adc.scf_energy+corr))
