"""Analytic RHF EOM-CCSD(2) gradients, relaxed densities and dipoles.

See docs/M3_EOM_CCSD2_GRAD.md. All sectors use E(RHF) + E_corr(MP2)
plus a signed eigenvalue of the unpartitioned CCSD(2) Jacobian.
"""
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import df, scf
from scipy.linalg import eig

from . import _eom_ccsd2_left as paired
from . import _radc_relax as relax
from . import eom_ccsd2, radc_grad
from ._eom_ccsd2_response import densities
from ._population import host
from .ecd import gauge_origin

__all__ = ['Result', 'kernel']

_DENSE_LIMIT = 1200


@dataclass(frozen=True)
class Result(radc_grad.Result):
    """Total and MP2 reference results, in atomic units on the host.

    The relaxed one-body matrices are spin-summed AO densities. The
    relative properties differentiate omega, including the negative
    affinity convention for EA. For multiple indices the reported state
    is the equally weighted centroid of that isolated cluster.
    """
    right_residual: float
    left_residual: float
    conditioning: float


def _validate(mf, frozen, fitted, gradient):
    if not getattr(mf, 'converged', False):
        raise RuntimeError('converge RHF before EOM-CCSD(2) response')
    mol = mf.mol
    if (not mf.istype('RHF') or mf.istype('ROHF') or mf.istype('KohnShamDFT')
            or mol.spin or hasattr(mol, 'lattice_vectors') or mol.omega
            or mol.has_ecp() or getattr(mol, 'pseudo', None) or any(mol.atom_charges() == 0)
            or any(getattr(mf, k, None) is not None
                   for k in ('with_x2c', 'with_solvent', 'mm_mol'))):
        raise NotImplementedError('requires molecular all-electron RHF in vacuum')
    fit = getattr(mf, 'with_df', None)
    if mol.cart and (fitted or fit is not None):
        raise NotImplementedError('Cartesian derivatives require conventional integrals')
    if getattr(mf, 'only_dfj', False) or getattr(fit, 'only_dfj', False):
        raise NotImplementedError('Coulomb-only SCF fits are unsupported')
    if gradient and not np.allclose(host(mf.get_hcore()), scf.hf.get_hcore(mol),
                                    rtol=0., atol=1.e-10):
        raise NotImplementedError('nuclear gradients require the standard molecular Hamiltonian')
    c, e = host(mf.mo_coeff), host(mf.mo_energy)
    n = mol.nelectron//2
    if (any(not np.isrealobj(x) or not np.isfinite(x).all() for x in (c, e, host(mf.e_tot)))
            or c.shape != (mol.nao, mol.nao) or e.shape != (mol.nao,)
            or not 0 < n < len(e) or min(e[n:])-max(e[:n]) <= 1.e-7):
        raise ValueError('use a complete finite real RHF space with a positive gap')
    eom_ccsd2._check_active_space(mf, frozen)
    f = host(mf.get_fock(dm=mf.make_rdm1()))
    if (not np.allclose(c.T @ host(mf.get_ovlp()) @ c, np.eye(len(e)), atol=1.e-7, rtol=0.)
            or not np.allclose(c.T @ f @ c, np.diag(e), atol=1.e-7, rtol=0.)):
        raise ValueError('use tightly converged canonical RHF orbitals')
    mask = np.ones(len(e), dtype=bool)
    if isinstance(frozen, Integral):
        mask[:frozen] = False
    elif frozen is not None:
        mask[list(frozen)] = False
    for indices in (np.arange(n), np.arange(n, len(e))):
        a, b = indices[mask[indices]], indices[~mask[indices]]
        if len(b) and abs(e[a, None]-e[b]).min() < 1.e-7:
            raise ValueError('frozen projector splits nearly degenerate orbitals')
    return mask


def _dimension(sector, o, v):
    return {'EE': o*v*(o*v+3)//2, 'IP': o*(1+o*v), 'EA': v*(1+o*v)}[sector]


def _dense(matrix, count, tol):
    """Full small-space solve, with real bases for numerical conjugate ties."""
    if not np.isfinite(matrix).all():
        raise ValueError('nonfinite EOM-CCSD(2) Jacobian')
    w, vl, vr = eig(matrix, left=True, right=True)
    order = np.argsort(w.real, kind='stable')
    w, vl, vr = w[order], vl[:, order].T, vr[:, order].T
    groups = paired._groups(w.real, tol)
    end = next(i for i, block in enumerate(groups) if count-1 in block)
    stop = groups[end][-1]+1
    if np.max(abs(w[:stop].imag)) > 1.e-11:
        raise RuntimeError('non-real EOM-CCSD(2) root in the requested spectrum')

    def rows(v):
        # LAPACK returns v and v* for a conjugate pair. Their real parts
        # alone would duplicate a vector and erase one direction.
        a = np.where((w[:stop].imag < 0)[:, None], v[:stop].imag, v[:stop].real)
        norms = np.linalg.norm(a, axis=1)
        if norms.min() < 1.e-10:
            raise RuntimeError('defective EOM-CCSD(2) eigenspace')
        return a / norms[:, None]

    left, right = rows(vl), rows(vr)
    w = w[:stop].real
    el, dual = paired._pair(w, right, w, left, 1.e-10)

    def residual(v, op):
        return np.linalg.norm(v @ op - w[:, None]*v, axis=1) / np.linalg.norm(v, axis=1)

    return eom_ccsd2.PairedRoots(
        w, right, np.ones(stop, dtype=bool), dual, el,
        residual(right, matrix.T), residual(dual, matrix), groups[:end+1], count)


def _host(mf, sector, frozen, fitted, auxbasis, dim):
    from pyscf.cc import ccsd, dfccsd, eom_rccsd

    if dim > _DENSE_LIMIT:
        raise NotImplementedError(f'CPU response supports at most {_DENSE_LIMIT} '
                                  'packed configurations. Use the GPU iterative solver.')
    if fitted:
        cc = dfccsd.RCCSD(mf, frozen=frozen)
        if auxbasis is None:
            auxbasis = df.make_auxbasis(mf.mol, mp2fit=True)
        cc.with_df = df.DF(mf.mol, auxbasis=auxbasis)
        eris = cc.ao2mo()
    else:
        cc = ccsd.CCSD(mf, frozen=frozen)
        # CCSD.ao2mo would silently copy the SCF fit into a request for
        # conventional correlation integrals on a DF-SCF reference.
        eris = (ccsd._make_eris_outcore(cc) if getattr(mf, 'with_df', None) is not None
                else cc.ao2mo())
    cc.e_corr, cc.t1, cc.t2 = cc.init_amps(eris)
    cc.t1[:] = 0.
    eom = {'EE': eom_rccsd.EOMEESinglet, 'IP': eom_rccsd.EOMIP,
           'EA': eom_rccsd.EOMEA}[sector](cc)
    imds = eom.make_imds(eris)
    matrix = np.empty((dim, dim))
    for i in range(dim):
        x = np.zeros(dim)
        x[i] = 1.
        matrix[:, i] = eom.matvec(x, imds)
    ints = SimpleNamespace(fock=eris.fock, ovvv=eris.get_ovvv(),
                           **{k: np.asarray(getattr(eris, k))
                              for k in ('ovov', 'ovoo', 'oovv', 'oooo')})
    return (cc.t2, float(cc.e_corr), lambda: ints, getattr(cc, 'with_df', None),
            lambda n, tol: _dense(matrix, n, tol))


def _device(mf, sector, frozen, fitted, auxbasis, max_cycle):
    from . import eom_gpu

    model = eom_ccsd2.EOMCCSD2(mf, frozen, density_fit=fitted, auxbasis=auxbasis)

    def solve(n, tol):
        return model.solve(sector, n, left=True, degeneracy_tol=tol, max_cycle=max_cycle)

    cc = model._cc
    fit = SimpleNamespace(auxmol=cc.auxmol) if fitted else None
    return cc.t2, model.e_corr, lambda: eom_gpu._Imds(cc), fit, solve


def _select(solve, dim, index, centroid, tol):
    """Solve past the selected group. Require a gap on both sides."""
    count = min(index+2, dim)
    while True:
        roots = solve(count, tol)
        w = roots.energies
        if (len(w) < count or len(w) > dim or not np.isrealobj(w)
                or not np.isfinite(w).all() or (np.diff(w) < 0).any()
                or not np.all(roots.converged)):
            raise RuntimeError('missing or unconverged real EOM-CCSD(2) roots')
        group = next(block for block in roots.groups if index in block)
        if len(group) > 1 and not centroid:
            raise ValueError('select an isolated root or request the group centroid')
        if group[-1] < len(w)-1 or len(w) == dim:
            break
        count = min(len(w)+1, dim)
    sub = list(group)
    gap = float(abs(np.delete(w, sub)[:, None]-w[sub]).min(initial=np.inf))
    if gap <= tol:
        raise ValueError('unresolved cluster of EOM-CCSD(2) roots')
    vl, vr = roots.left[sub], roots.right[sub]
    left = float(roots.left_residual[sub].max())
    right = float(roots.right_residual[sub].max())
    cond = float(np.linalg.norm(vl, ord=2)*np.linalg.norm(vr, ord=2))
    if (not np.isrealobj(vl) or not np.isrealobj(vr)
            or not np.allclose(vl @ vr.T, np.eye(len(group)), atol=1.e-9, rtol=0.)
            or not cond < 1.e6):
        raise RuntimeError('ill-conditioned EOM-CCSD(2) root space')
    if not (left <= 1.e-8 and right <= 1.e-8 and cond*(left+right) < 1.e-7):
        raise RuntimeError('EOM-CCSD(2) residual too large for response')
    return (group, gap, float(w[sub].mean()), tuple(zip(vl, vr)), right, left, cond,
            float(np.ptp(w[sub])))


def _response(data, mf, active, t, eri, sector, pairs, gradient, z_tol, xp):
    bar, finish, convert = relax._contractor(data, mf, [active], gradient, xp, restricted=True)
    o = t.shape[0]
    ranges = {'o': slice(0, o), 'v': slice(o, len(active))}

    def add(key, value, first):
        p, q, r, s = (ranges[k] for k in key)
        start = p.start+first
        bar.add(0, slice(start, start+len(value)), q, 0, r, s, convert(value))

    oo, vv = densities(sector, t, eri, pairs, add, xp)
    xs, de, ev = finish()
    del add, finish
    e = eri.fock.diagonal()
    energy = ev + float(e[:o] @ oo.diagonal() + e[o:] @ vv.diagonal())
    d, w, residual, skew = relax._orbital(
        mf, active, np.empty(0, dtype=int), oo, vv, xs[0], z_tol, xp)
    dm = mf.mo_coeff @ d @ mf.mo_coeff.T
    if gradient:
        de = host(de) + relax._separable(mf, dm, d, w, xp)
    else:
        de = None
    return host(mf.make_rdm1()+dm), de, energy, residual, skew


@dataclass(frozen=True)
class _Problem:
    """Shared eigenspace with one response per ordered bra/ket functional."""
    indices: tuple
    gap: float
    spread: float
    pairs: tuple
    right_residual: float
    left_residual: float
    evaluate: Callable
    assemble: Callable

    def centroid(self):
        return self.assemble(self.evaluate(self.pairs), self.evaluate(()))


def kernel(mf, sector='EE', index=0, *, frozen=None, density_fit=False, auxbasis=None,
           backend='gpu', gradient=True, origin=(0., 0., 0.), group_degenerate=False,
           degeneracy_tol=1.e-7, z_tol=1.e-9, max_cycle=150):
    """Differentiate a real canonical RHF EOM-CCSD(2) state in atomic units.

    Select a zero-based low singlet EE, IP or EA eigenvalue. For a complete
    unresolved group set group_degenerate=True for its centroid. The solver
    includes a buffer root if one exists. Use gradient=False for the relaxed
    AO density and dipole only. The origin is a point in bohr, 'charge' or
    'mass'. SCF and correlation fits are independent.

    The GPU backend uses the paired iterative EOMCCSD2 solver. The CPU
    backend diagonalizes a small PySCF Jacobian (at most 1200 columns).
    Both use analytic amplitude and RHF response. The conventional AO
    two-body derivative contractor runs on the host in either backend.
    """
    return _prepare(mf, sector, index, frozen, density_fit, auxbasis, backend, gradient,
                    origin, group_degenerate, degeneracy_tol, z_tol, max_cycle).centroid()


def _prepare(mf, sector, index, frozen, density_fit, auxbasis, backend, gradient,
             origin, group_degenerate, degeneracy_tol, z_tol, max_cycle):
    if not isinstance(sector, str) or sector.upper() not in ('EE', 'IP', 'EA'):
        raise ValueError('sector must be EE, IP or EA')
    sector = sector.upper()
    if not isinstance(backend, str) or backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if not all(isinstance(x, (bool, np.bool_)) for x in
               (density_fit, gradient, group_degenerate)):
        raise ValueError('density_fit, gradient and group_degenerate must be booleans')
    if auxbasis is not None and not density_fit:
        raise ValueError('specifying an auxiliary basis requires density_fit=True')
    if not all(isinstance(x, Real) and not isinstance(x, bool)
               and np.isfinite(x) and x > 0 for x in (degeneracy_tol, z_tol)):
        raise ValueError('use positive finite tolerances')
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    mask = _validate(mf, frozen, density_fit, gradient)
    active = np.flatnonzero(mask)
    mol = mf.mol
    n = mol.nelectron
    o = int(mask[:n//2].sum())
    dim = _dimension(sector, o, len(active)-o)
    if not isinstance(index, Integral) or isinstance(index, bool) or not 0 <= index < dim:
        raise ValueError('use a zero-based index in the active EOM space')
    point = gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('use a finite origin in bohr')
    gpu = getattr(mf, 'device', 'cpu') == 'gpu'
    cpu = mf.to_cpu() if gpu else mf
    if backend == 'cpu':
        xp = np
        mf = cpu
        t, corr, integrals, fit, solve = _host(mf, sector, frozen, density_fit, auxbasis, dim)
    else:
        import cupy as xp
        if not gpu:
            mf = mf.to_gpu()
        t, corr, integrals, fit, solve = _device(mf, sector, frozen, density_fit,
                                                auxbasis, max_cycle)
    indices, gap, omega, pairs, rn, ln, cond, spread = _select(
        solve, dim, index, group_degenerate, degeneracy_tol)
    eri = integrals()
    del integrals, solve
    if not bool(xp.allclose(eri.fock, xp.diag(xp.asarray(mf.mo_energy)[active]),
                            atol=1.e-7, rtol=0.)):
        raise ValueError('inconsistent EOM and RHF Fock matrices')
    data = SimpleNamespace(mol=mol, _scf=cpu, get_frozen_mask=lambda: mask, with_df=fit)
    with mol.with_common_orig(point):
        position = mol.intor_symmetric('int1e_r', comp=3)
    nuclear = mol.atom_charges() @ (mol.atom_coords()-point)
    overlap = mol.intor_symmetric('int1e_ovlp')

    def evaluate(vectors, diagonal=True):
        # Every call includes the MP2 reference. An off-diagonal
        # L_i.J.R_j has zero energy and particle number of its own.
        norm = int(bool(vectors) and diagonal)
        shift = norm*omega
        count = n+norm*{'EE': 0, 'IP': -1, 'EA': 1}[sector]
        dm, de, e, residual, skew = _response(data, mf, active, t, eri, sector, vectors,
                                              gradient, z_tol, xp)
        error = abs(e-corr-shift)
        if not error <= 1.e-7 or not abs(np.sum(overlap*dm)-count) <= 1.e-7:
            raise ArithmeticError('EOM-CCSD(2) energy or electron-count reconstruction failed')
        if not skew <= 1.e-7:
            raise ArithmeticError(f'EOM-CCSD(2) orbital residual {skew:.3g} Eh')
        if gradient and not np.isfinite(de).all():
            raise ArithmeticError('nonfinite nuclear derivative')
        return dm, nuclear-np.einsum('xpq,pq->x', position, dm), de, error, residual, skew

    def assemble(state, reference):
        dm, mu, de, err, z, skew = state
        ref, mu0, de0, err0, z0, skew0 = reference
        return Result(sector, indices, gap, float(cpu.e_tot)+corr+omega, omega, point,
                      dm, mu, de, ref, mu0, de0, max(err, err0), max(rn, ln), max(z, z0),
                      max(skew, skew0), mol.copy(), backend, bool(density_fit),
                      getattr(mf, 'with_df', None) is not None, 'solver', rn, ln, cond)

    return _Problem(indices, gap, spread, pairs, rn, ln, evaluate, assemble)
