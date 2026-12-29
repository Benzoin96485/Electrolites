"""Analytic gradients and relaxed one-particle densities of DF-EOM-SF-CCSD.

The total energy includes the reference CCSD energy. See
docs/M3_UEOM_SF_GRAD.md for the spin convention and validation.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ._ueom_sf_left import _slices


__all__ = ['Result', 'kernel', 'from_pairs']


@dataclass(frozen=True)
class Result:
    """One isolated state. Energies in Eh and gradients in Eh/Bohr.

    The alpha and beta dm1 blocks use the full MO basis of the CC object,
    including all frozen occupied orbitals. gap is the nearest separation
    in the supplied spin sector. gradient is None for density_only=True.
    density_error is the signed reconstruction error in E_corr + excitation.
    """

    index: int
    delta_ms: int
    excitation: float
    energy: float
    gradient: np.ndarray | None
    dm1: tuple
    density_error: float
    gap: float
    right_residual: float
    left_residual: float


def _options(index, z_tol, gap_tol, density_only):
    if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
        raise ValueError('index must be a nonnegative integer')
    if not isinstance(density_only, (bool, np.bool_)):
        raise ValueError('density_only must be boolean')
    if not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v) and v > 0
               for v in (z_tol, gap_tol)):
        raise ValueError('z_tol and gap_tol must be finite and positive')


def _gap(p, index, gap_tol):
    if index >= len(p.energies):
        raise ValueError('index lies outside the computed spin-flip roots')
    # Spin-free nuclear displacements cannot mix opposite M_s sectors.
    other = p.delta_ms == p.delta_ms[index]
    other[index] = False
    gap = float(np.min(abs(p.energies[other] - p.energies[index]), initial=np.inf))
    if gap <= gap_tol:
        raise ValueError('spin-flip gradients require an isolated root in the selected sector')
    return gap


def _separated(a, b, label):
    if np.min(abs(a[:, None]-b), initial=np.inf) < 1e-9:
        raise ValueError(f'degenerate {label} orbital energies in spin-flip response')


def _orbitals(mc):
    """Check the orbital denominators and consistency with the fitted basis."""
    import cupy as cp

    mf = mc._gscf
    masks = mc.get_frozen_mask()
    for spin, (mask, occ, t) in enumerate(zip(masks, mc.mo_occ, mc.t1)):
        no = int(occ.sum())
        if (no != mc.mol.nelec[spin]
                or t.shape != (mask[:no].sum(), len(occ)-no)):
            raise ValueError('inconsistent frozen space or HF occupations')
        c = cp.asarray(mc.mo_coeff[spin])
        f = c.T @ mc._fao[spin] @ c
        m = cp.asarray(mask)
        if mc._eris is not None:
            cached = (mc._eris.focka, mc._eris.fockb)[spin]
            if not cp.allclose(f[m][:, m], cached, atol=1e-9, rtol=0):
                raise ValueError('inconsistent active space and cached Fock matrix')
        if mc.reference == 'UHF':
            e = cp.asnumpy(mf.mo_energy[spin])
            if (not cp.allclose(c, mf.mo_coeff[spin], atol=1e-9, rtol=0)
                    or not np.allclose(cp.asnumpy(f), np.diag(e), atol=1e-5, rtol=0)):
                raise ValueError('use converged canonical UHF orbitals')
            _separated(e[:no], e[no:], 'occupied and virtual')
            _separated(e[~mask], e[:no][mask[:no]], 'frozen and active occupied')

    if mc.reference == 'ROHF':
        from .dfromp2 import _ordered

        c, _, nd, ns = _ordered(mf)
        fa, fb = (cp.asnumpy(c.T @ f @ c) for f in mc._fao)
        vd = np.s_[nd+ns:, :nd]
        if any(np.max(abs(b), initial=0.) > 1e-5 for b in
               (fa[vd] + fb[vd], fa[nd+ns:, nd:nd+ns], fb[nd:nd+ns, :nd])):
            raise ValueError('use a stationary high-spin ROHF reference')
        if mc.frozen:
            core = int(mc.frozen)
            fc = .5*(fa[:nd, :nd]+fb[:nd, :nd])
            if not np.allclose(fc, np.diag(np.diag(fc)), atol=1e-6, rtol=0):
                raise ValueError('use canonical ROHF doubly occupied orbitals for a frozen core')
            _separated(fc.diagonal()[:core], fc.diagonal()[core:], 'frozen and active occupied')


def _reference(cc):
    from pyscf import gto
    from .dfuccsd import DFUCCSD
    from .eom_charged_grad import _reference as checked_reference

    if not isinstance(cc, DFUCCSD):
        raise TypeError('spin-flip gradients require Electrolites DFUCCSD')
    mc, _, _ = checked_reference(cc)
    mf = mc._gscf
    if (hasattr(mc.mol, 'lattice_vectors') or mc.mol.has_ecp()
            or np.any(mc.mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)
            or getattr(mc, 'cc2', False) or getattr(mf, 'disp', None)
            or getattr(mc.mol, 'pseudo', None) or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None or getattr(mf, 'only_dfj', False)
            or hasattr(mf, 'field_components')):
        raise NotImplementedError(
            'use nonrelativistic all-electron molecular HF and CCSD with point nuclei in vacuum')
    _orbitals(mc)
    return mc


def _verify(mc, p):
    """Check reused right and left roots against the current Jacobian."""
    from ._ueom_sf_left import _residuals
    from .ueom_sf_density import _validate

    _validate(mc.t1, p)
    eom = mc.EOMEESpinFlip()
    imds = eom.make_imds()
    return (_residuals(eom, imds, p.energies, p.right, False, 2.e-9),
            _residuals(eom, imds, p.energies, p.left, True, 1.e-8))


def _run(mc, pairs, index, z_tol, gap_tol, density_only, verify):
    import cupy as cp
    from pyscf.grad.rhf import grad_nuc
    from . import dfuccsd_grad, eom_gpu
    from ._ueom_sf_response import density

    rn, ln = (eom_gpu._on_pool(_verify)(mc, pairs) if verify else
              (pairs.right_residual, pairs.left_residual))
    gap = _gap(pairs, index, gap_tol)
    omega, delta = float(pairs.energies[index]), int(pairs.delta_ms[index])
    build = eom_gpu._on_pool(density)(mc, pairs.right[index], pairs.left[index], omega)
    prel, de = dfuccsd_grad.grad_elec(mc, z_tol=z_tol, _density=eom_gpu._on_pool(build),
                                      _density_only=density_only)
    gradient = None if density_only else de + grad_nuc(mc.mol)
    if gradient is not None and not np.isfinite(gradient).all():
        raise RuntimeError('nonfinite spin-flip gradient')
    dm1 = tuple(cp.asnumpy(d) + np.diag(o) for d, o in zip(prel, mc.mo_occ))
    for s, block in enumerate(dm1):
        expected = mc.mol.nelec[s] + (1-2*s)*delta
        if not np.isfinite(block).all() or abs(block.trace()-expected) > 1.e-7:
            raise RuntimeError('incorrect relaxed spin-flip particle number')
    error = float(mc._grad_ecorr - mc.e_corr - omega)
    if not np.isfinite(error) or abs(error) > 1e-5:
        raise RuntimeError(f'SF density reconstruction failed ({error:g} Eh), check convergence')
    return Result(int(index), delta, omega, float(mc.e_tot) + omega, gradient, dm1, error,
                  gap, float(rn[index]), float(ln[index]))


def from_pairs(cc, pairs, index=0, *, z_tol=1e-9, gap_tol=1e-7, density_only=False):
    """Compute the gradient of root index from a current SpinFlipPairs object.

    The zero-based index refers to the order of pairs. The gap test only
    covers roots of the same spin direction within those supplied.
    """
    _options(index, z_tol, gap_tol, density_only)
    return _run(_reference(cc), pairs, index, z_tol, gap_tol, density_only, True)


def kernel(cc, index=0, *, delta_ms=-1, nroots=None, conv_tol=1e-12,
           z_tol=1e-9, gap_tol=1e-7, density_only=False):
    """Solve for one isolated SF root and its analytic energy derivative.

    delta_ms=-1 lowers and +1 raises the spin projection. By default the
    search includes the next root when available. Set density_only=True
    to skip nuclear derivative integrals and obtain the relaxed density.
    """
    _options(index, z_tol, gap_tol, density_only)
    if (not isinstance(delta_ms, Integral) or isinstance(delta_ms, bool)
            or delta_ms not in (-1, 1)):
        raise ValueError('delta_ms must be -1 or +1')
    mc = _reference(cc)
    if nroots is None:
        nroots = min(index+2, int(_slices(mc.t1, delta_ms)[-1][1].stop))
    if not isinstance(nroots, Integral) or isinstance(nroots, bool) or nroots <= index:
        raise ValueError('nroots must cover index in the requested spin sector')
    pairs = mc.eomsf_pairs(nroots, delta_ms=delta_ms, conv_tol=conv_tol,
                           degeneracy_tol=gap_tol)
    return _run(mc, pairs, index, z_tol, gap_tol, density_only, False)
