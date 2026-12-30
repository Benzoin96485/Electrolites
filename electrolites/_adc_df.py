"""GPU correlation-integral fit for restricted and unrestricted ADC(2).

PySCF's ADC equations request ovvv by occupied slices and a contraction
with vvvv when the corresponding dense blocks are absent. Only our private
device namespaces use the callbacks below. Both use DF-UCCSD's GPU factors,
including its Coulomb metric, pair order and blocked particle ladder.
"""
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import cupy as cp
import numpy as np
from pyscf.lib import logger


@dataclass(frozen=True)
class _Fit:
    mol: object
    auxmol: object

    @property
    def auxbasis(self):
        return self.auxmol.basis


def density_fit(self, auxbasis=None, with_df=None):
    """Fit ADC correlation integrals, independently of the HF reference.

    Set the PySCF auxiliary basis name or basis specification, or omit it
    for make_auxbasis(mol, mp2fit=True). This resets the previous solution
    and returns self. Supplied SCF orbitals and energies are unchanged.
    External DF objects and precomputed integrals are unsupported.
    """
    from pyscf import df

    if with_df is not None:
        raise NotImplementedError('pass auxbasis instead of a prebuilt ADC fit')
    if auxbasis is not None and (not isinstance(auxbasis, (str, dict, list, tuple))
                                 or not auxbasis):
        raise ValueError('expected a PySCF auxiliary basis specification')
    # Choosing a basis on a CPU-only host must not initialize GPU4PySCF.
    # The integral driver is loaded lazily in build().
    if auxbasis is None:
        auxbasis = df.make_auxbasis(self.mol, mp2fit=True)
    auxmol = df.make_auxmol(self.mol, auxbasis)
    if auxmol.nao < 1:
        raise ValueError('ADC auxiliary basis is empty')
    self._clear()
    self.with_df = _Fit(self.mol, auxmol)
    return self


def check_fit(adc):
    fit = adc.with_df
    if fit is not None and (not isinstance(fit, _Fit) or fit.mol is not adc.mol):
        raise NotImplementedError('use solver.density_fit(auxbasis) for GPU ADC')


@dataclass(frozen=True)
class _Spin:
    """Pair-block handle in place of PySCF's auxiliary-first arrays."""
    ints: object
    spin: int


def calculate_chunk_size(adc):
    from .dfuccsd import _oblk

    no = int(np.max(adc._nocc))
    nv = int(np.max(adc._nvir))
    return _oblk(no, nv, nv)


def get_ovvv_df(adc, ov, vv, start, size):
    """(i a|b c) with the final pair expanded, also for mixed spins."""
    return ov.ints.ovvv(ov.spin, vv.spin, start, start + size)


get_ovvv_spin_df = get_ovvv_df


def contract_ladder(adc, tau, vv):
    """sum_ef tau_ijef (ae|bf), in the spatial or spin-orbital basis."""
    x, y = vv if isinstance(vv, tuple) else (vv, vv)
    return x.ints.ladder(tau, x.spin, y.spin)


def build(adc):
    """Build up through two virtual indices. Generate larger blocks as needed."""
    from gpu4pyscf.df.int3c2e_bdiv import LMAX, L_AUX_MAX
    from .dfuccsd import _UInts, _avail

    check_fit(adc)
    mol, auxmol = adc.mol, adc.with_df.auxmol
    if mol.omega or auxmol.omega:
        raise NotImplementedError('DF-ADC requires the full Coulomb operator')
    for basis, limit in ((mol, LMAX), (auxmol, L_AUX_MAX)):
        if max(basis.bas_angular(i) for i in range(basis.nbas)) > limit:
            raise NotImplementedError('angular momentum exceeds the GPU DF integral limit')

    restricted = np.isscalar(adc._nocc)
    coeff = (adc.mo_coeff,) if restricted else adc.mo_coeff
    occ = (adc._nocc,) if restricted else adc._nocc
    with_vv = adc.method_type.lower() != 'ip' or not adc.approx_trans_moments
    # The metric and raw MO transform each need additional work buffers.
    pairs = max(c.shape[1] * (c.shape[1] if with_vv else i)
                for c, i in zip(coeff, occ))
    if 8 * max(auxmol.nao**2, pairs * auxmol.nao_cart()) > .4 * _avail():
        raise MemoryError('DF-ADC metric or MO transform exceeds device budget')
    ints = _UInts(mol, auxmol, coeff, occ, with_vv=with_vv)
    ints.ri = None  # Release metric, factorization and AO optimizer before sigma.
    if not ints.naux or not all(isinstance(x, cp.ndarray) and bool(cp.isfinite(x).all())
                                for blocks in ints.B for x in blocks.values()):
        raise ArithmeticError('DF-ADC requires finite GPU factors of positive rank')
    logger.info(adc, 'ADC(2) correlation fit: %d auxiliary functions, rank %d',
                auxmol.nao, ints.naux)
    eris = SimpleNamespace(vvvv=None, vvvv_p=None, VVVV_p=None, vVvV_p=None,
                           VvVv_p=None, naux=ints.naux)
    labels = ('ov',) if restricted else ('ov', 'OV')
    for p, (o, v) in enumerate(labels):
        # The handle carries both ov and vv, in the same auxiliary basis.
        spin = _Spin(ints, p) if with_vv else None
        setattr(eris, 'L'+o+v, spin)
        setattr(eris, 'L'+v+v, spin)
    for p, q in product(range(len(labels)), repeat=2):
        o, v = labels[p]
        s, t = labels[q]
        if p <= q:
            setattr(eris, o+o+s+s, ints.block(o+o+s+s))
        setattr(eris, o+v+s+s, ints.block(o+v+s+s))
        setattr(eris, o+v+t+s, ints.block(o+v+t+s))
        setattr(eris, o+o+t+t, ints.block(o+o+t+t) if with_vv else None)
        setattr(eris, o+v+t+t, None)
    return eris
