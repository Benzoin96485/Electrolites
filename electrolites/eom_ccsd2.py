"""RHF EOM-CCSD(2) with first-order MP2 doubles and zero singles.

Use the full EOM singles and doubles blocks. The MP2 reference is private
so no caller can accidentally reuse it as a converged CCSD state.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Roots:
    """Energies in Eh and full packed host vectors, one row per root."""

    energies: np.ndarray
    vectors: np.ndarray
    converged: np.ndarray


def _check_active_space(mf, frozen):
    """Validate the occupied-first convention before packing IP/EA/EE."""
    occ = mf.mo_occ
    if hasattr(occ, 'get'):
        occ = occ.get()
    occ = np.asarray(occ)
    nocc = mf.mol.nelectron // 2
    if (occ.ndim != 1 or not np.all(occ[:nocc] == 2) or not np.all(occ[nocc:] == 0)):
        raise ValueError('expected doubly occupied RHF orbitals followed by virtuals')
    if frozen is None:
        return
    if isinstance(frozen, (int, np.integer)) and not isinstance(frozen, bool):
        if frozen < 0 or frozen >= nocc:
            raise ValueError('frozen must leave at least one occupied orbital')
        return
    cols = np.asarray(frozen)
    if (cols.ndim != 1 or (cols.size and cols.dtype.kind not in 'iu')
            or np.any(cols < 0) or np.any(cols >= len(occ))
            or len(np.unique(cols)) != len(cols)):
        raise ValueError('expected distinct zero-based frozen MO indices')
    if np.count_nonzero(cols < nocc) == nocc or np.count_nonzero(cols >= nocc) == len(occ)-nocc:
        raise ValueError('frozen must leave active occupied and virtual orbitals')


def _direct_mo_eri(mol, mo):
    """Exact (pq|rs) via Coulomb builds for a small active space.

    The generic (ff|ff) integral launch alone reserves about 37 GB of
    local memory on an A100. As in the direct CASSCF transformation,
    the Coulomb matrix of a symmetric pair density gives one MO pair.
    Use an unfitted J engine even for orbitals obtained with DF-SCF.
    """
    import cupy as cp
    from gpu4pyscf.scf.hf import RHF

    engine = RHF(mol)
    engine.direct_scf_tol = 1e-14
    n = mo.shape[1]
    eri = cp.empty((n, n, n, n))
    p, q = cp.tril_indices(n)
    for start in range(0, len(p), 128):
        a, b = p[start:start+128], q[start:start+128]
        dm = mo.T[a, :, None] * mo.T[b, None, :]
        j = engine.get_j(mol, (dm + dm.transpose(0, 2, 1)) * .5, hermi=1)
        eri[a, b] = eri[b, a] = mo.T @ j @ mo
    return eri


def _reference(mf, frozen, density_fit, auxbasis):
    import cupy as cp
    from gpu4pyscf.cc import ccsd_incore
    from electrolites import fastccsd, fastmp2
    from electrolites.ccsd_t import _fock_mo
    from electrolites.dfccsd import DFCCSD

    if density_fit:
        mc = DFCCSD(mf, frozen=frozen, auxbasis=auxbasis)
    else:
        mc = ccsd_incore.CCSD(mf, frozen=frozen)
    no = int(mc.nocc)
    nv = int(mc.nmo)-no
    if no < 1 or nv < 1:
        raise ValueError('EOM-CCSD(2) requires active occupied and virtual MOs')
    mo = cp.asarray(mc.mo_coeff)[:, cp.asarray(mc.get_frozen_mask())]
    fock = _fock_mo(mc, mo)
    eps = fock.diagonal()
    if (not bool(cp.all(cp.isfinite(fock)))
            or float(cp.max(abs(fock - cp.diag(eps)))) > 1e-5):
        raise ValueError('EOM-CCSD(2) requires canonical RHF orbitals')
    d = eps[:no, None] - eps[None, no:]
    if float(d.max()) >= -1e-10:
        raise ValueError('EOM-CCSD(2) requires a positive occupied-virtual gap')
    o, v = slice(0, no), slice(no, no+nv)
    if density_fit:
        ovov = mc._build_df().mo4(o, v, o, v)
    elif (mc.mol._bas[:, 1].max() >= 3
          and 8 * (no + nv)**4 <= min(256 << 20, .08 * fastccsd._avail())):
        mc._eom_mo_eri = _direct_mo_eri(mc.mol, mo)
        ovov = mc._eom_mo_eri[o, v, o, v]
    else:
        ovov = cp.asarray(fastmp2.get_int4c2e_ovov(mc.mol, mo[:, :no], mo[:, no:]))
    v = ovov.reshape(no, nv, no, nv).transpose(0, 2, 1, 3)
    t2 = cp.empty(v.shape)
    # Bound the denominator workspace to one occupied slice.
    for i in range(no):
        t2[i] = v[i] / (d[i, :, None] + d[:, None, :])
    mc.e_corr = float(2*cp.vdot(t2, v) - cp.vdot(t2, v.swapaxes(2, 3)))
    mc.t1, mc.t2 = cp.zeros((no, nv)), t2
    return mc


class EOMCCSD2:
    """Reuse one MP2 reference for IP, EA and singlet EE calculations.

    A GPU is required. Pass an RHF object from PySCF or GPU4PySCF.
    The returned energy differences and MP2 correlation energy are in Eh.
    """

    def __init__(self, mf, frozen=None, *, density_fit=False, auxbasis=None):
        if (not mf.istype('RHF') or mf.istype('ROHF') or mf.istype('KohnShamDFT')
                or mf.mol.spin != 0):
            raise NotImplementedError('EOM-CCSD(2) requires closed-shell RHF')
        if not mf.converged:
            raise RuntimeError('converge RHF before EOM-CCSD(2)')
        if np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError('EOM-CCSD(2) requires real orbitals')
        if auxbasis is not None and not density_fit:
            raise ValueError('specifying an auxiliary basis requires density_fit=True')
        _check_active_space(mf, frozen)
        from electrolites.eom_gpu import _on_pool
        self._cc = _on_pool(_reference)(mf, frozen, density_fit, auxbasis)
        self.e_corr = self._cc.e_corr

    def solve(self, sector='EE', nroots=1, *, conv_tol=1e-12, max_cycle=150):
        """Return low right eigenpairs. EE is restricted to singlets.

        The EA and IP spaces include satellite states with small or zero
        one-particle or one-hole weight. Check the convergence flags.
        """
        from electrolites import eom_gpu
        methods = {'IP': eom_gpu.EOMIP, 'EA': eom_gpu.EOMEA,
                   'EE': eom_gpu.EOMEESinglet}
        if not isinstance(sector, str) or sector.upper() not in methods:
            raise ValueError('sector must be IP, EA or EE')
        obj = methods[sector.upper()](self._cc)
        for x in (nroots, max_cycle):
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
                raise ValueError('nroots and max_cycle must be positive integers')
        if nroots > obj.vector_size():
            raise ValueError('more roots requested than the sector dimension')
        if isinstance(conv_tol, bool) or not np.isfinite(conv_tol) or conv_tol <= 0:
            raise ValueError('conv_tol must be finite and positive')
        obj.conv_tol, obj.max_cycle = conv_tol, max_cycle
        e, v = obj.kernel(nroots=nroots)
        return Roots(np.atleast_1d(e), np.atleast_2d(v), np.atleast_1d(obj.converged))
