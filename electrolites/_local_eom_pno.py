"""Reconstruct an RHF EOM reference from Electrolites DLPNO-CCSD amplitudes."""
from dataclasses import dataclass

import numpy as np
from pyscf import df, lib
from pyscf.cc import ccsd, dfccsd

from ._local_eom_space import LocalSpace, _array, _matrix, _rotate, _sector, full_space


@dataclass(frozen=True)
class BackTransformed:
    """Frozen T amplitudes and the original strong-pair subspaces.

    cc is a fitted integral provider with the reconstructed T1 and T2.
    It is deliberately left unconverged as a canonical CCSD calculation.
    e_reference excludes all additive local-correlation corrections.
    """
    cc: object
    occupied: np.ndarray
    blocks: tuple
    strong: np.ndarray
    represented: np.ndarray
    missing: str
    e_reference: float
    e_corrected: float

    def local_space(self, sector):
        """Use strong-pair PNOs in IP, diagonal-pair PNOs in EA."""
        sector = _sector(sector)
        n = len(self.occupied)
        blocks = self.blocks if sector == 'IP' else self.blocks[::n+1]
        return LocalSpace(sector, self.occupied, blocks)

    def full_space(self, sector):
        """Use all active MOs for a bt-PNO calculation."""
        return full_space(self.cc, sector)


def _reference_ov(cc, tile=None):
    """Read the Fock and the three-index occupied-virtual factor only."""
    eris = ccsd._ChemistsERIs()._common_init_(cc)
    co, cv = np.split(eris.mo_coeff, [cc.nocc], axis=1)
    shape = (cc.nocc, cv.shape[1])
    b = np.empty((cc.with_df.get_naoaux(), *shape))
    end = 0
    for block in cc.with_df.loop(blksize=tile):
        first, end = end, end+len(block)
        b[first:end] = co.T @ lib.unpack_tril(block) @ cv
    if end != len(b):
        raise RuntimeError('incomplete RI factors for reconstructed reference')
    return eris, b


def _reference_eris(cc):
    """Only the Fock and (ia|jb) enter MP2 fill and the reference energy."""
    eris, b = _reference_ov(cc)
    shape = b.shape[1:]
    b = b.reshape(len(b), -1)
    eris.ovov = (b.T @ b).reshape(shape+shape)
    eris.ovvo = eris.ovov.swapaxes(2, 3)
    return eris


def _validate_fragments(s):
    """Ordinary multilevel pair thresholds preserve the CCSD equations."""
    plan = getattr(s, 'fragment_plan', None)
    if plan is not None:
        from .dlpno.fragments import FragmentPlan
        if (type(plan) is not FragmentPlan or plan.subsystem is not None or plan.weak_only
                or not hasattr(plan, 'lmo_fragments')):
            raise ValueError('expected standard CCSD fragment thresholds')


def _inputs(solver):
    """Common validation, orbital maps and fitted integral provider."""
    from .dlpno.ref_rhf import RefDLPNO

    s = getattr(solver, 'solver', solver)
    if not isinstance(s, RefDLPNO) or 'ccsd' not in s.e or not hasattr(s, 'T1'):
        raise ValueError('expected a completed restricted DLPNO-CCSD calculation')
    mf = s.mf.to_cpu() if getattr(s.mf, 'device', None) == 'gpu' else s.mf
    occ = _array(mf.mo_occ, 'MO occupations')
    if not mf.converged or occ.ndim != 1 or not np.isin(occ, [0., 2.]).all():
        raise ValueError('back-transformation requires a converged RHF reference')
    _validate_fragments(s)
    orb, n = s.orb, s.n
    nc = orb.ncore
    mo = _array(mf.mo_coeff, 'MO coefficients')
    if not np.array_equal(occ[:nc+n], np.full(nc+n, 2.)) or np.any(occ[nc+n:]):
        raise ValueError('expected the occupied RHF orbitals first')
    u = _matrix(mo[:, nc:nc+n].T @ orb.S @ orb.C_lmo, n, 'LMOs')
    v = mo[:, nc+n:]
    pao = v.T @ orb.S @ orb.C_pao
    strong = np.zeros((n, n), dtype=bool)
    represented = np.zeros_like(strong)
    for p, (i, j) in enumerate(s.pl.pairs):
        represented[i, j], strong[i, j] = True, s.strong[p]
    if not np.array_equal(strong, strong.T) or not strong.diagonal().all():
        raise ValueError('expected symmetric strong pairs including every diagonal')

    # Fit the CC integrals separately even if SCF used another auxiliary basis.
    aux = s.auxmol.basis
    cc = dfccsd.DFCCSD(mf, frozen=nc)
    cc.with_df = df.DF(mf.mol)
    cc.with_df.auxbasis = aux
    return s, cc, u, pao, strong, represented


def _strong_pairs(s, pao, strong):
    """Yield each independent strong pair in the original virtual frame."""
    for p, (i, j) in enumerate(s.pl.pairs):
        if i > j or not strong[i, j]:
            continue
        raw = pao[:, s.pao[p]] @ _array(s.X[p], 'PNO coefficients')
        # A QR changes the frame only. Use the original columns when
        # converting the stored amplitudes, which are in that frame.
        if not np.allclose(raw.T @ raw, np.eye(raw.shape[1]), atol=2e-6, rtol=0):
            raise ValueError('PNOs are outside the active virtual space')
        yield i, j, raw, _array(s.T[p], 'pair amplitudes')


def _device(mf):
    """Host reference and its GPU copy, both with the full one-electron operator.

    A reaction field enters the core Hamiltonian. The conversion alone
    leaves an operator set on the host object without a device array.
    """
    if getattr(mf, 'with_solvent', None) is not None:
        from .dlpno_pcm import _reference
        mf = _reference(mf)[0]
    new = mf.to_gpu()
    if 'get_hcore' in vars(mf):
        import cupy as cp
        h = cp.asarray(mf.get_hcore())
        new.get_hcore = lambda *args: h
    return mf, new


def back_transform(solver, *, missing='mp2', backend='cpu'):
    """Convert a finished restricted DLPNO-CCSD solver to a fitted EOM reference.

    A DLPNO_CCSD_T driver or its solver is accepted. Strong pairs use the
    stored CC amplitudes. 'mp2' fills weak and eliminated pairs with full
    RI-MP2 in the LMO basis. 'zero' omits those pairs. No change is made
    to the ground-state solver. The reconstruction uses host arrays. The
    subsequent EOM contractions use PySCF or Electrolites DFCCSD.
    """
    if backend not in ('cpu', 'gpu') or missing not in ('mp2', 'zero'):
        raise ValueError("backend must be 'cpu' or 'gpu', missing 'mp2' or 'zero'")
    s, cc, u, pao, strong, represented = _inputs(solver)
    n, nv = len(u), len(pao)
    mf = cc._scf
    eris = _reference_eris(cc)
    t1 = np.empty((n, nv))
    if missing == 'mp2' and not strong.all():
        t2 = _rotate(cc.init_amps(eris)[2], u)
    else:
        t2 = np.zeros((n, n, nv, nv))
    blocks = [np.empty((nv, 0))] * (n*n)
    for i, j, raw, amplitudes in _strong_pairs(s, pao, strong):
        blocks[i*n+j] = blocks[j*n+i] = np.linalg.qr(raw)[0]
        a = raw @ amplitudes @ raw.T
        if i == j:
            a = (a + a.T) * .5
            t1[i] = raw @ _array(s.T1[i], 'singles')
        t2[i, j], t2[j, i] = a, a.T
    t1 = u @ t1
    t2 = np.ascontiguousarray(_rotate(t2, u.T))
    e_hf = float(mf.e_tot)
    e_corr = float(cc.energy(t1, t2, eris))
    if not np.isfinite(e_corr):
        raise RuntimeError('nonfinite reconstructed reference energy')
    if backend == 'gpu':
        from .dfccsd import DFCCSD
        mf, device = _device(mf)
        cc = DFCCSD(device, frozen=cc.frozen, auxbasis=cc.with_df.auxbasis)
        cc._scf = mf
        cc._build_df()
    cc.t1, cc.t2 = t1, t2
    cc.e_hf, cc.e_corr = e_hf, e_corr
    cc.conv_tol_normt, cc.max_cycle = 1e-10, 100
    return BackTransformed(cc, u, tuple(blocks), strong, represented, missing,
                           e_hf + e_corr, e_hf + float(s.e['ccsd']))
