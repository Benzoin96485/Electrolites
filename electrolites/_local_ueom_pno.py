"""Map a spatial QRO/ROHF DLPNO reference to unrestricted IP or EA coordinates."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from pyscf import df, lib, scf
from pyscf.cc import dfuccsd

from ._local_eom_pno import _validate_fragments
from ._local_eom_ri_factors import _pair
from ._local_eom_space import _array, _matrix, _rotate, _sector
from ._local_ueom_space import (AttachmentSpace, SpinSpace, _dimensions,
                                _indices, _spin, full_space)


@dataclass(frozen=True)
class BackTransformed:
    """Unrestricted integral provider and spin-resolved strong-pair frames."""
    cc: object
    occupied: tuple
    blocks: dict
    strong: np.ndarray
    missing: str
    e_reference: float
    e_corrected: float

    def local_space(self, spin, *, sector='IP'):
        o, v = _dimensions(self.cc)
        return _space(self, o, v, spin, sector)

    def full_space(self, spin, *, sector='IP'):
        return full_space(self.cc, spin, sector=sector)


def _space(ref, o, v, spin, sector, full=False):
    s = _spin(spin)
    eyes = tuple(map(np.eye, v)) if full else None

    def frame(i, j, t):
        if full:
            return eyes[t]
        return ref.blocks[i, j, t] if ref.strong[i, j] else np.empty((v[t], 0))

    if _sector(sector) == 'EA':
        frames = [(frame(i, i, s),) for i in range(o[s])]
        frames.extend((frame(i, i, s), frame(i, i, 1-s)) for i in range(o[1-s]))
        return AttachmentSpace(spin, ref.occupied, v, tuple(frames))
    frames = tuple(frame(i, j, s if same else 1-s) for i, j, same in _indices(o[s], o[1-s]))
    return SpinSpace(spin, ref.occupied, v, frames)


def _reference(s, *, reuse_fock=False):
    """Keep the determinant. Rotate the active occupied and virtual blocks."""
    mf = scf.UHF(s.mol)
    if getattr(s.mf, 'with_df', None) is not None:
        mf = mf.density_fit(auxbasis=s.mf.with_df.auxbasis)
    c = _array(s.C_ref, 'QRO/ROHF orbitals')
    mo, occ, energy = [], [], []
    for f, n in zip((s.Fa_ao, s.Fb_ao), (s.n, s.nda)):
        fm = c.T @ f @ c
        rot = np.eye(len(fm))
        no = n+s.ncore
        for sl in (slice(s.ncore, no), slice(no, None)):
            rot[sl, sl] = np.linalg.eigh(fm[sl, sl])[1]
        mo.append(c @ rot)
        occ.append((np.arange(len(fm)) < no).astype(float))
        energy.append(np.diag(rot.T @ fm @ rot))
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = map(np.asarray, (mo, occ, energy))
    if reuse_fock:
        # Check the rotated density using the same AO potential as the
        # ground solver. Rebuilding J/K here can retain a fresh AO ERI.
        h = _array(s.mf.get_hcore(), 'core Hamiltonian')
        vhf = np.stack((s.Fa_ao, s.Fb_ao))-h
        mf.e_tot = float(mf.energy_tot(dm=mf.make_rdm1(), h1e=h, vhf=vhf))
    else:
        mf.e_tot = float(mf.energy_tot(dm=mf.make_rdm1()))
    if abs(mf.e_tot-s.e_ref) > 1e-7:
        raise ValueError('cannot reproduce the DLPNO reference determinant energy')
    return mf


def _frames(s, mo):
    """The beta virtual space includes the SOMOs retained by each domain."""
    orb = s.orb
    occupied, virt = [], []
    for c, n in zip(mo, (s.n, s.nda)):
        ov = c.T @ orb.S
        active = ov[s.ncore:s.ncore+n] @ orb.C_lmo[:, :n]
        occupied.append(_matrix(active, n, 'spin LMOs'))
        virt.append(ov[s.ncore+n:])
    frames, ortho = {}, {}
    for p, (i, j) in enumerate(s.pl.pairs):
        if i > j or not s.strong[p]:
            continue
        pao = orb.C_pao[:, s.pao[p]]
        beta = np.column_stack((pao, orb.C_lmo[:, s._somos(p)]))
        for t, (domain, x) in enumerate(((pao, s.Xa[p]), (beta, s.Xb[p]))):
            raw = virt[t] @ domain @ _array(x, 'spin PNO coefficients')
            if not np.allclose(raw.T @ raw, np.eye(raw.shape[1]), atol=2e-6, rtol=0):
                raise ValueError('PNOs are outside the active spin virtual space')
            frames[i, j, t] = frames[j, i, t] = raw
            ortho[i, j, t] = ortho[j, i, t] = np.linalg.qr(raw)[0]
    return tuple(occupied), frames, ortho


def _ov_factors(cc, tile=None, fock=None):
    """Read spin Fock matrices and canonical occupied-virtual RI factors."""
    if fock is None:
        mf = cc._scf
        dm = mf.make_rdm1(cc.mo_coeff, cc.mo_occ)
        fock = mf.get_fock(dm=dm, vhf=mf.get_veff(cc.mol, dm))
    mo = [c[:, mask] for c, mask in zip(cc.mo_coeff, cc.get_frozen_mask())]
    fa, fb = [c.T @ f @ c for c, f in zip(mo, fock)]
    naux = cc.with_df.get_naoaux()
    factors = [np.empty((naux, n, c.shape[1]-n)) for n, c in zip(cc.nocc, mo)]
    end = 0
    for block in cc.with_df.loop(blksize=tile):
        first, end = end, end+len(block)
        a = lib.unpack_tril(block)
        for b, c, n in zip(factors, mo, cc.nocc):
            b[first:end] = c[:, :n].T @ a @ c[:, n:]
    if end != naux:
        raise RuntimeError('incomplete DF three-index tensor')
    return (fa, fb), tuple(factors)


def _ov_eris(cc):
    """Only the three ov/ov spin blocks needed by UMP2 and the UCCSD energy."""
    (fa, fb), (x, y) = _ov_factors(cc)
    return SimpleNamespace(focka=fa, fockb=fb, mo_energy=(fa.diagonal(), fb.diagonal()),
                           ovov=_pair(x, x), ovOV=_pair(x, y), OVOV=_pair(y, y))


def _inputs(solver, *, reuse_fock=False):
    """Common frozen open-shell determinant, spin frames and singles."""
    from .dlpno.ref_uhf import RefUDLPNO

    s = getattr(solver, 'solver', solver)
    if (not isinstance(s, RefUDLPNO) or 'ccsd' not in s.e or not hasattr(s, 'T1')
            or not s.mf.converged or s.nda < 1):
        raise ValueError('expected a completed open-shell DLPNO-CCSD calculation')
    _validate_fragments(s)
    mf = _reference(s, reuse_fock=reuse_fock)
    aux = s.auxmol.basis
    cc = dfuccsd.DFUCCSD(mf, frozen=s.ncore)
    cc.with_df = df.DF(mf.mol)
    cc.with_df.auxbasis = aux
    strong = np.zeros((s.n, s.n), dtype=bool)
    for p, ij in enumerate(s.pl.pairs):
        strong[ij] = s.strong[p]
    if not np.array_equal(strong, strong.T) or not strong.diagonal().all():
        raise ValueError('expected symmetric strong pairs including every diagonal')
    occ, raw, blocks = _frames(s, mf.mo_coeff)
    no = tuple(map(len, occ))
    nv = tuple(c.shape[1]-s.ncore-n for c, n in zip(mf.mo_coeff, no))
    singles = [np.empty((n, v)) for n, v in zip(no, nv)]
    for k, (i, t) in enumerate(s.so):
        sl = s._vslice(s.pl.ij[i, i], t)
        singles[t][i] = raw[i, i, t] @ _array(s.T1[k], 'spin singles')[sl]
    return s, cc, strong, occ, raw, blocks, tuple(singles)


def _amplitudes(s, i, j, t, u):
    p = s.pl.ij[i, j]
    k = (s.so_index[i, t], s.so_index[j, u])
    return _array(s.T2[k], 'spin doubles')[s._vslice(p, t), s._vslice(p, u)]


def back_transform(solver, *, missing='mp2', backend='cpu'):
    """Freeze a real UDLPNO-CCSD determinant and reconstruct spin amplitudes.

    Both ROHF and QRO references use their actual occupied projectors.
    Weak and eliminated pairs are replaced by semicanonical RI-MP2
    doubles or omitted ('zero'). No UHF reoptimization is performed.
    """
    if backend not in ('cpu', 'gpu') or missing not in ('mp2', 'zero'):
        raise ValueError("backend must be 'cpu' or 'gpu', missing 'mp2' or 'zero'")
    s, cc, strong, occ, raw, blocks, singles = _inputs(solver)
    mf = cc._scf
    no, nv = zip(*(x.shape for x in singles))
    eris = _ov_eris(cc)
    t1 = tuple(u @ t for u, t in zip(occ, singles))

    mp = cc.init_amps(eris)[2] if missing == 'mp2' and not strong.all() else None
    doubles = []
    for t, u in ((0, 0), (0, 1), (1, 1)):
        if mp is None:
            d = np.zeros((no[t], no[u], nv[t], nv[u]))
        else:
            d = _rotate(mp[t+u], occ[t], occ[u])
        for i in range(no[t]):
            for j in range(i if t == u else no[u]):
                if not strong[i, j]:
                    continue
                x = _amplitudes(s, i, j, t, u)
                a = raw[i, j, t] @ x @ raw[i, j, u].T
                if t == u:
                    a = .5 * (a-a.T)
                    d[j, i] = -a
                d[i, j] = a
        # The DF Lambda ladder consumes C-contiguous amplitude blocks.
        doubles.append(np.ascontiguousarray(_rotate(d, occ[t].T, occ[u].T)))
    t2 = tuple(doubles)
    e_corr = float(cc.energy(t1, t2, eris))
    if not np.isfinite(e_corr):
        raise RuntimeError('nonfinite reconstructed reference energy')
    if backend == 'gpu':
        from .dfuccsd import DFUCCSD
        cc = DFUCCSD(mf, frozen=s.ncore, auxbasis=cc.with_df.auxbasis)
    cc.t1, cc.t2 = t1, t2
    cc.e_hf, cc.e_corr = mf.e_tot, e_corr
    cc.conv_tol_normt, cc.max_cycle = 1e-10, 150
    return BackTransformed(cc, occ, blocks, strong, missing, mf.e_tot + e_corr,
                           mf.e_tot + float(s.e['ccsd']))
