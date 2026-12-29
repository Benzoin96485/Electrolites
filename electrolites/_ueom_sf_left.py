"""Left spin-flip EOM-CCSD action in the real PySCF packed basis.

The nonrelativistic Jacobian does not couple the two changes of M_s.
Use the same transpose for both directions by exchanging spin labels.
There is one antisymmetric pair in each doubles block. The final (1-P)
on the right cancels the half weight of that pair on unpacking the bra.
Apply a full (1-P) to transpose the unpacking of the right input.

The contractions work with either the device intermediates of dfueom or
the host PySCF ones. See docs/M3_UEOM_SF_LEFT.md for the packing.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


def _block(h, flip, singles, holes, particles, gh, gp, tau, e, oblk):
    """Transpose one direction, using lower-case donor and upper-case acceptor.

    The three left amplitudes have indices iA, ijAb and iJAB. The mutable
    gh and gp start with the two bare, symmetric four-virtual ladders.
    """
    eri = h.eris
    if flip:
        ta, tb = h.t1[::-1]
        tbb, tab, taa = h.t2
        tab = tab.transpose(1, 0, 3, 2)
        _, tauab, taubb = tau[::-1]
        tauab = tauab.transpose(1, 0, 3, 2)
        foo, fOO, fvv, fVV = h.Foob, h.Fooa, h.Fvvb, h.Fvva
        fov, fOV = h.Fovb, h.Fova
        wooOO = h.wooOO.transpose(2, 3, 0, 1)
        ovov, ovOV, OVOV = eri.OVOV, eri.ovOV[:].transpose(2, 3, 0, 1), eri.ovov
        same, mixed, other = eri.get_ovvv, eri.get_OVvv, eri.get_ovVV
    else:
        ta, tb = h.t1
        taa, tab, tbb = h.t2
        _, tauab, taubb = tau
        foo, fOO, fvv, fVV = h.Fooa, h.Foob, h.Fvva, h.Fvvb
        fov, fOV = h.Fova, h.Fovb
        wooOO = h.wooOO
        ovov, ovOV, OVOV = eri.ovov, eri.ovOV, eri.OVOV
        same, mixed, other = eri.get_OVVV, eri.get_ovVV, eri.get_OVvv

    def w(name):
        return getattr(h, 'w' + (name.swapcase() if flip else name))

    na, nb, va, vb = tab.shape
    s, d, p = singles, holes, particles

    # Two small intermediates collect contractions of the bra with T2.
    # Reuse their transposes with the required antisymmetry signs below.
    occ = e('ijAb,jNbA->Ni', d, tab) + .5*e('iJAB,NJAB->Ni', p, tbb)
    vir = e('iJBA,iJfB->Af', p, tab) - .5*e('ijAb,ijfb->Af', d, taa)

    gs = e('AE,iA->iE', fVV, s) - e('mi,iA->mA', foo, s)
    gs += e('mAEi,iA->mE', w('oVVo'), s)
    gs -= e('mBiJ,iJAB->mA', w('oVoO'), p)
    gs -= .5*e('mbij,ijAb->mA', w('ovoo'), d)
    gs += e('miNE,Ni->mE', w('ooOV'), occ)
    gs -= e('meNF,eN->mF', ovOV, e('Be,NB->eN', vir, tb))

    # Dressed ladders acting on the tau variations, before transposing
    # the occupied/virtual wedges R1*T1. Keep one ovvv slab at a time.
    gh += .5*e('nfME,nMij->ijEf', ovOV, e('ijAb,nMbA->nMij', d, tauab))
    gp += .25*e('MENF,MNiJ->iJEF', OVOV, e('iJAB,MNAB->MNiJ', p, taubb))
    step = oblk(nb, vb, vb)
    for k in range(0, nb, step):
        sl = slice(k, k + step)
        g = same(sl)
        gp += e('MEAF,MAiJ->iJEF', g, e('MB,iJAB->MAiJ', tb[sl], p))
        del g
    step = oblk(na, va, vb)
    for k in range(0, na, step):
        sl = slice(k, k + step)
        g = mixed(sl)
        gh -= .5*e('meAF,mAij->ijFe', g, e('mb,ijAb->mAij', ta[sl], d))
        gs[sl] += e('mfAE,Af->mE', g, vir)
        del g
    step = oblk(nb, vb, va)
    for k in range(0, nb, step):
        sl = slice(k, k + step)
        g = other(sl)
        gh -= .5*e('MEaf,Maij->ijEf', g, e('MB,ijBa->Maij', tb[sl], d))
        del g
    gs += e('ijAb,jb->iA', gh - gh.swapaxes(0, 1), ta)
    gs += e('iJAB,JB->iA', gp - gp.swapaxes(2, 3), tb)

    # The three-virtual W tensors can be backed by host datasets.
    for k in range(0, vb, nb):
        sl = slice(k, k + nb)
        gs[:, sl] += .5*e('EJAB,iJAB->iE', w('VOVV')[sl], p)
        gs[:, sl] += e('EjAb,ijAb->iE', w('VoVv')[sl], d)

    # Coupling to singles and the two-occupied/two-virtual intermediates.
    gh += e('mb,iA->imAb', fov, s)
    gp += e('MB,iA->iMAB', fOV, s)
    gh -= .5*e('mine,iA->mnAe', w('ooov'), s)
    gp -= e('miNE,iA->mNAE', w('ooOV'), s)
    occ += e('NA,iA->Ni', tb, s)
    gh -= e('meNF,Ni->imFe', ovOV, occ)
    gp += e('MENF,Ni->iMEF', OVOV, occ)
    gh += e('menf,Be->mnBf', ovov, vir)
    gp -= e('meNF,Be->mNFB', ovOV, vir)
    step = oblk(nb, vb, vb)
    for k in range(0, nb, step):
        sl = slice(k, k + step)
        gp[:, sl] += e('MFAE,iA->iMEF', same(sl), s)
    step = oblk(na, va, vb)
    for k in range(0, na, step):
        sl = slice(k, k + step)
        gh[:, sl] += e('mfAE,iA->imEf', mixed(sl), s)

    # Remaining particle, hole and particle-hole lines of the doubles block.
    gh += .25*e('minj,ijAb->mnAb', w('oooo'), d)
    gp += .5*e('miNJ,iJAB->mNAB', wooOO, p)
    gh -= e('mj,ijAb->imAb', foo, d)
    gh += .5*e('be,ijAb->ijAe', fvv, d)
    gh += .5*e('BE,ijBa->ijEa', fVV, d)
    gp += e('BE,iJAB->iJAE', fVV, p)
    gp -= .5*e('MJ,iJAB->iMAB', fOO, p)
    gp -= .5*e('mi,iJAB->mJAB', foo, p)
    gh += e('mbej,ijAb->imAe', w('ovvo'), d)
    gh += e('mBEj,ijBa->imEa', w('oVVo'), d)
    gh += e('mBeJ,iJAB->imAe', w('oVvO'), p)
    gp += e('MbEj,ijAb->iMAE', w('OvVo'), d)
    gp += e('MBEJ,iJAB->iMAE', w('OVVO'), p)
    gp += e('mBEj,jIAB->mIAE', w('oVVo'), p)
    return gs, gh - gh.swapaxes(0, 1), gp - gp.swapaxes(2, 3)


def sf(eom, vector, h, einsum, make_tau, oblk):
    """Apply the packed spin-flip transpose, including both spin directions."""
    cc, eri = eom._cc, h.eris
    (ab, ba), (baaa, aaba, abbb, bbab) = eom.vector_to_amplitudes(vector)
    # Keep dfueom._ladder_inputs' order when consuming a Davidson batch.
    x = eri._contract_vvvv_t2(cc, .5*baaa, False)
    y = eri._contract_VVVV_t2(cc, .5*abbb, False)
    z = cc._add_vvVV(None, .5*bbab, eri)
    t = cc._add_vvVV(None, .5*aaba.swapaxes(2, 3), eri).swapaxes(2, 3)
    tau = make_tau(h.t2, h.t1, h.t1)
    gab, gaaba, gabbb = _block(h, False, ab, aaba, abbb, t, y, tau, einsum, oblk)
    gba, gbbab, gbaaa = _block(h, True, ba, bbab, baaa, z, x, tau, einsum, oblk)
    return eom.amplitudes_to_vector((gab, gba), (gbaaa, gaaba, gabbb, gbbab))


@dataclass(frozen=True)
class SpinFlipPairs:
    """Packed, biorthogonal host rows. Energies and normwise residuals in Eh."""

    energies: np.ndarray
    delta_ms: np.ndarray
    right: np.ndarray
    left: np.ndarray
    left_energies: np.ndarray
    right_residual: np.ndarray
    left_residual: np.ndarray
    groups: tuple
    nrequested: int

    @property
    def overlap(self):
        return self.left @ self.right.T


def _slices(t1, delta):
    """Positions of a definite change in M_s, with singles first."""
    (a, x), (b, y) = (t.shape for t in t1)
    # ab, ba, baaa, aaba, abbb, bbab. The like pair occurs just once.
    sizes = (a*y, b*x, a*b*x*(x-1)//2, a*(a-1)//2*y*x,
             a*b*y*(y-1)//2, b*(b-1)//2*x*y)
    offsets = np.cumsum((0,) + sizes)
    which = (0, 3, 4) if delta == -1 else (1, 2, 5)
    # Avoid a vector-sized gather index on both the device and host.
    sub = np.cumsum((0,) + tuple(sizes[i] for i in which))
    return tuple((slice(offsets[i], offsets[i+1]), slice(sub[j], sub[j+1]))
                 for j, i in enumerate(which))


def _dual(er, right, el, left, tol):
    """Both spectra are sorted. Normalize a whole spin block in root space."""
    if (er.ndim != 1 or not len(er) or er.shape != el.shape
            or right.ndim != 2 or right.shape != left.shape or len(right) != len(er)
            or not all(np.isrealobj(a) and np.isfinite(a).all()
                       for a in (er, right, el, left))):
        raise RuntimeError('expected matching finite real spin-flip roots')
    if np.max(abs(er-el)) > 20*tol:
        raise RuntimeError('spin-flip left and right energies do not match')
    overlap = left @ right.T
    if np.max(abs((el[:, None] - er)*overlap)) > 5*tol:
        raise RuntimeError('inconsistent spin-flip left and right subspaces')
    sv = np.linalg.svd(overlap, compute_uv=False)
    if sv[-1] < 1e-8 * max(1., sv[0]):
        raise RuntimeError('singular spin-flip overlap, check root multiplicities')
    identity = np.eye(len(er))
    dual = np.linalg.solve(overlap, identity) @ left
    if np.max(abs(dual @ right.T - identity)) > 1e-9:
        raise RuntimeError('spin-flip biorthogonalization lost precision')
    return dual


def _solve(eom, h, diagonal, delta, count, tol, target=None):
    """Solve in one spin block, retaining the full layout only for sigma."""
    import cupy as cp
    from pyscf.lib import logger
    from . import dfueom, dfuccsd, eom_gpu
    from ._eom_ccsd2_left import _starts

    slices = _slices(h.t1, delta)
    first = slices[0][0]
    diag = cp.concatenate([diagonal[sl] for sl, _ in slices])
    left = target is not None
    if left:
        starts = target
    else:
        starts = _starts(diag, first.stop-first.start, count)
        if delta == -1:
            lowered = dfueom._spin_lowered(eom)
            if lowered is not None:
                spin = np.zeros(len(diag))
                spin[slices[0][1]] = cp.asnumpy(lowered[first])
                starts = np.vstack((spin, starts))

    def action(rows):
        out = cp.empty_like(rows)
        step = max(1, int(.04*dfuccsd._avail() // diagonal.nbytes))
        for k in range(0, len(rows), step):
            sl = slice(k, k + step)
            full = cp.zeros((len(rows[sl]), len(diagonal)))
            for packed, part in slices:
                full[:, packed] = rows[sl, part]
            _, sigma = dfueom._sigma_batch(eom, h, full, left=left)
            for packed, part in slices:
                out[sl, part] = sigma[:, packed]
            del full, sigma
        return out

    conv, w, rows = eom_gpu._davidson_nosym(
        action, starts, diag, count, eom.conv_tol, tol, eom.max_cycle,
        max(28 + len(starts), 5*count), logger.new_logger(eom), target=left)
    if len(w) != count or not np.all(conv):
        side = 'left' if left else 'right'
        raise RuntimeError(f'{side} spin-flip roots for delta_ms={delta:+d} did not converge')
    return w, rows if isinstance(rows, np.ndarray) else cp.asnumpy(rows)


def _residuals(eom, h, w, rows, left, threshold):
    """Reapply in the full space after embedding and dual normalization."""
    import cupy as cp
    from . import dfueom

    errors = np.empty(len(w))
    for i, row in enumerate(rows):
        x = cp.asarray(row[None])
        r = dfueom._sigma_batch(eom, h, x, left=left)[1] - w[i]*x
        errors[i] = float(cp.linalg.norm(r)/cp.linalg.norm(x))
    if not np.all(np.isfinite(errors) & (errors <= threshold)):
        side = 'left' if left else 'right'
        raise RuntimeError(f'{side} spin-flip residuals {errors} exceed {threshold:g} Eh')
    return errors


def pairs(cc, nroots, delta_ms, conv_tol, degeneracy_tol):
    """Find the lowest real roots separately in each requested spin sector."""
    import cupy as cp
    from ._eom_ccsd2_left import _groups

    if not cc.converged:
        raise RuntimeError('converge DFUCCSD before solving for paired spin-flip roots')
    if not isinstance(nroots, Integral) or isinstance(nroots, bool) or nroots < 1:
        raise ValueError('nroots must be a positive integer')
    if delta_ms is not None and (not isinstance(delta_ms, Integral)
                                 or isinstance(delta_ms, bool) or delta_ms not in (-1, 1)):
        raise ValueError('delta_ms must be -1, +1 or None')
    for tol in (conv_tol, degeneracy_tol):
        if not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
            raise ValueError('conv_tol and degeneracy_tol must be finite and positive')
    nroots = int(nroots)
    eom = cc.EOMEESpinFlip()
    if (not isinstance(eom.max_cycle, Integral) or isinstance(eom.max_cycle, bool)
            or eom.max_cycle < 1):
        raise ValueError('spin-flip max_cycle must be a positive integer')
    eom.conv_tol = float(conv_tol)
    tol = min(1e-9, np.sqrt(eom.conv_tol))
    sectors = (-1, 1) if delta_ms is None else (delta_ms,)
    sizes = {s: int(_slices(cc.t1, s)[-1][1].stop) for s in sectors}
    if nroots > sum(sizes.values()):
        raise ValueError('nroots exceeds the selected spin-flip dimension')
    h = eom.make_imds()
    diag = eom.get_diag(h)
    if cp.iscomplexobj(diag) or not bool(cp.isfinite(diag).all()):
        raise ValueError('expected a finite real spin-flip diagonal')

    # Keep a neighbor beyond the requested group in every selected spin
    # sector. Only enlarge windows whose last Ritz value is still in it.
    windows = {s: min(sizes[s], nroots+2) for s in sectors}
    roots = {}
    while windows:
        for s, count in windows.items():
            roots[s] = _solve(eom, h, diag, s, count, tol)
        order = sorted((val, s, i) for s in sectors for i, val in enumerate(roots[s][0]))
        groups = _groups(np.array([r[0] for r in order]), degeneracy_tol)
        end = next(i for i, g in enumerate(groups) if nroots-1 in g)
        order = order[:groups[end][-1]+1]
        windows = {}
        for s in sectors:
            count = len(roots[s][0])
            if count < sizes[s] and sum(r[1] == s for r in order) == count:
                windows[s] = min(sizes[s], count + max(2, count//2))

    energy = np.array([r[0] for r in order])
    delta = np.array([r[1] for r in order])
    right = np.zeros((len(order), len(diag)))
    left = np.zeros_like(right)
    left_energy = np.empty_like(energy)
    for s in sectors:
        select = np.flatnonzero(delta == s)
        n = len(select)
        if n:
            er, r = roots.pop(s)
            er, r = er[:n], r[:n]
            el, raw = _solve(eom, h, diag, s, n, tol, target=r)
            dual = _dual(er, r, el, raw, tol)
            for packed, part in _slices(cc.t1, s):
                right[select, packed] = r[:, part]
                left[select, packed] = dual[:, part]
            left_energy[select] = el
    rn = _residuals(eom, h, energy, right, False, 2*tol)
    ln = _residuals(eom, h, energy, left, True, 10*tol)
    return SpinFlipPairs(energy, delta, right, left, left_energy, rn, ln,
                         groups[:end+1], nroots)
