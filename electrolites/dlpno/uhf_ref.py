"""UHF references for the open-shell DLPNO (QRO of a UHF): stability.

A spin-contaminated UHF (radicals with low-lying states; <S^2> of a doublet
up to ~2) has several local minima, and GPU4PySCF has no stability analysis
and lands on different ones from run to run.  The DLPNO energy depends on
which one: on the PAH-imine radicals (aug-cc-pVTZ) the default UHF guesses
ended 0.6-16 mEh above ORCA's UHF.

* ``uhf_internal(mf)``: lowest eigenvalue / vector of the UHF orbital
  Hessian (PySCF's ``stability.uhf_internal``; the Hessian products of a
  GPU4PySCF UHF on the GPU);
* ``follow_instabilities(mf)``: rotate along negative directions and
  re-converge with the second-order solver until the UHF is a minimum;
* ``explore(mf)``: from a minimum, steps along +- the softest Hessian
  directions, each re-converged and followed: the neighbouring minima;
* ``lowest_uhf(mol)``: several starting points (initial guesses, the
  orbitals of the S+1 state; GPU SCFs repeated), each followed to a
  minimum, then ``explore`` around the lowest.  A minimum, not a guarantee
  of the global one.  On the PAH-imine Int1 radical twelve SCFs from four
  guesses reached ORCA's (lowest) UHF once; one SCF and the first kick
  along the softest direction reached it.

``overlap_threshold(1e-7)`` keeps near-linear-dependent combinations that
GPU4PySCF drops below 1e-6 (ORCA's Sthresh is 1e-7; 3e-5 Eh on benzonitrile
/ aug-cc-pVTZ).
"""
import contextlib

import numpy as np

from pyscf import lib
from pyscf.lib import logger

try:
    import cupy as cp
except ImportError:          # pragma: no cover - CPU-only installs
    cp = None


def _is_gpu(mf):
    return type(mf).__module__.startswith('gpu4pyscf')


def _asnumpy(x):
    return cp.asnumpy(x) if cp is not None and isinstance(x, cp.ndarray) else np.asarray(x)


def _s2(mf):
    return float(mf.spin_square()[0])


@contextlib.contextmanager
def overlap_threshold(thresh=1e-7):
    """GPU4PySCF's linear-dependence cut of the overlap eigenvalues, changed
    inside the block."""
    import gpu4pyscf.scf.hf as ghf
    old = ghf.overlap_zero_eigenvalue_threshold
    ghf.overlap_zero_eigenvalue_threshold = thresh
    try:
        yield
    finally:
        ghf.overlap_zero_eigenvalue_threshold = old


def uhf_internal(mf, tol=1e-4, nroots=1):
    """(lowest eigenvalue, eigenvector) of the UHF orbital Hessian at mf's
    orbitals, with PySCF's normalisation (``stability.uhf_internal``);
    nroots > 1: (array of the lowest eigenvalues, list of eigenvectors)."""
    if _is_gpu(mf):
        from gpu4pyscf.scf.soscf import gen_g_hop_uhf
        g, hop, hdiag = gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ)
        hx = lambda x: cp.asnumpy(hop(cp.asarray(x)).real) * 2
    else:
        from pyscf.soscf import newton_ah
        g, hop, hdiag = newton_ah.gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ)
        hx = lambda x: hop(x).real * 2
    g, hdiag = _asnumpy(g), _asnumpy(hdiag) * 2

    def precond(dx, e, x0):
        hd = hdiag - e
        hd[abs(hd) < 1e-8] = 1e-8
        return dx / hd
    x0 = np.zeros_like(g)
    x0[g != 0] = 1. / hdiag[g != 0]
    x0[np.argmin(hdiag)] = 1
    if nroots > 1:
        x0 = [x0] + [np.eye(1, len(g), int(k))[0] for k in np.argsort(hdiag)[1:nroots + 1]]
        e, v = lib.davidson(hx, x0, precond, tol=tol, nroots=nroots)
        return np.asarray(e), list(v)
    e, v = lib.davidson(hx, x0, precond, tol=tol, nroots=1)
    return float(e), v


def _rotated(mf, v):
    from pyscf.scf.stability import _rotate_mo
    occ = _asnumpy(mf.mo_occ)
    C = [_asnumpy(c) for c in mf.mo_coeff]
    na = int(np.count_nonzero(occ[0] > 0))
    nva = int(np.count_nonzero(occ[0] == 0))
    return np.array([_rotate_mo(C[0], occ[0], v[:na * nva]), _rotate_mo(C[1], occ[1], v[na * nva:])]), occ


def _second_order(mf, mo, occ, conv_tol, max_cycle=100):
    m = mf.newton()
    m.conv_tol = conv_tol
    m.max_cycle = max_cycle
    if _is_gpu(mf):
        mo, occ = cp.asarray(mo), cp.asarray(occ)
    m.kernel(mo, occ)
    return m.undo_soscf() if hasattr(m, 'undo_soscf') else m


def follow_instabilities(mf, max_steps=10, conv_tol=1e-10, log=None):
    """mf (a converged UHF, GPU4PySCF or PySCF) followed along the negative
    directions of its orbital Hessian to a local minimum; returns the
    minimum (mf itself when it is one).  ``.uhf_hessian_eig`` holds the
    lowest Hessian eigenvalue at the returned solution."""
    log = log or logger.new_logger(mf)
    for it in range(max_steps):
        e, v = uhf_internal(mf)
        log.info('UHF stability %d: E = %.10f  <S^2> = %.4f  lowest Hessian eigenvalue %.3e',
                 it, mf.e_tot, _s2(mf), e)
        mf.uhf_hessian_eig = e
        if e > -1e-5:
            return mf
        mo, occ = _rotated(mf, v)
        m = _second_order(mf, mo, occ, conv_tol)
        if not m.converged or m.e_tot > mf.e_tot - 1e-8:
            log.warn('UHF stability: the step along the negative direction did not lower the '
                     'energy (%.10f, converged %s); keeping %.10f', m.e_tot, m.converged, mf.e_tot)
            return mf
        mf = m
    log.warn('UHF stability: still unstable after %d steps', max_steps)
    return mf


def explore(mf, kicks=3, scale=0.5, rounds=2, conv_tol=1e-10, log=None):
    """Other UHF minima near a minimum: steps of ``scale`` (rotation norm)
    along +- each of the ``kicks`` softest orbital-Hessian directions,
    re-converged with the second-order solver and followed to a minimum;
    repeated from a lower one (up to ``rounds``).  Returns the lowest;
    ``.uhf_kicks`` lists [(root, sign, energy, <S^2>), ...]."""
    log = log or logger.new_logger(mf)
    tried = []
    for rd in range(rounds):
        e, vs = uhf_internal(mf, nroots=kicks)
        best = mf
        for k, v in enumerate(vs):
            for sg in (1., -1.):
                mo, occ = _rotated(mf, sg * scale * v / np.linalg.norm(v))
                m = _second_order(mf, mo, occ, conv_tol)
                if m.converged:
                    m = follow_instabilities(m, conv_tol=conv_tol, log=log)
                tried.append((k, sg, float(m.e_tot), _s2(m)))
                log.info('UHF explore round %d: root %d (%.3e) %+d -> %.10f  <S^2> %.4f  converged %s',
                         rd, k, e[k], sg, m.e_tot, tried[-1][3], m.converged)
                if m.converged and m.e_tot < best.e_tot - 1e-7:
                    best = m
        if best is mf:
            break
        mf = best
    mf.uhf_kicks = tried
    return mf


def _converge(mf, dm0, conv_tol):
    mf.conv_tol = conv_tol
    mf.kernel(dm0=dm0)
    if not mf.converged:
        m = mf.newton()
        m.conv_tol = conv_tol
        m.kernel(m.mo_coeff, m.mo_occ)
        mf = m.undo_soscf() if hasattr(m, 'undo_soscf') else m
    return mf


def lowest_uhf(mol, guesses=('minao', 'spin+2'), repeats=1, make_uhf=None,
               conv_tol=1e-10, follow=True, kicks=4, verbose=None):
    """The lowest of several UHF minima of ``mol``: every starting point of
    ``guesses`` (PySCF initial-guess keys, and 'spin+2': the orbitals of
    the UHF with two more unpaired electrons), each SCF ``repeats`` times
    (a GPU SCF from the same guess can end in another solution), followed
    to a minimum.  ``make_uhf(mol)`` builds the UHF object (default
    GPU4PySCF UHF, max_cycle 300).  ``kicks`` > 0: ``explore`` around the
    lowest one.  The result carries ``.uhf_candidates``:
    [(guess, energy, <S^2>, converged), ...]."""
    if make_uhf is None:
        from gpu4pyscf import scf as gscf

        def make_uhf(m):
            u = gscf.UHF(m)
            u.max_cycle = 300
            return u
    log = logger.new_logger(mol, verbose)
    cands, best = [], None
    for g in guesses:
        for r in range(repeats):
            mf = make_uhf(mol)
            if g == 'spin+2':
                mq = mol.copy()
                mq.spin = mol.spin + 2
                mq.build()
                hq = _converge(make_uhf(mq), None, 1e-8)
                na, nb = mol.nelec
                Ca, Cb = hq.mo_coeff
                xp = cp if _is_gpu(hq) else np
                dm0 = xp.stack([Ca[:, :na] @ Ca[:, :na].T, Cb[:, :nb] @ Cb[:, :nb].T])
            else:
                dm0 = mf.get_init_guess(key=g)
            mf = _converge(mf, dm0, conv_tol)
            if follow and mf.converged:
                mf = follow_instabilities(mf, conv_tol=conv_tol, log=log)
            cands.append((g, float(mf.e_tot), _s2(mf), bool(mf.converged)))
            log.info('lowest_uhf: %s #%d -> %.10f  <S^2> %.4f  converged %s', g, r, *cands[-1][1:])
            if mf.converged and (best is None or mf.e_tot < best.e_tot):
                best = mf
    if best is None:
        raise RuntimeError('lowest_uhf: no UHF converged')
    if kicks:
        best = explore(best, kicks=kicks, conv_tol=conv_tol, log=log)
        cands += [(f'kick{k}{"+" if sg > 0 else "-"}', e, s2, True) for k, sg, e, s2 in best.uhf_kicks]
    best.uhf_candidates = cands
    return best
