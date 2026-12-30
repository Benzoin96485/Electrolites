"""Frozen core orbitals of multireference methods.

A CASSCF energy does not change when a core orbital is rotated with a doubly
occupied active orbital. The first ``nfrozen`` orbitals can therefore be
mixtures of core and valence orbitals, and freezing them gives a wrong
correlation energy. ``check_frozen`` detects this, ``separate_core`` returns a
reference with proper core orbitals. See docs/M5_FROZEN_CORE.md.
"""
from math import comb
import warnings

import numpy as np
from pyscf import fci, mcscf, scf

from electrolites._population import host

__all__ = ['check_frozen', 'separate_core', 'core_mixing']

GAP, DOUBLY = 1., 1.98
WARN, FAIL = 1e-3, 1e-2      # about 0.3 and 3 mEh for HF


def core_mixing(fock, nfrozen, ncore, ncas, dm_active=None):
    """Largest mixing sin^2 cos^2 of a frozen orbital with an active one.

    fock: Fock matrix in the orbital basis. It is diagonalized for the frozen
    and the doubly occupied active orbitals (all active ones without
    dm_active). Only pairs of eigenvalues more than 1 Eh apart count, so
    localized or valence orbitals may be frozen.
    """
    if (not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                for i in (ncore, nfrozen, ncas))
            or not 0 <= nfrozen <= ncore or ncas < 0):
        raise ValueError('expected 0 <= nfrozen <= ncore and ncas >= 0')
    if not nfrozen or not ncas:
        return 0.
    n = ncore + ncas
    fock = np.asarray(host(fock))
    if (fock.ndim != 2 or fock.shape[0] != fock.shape[1] or len(fock) < n
            or np.iscomplexobj(fock) or not np.isfinite(fock[:n, :n]).all()
            or not np.allclose(fock[:n, :n], fock[:n, :n].T, rtol=0., atol=1.e-8)):
        raise ValueError('expected a real symmetric Fock matrix covering core and active orbitals')
    act = np.eye(ncas)
    if dm_active is not None:
        dm_active = np.asarray(host(dm_active))
        if (dm_active.shape != (ncas, ncas) or np.iscomplexobj(dm_active)
                or not np.isfinite(dm_active).all()
                or not np.allclose(dm_active, dm_active.T, rtol=0., atol=1.e-8)):
            raise ValueError('expected a finite real symmetric active density of shape (ncas, ncas)')
        occ, act = np.linalg.eigh(dm_active)
        act = act[:, occ > DOUBLY]
    if not act.shape[1]:
        return 0.
    u = np.zeros((ncore + ncas, nfrozen + act.shape[1]))
    u[:nfrozen, :nfrozen] = np.eye(nfrozen)
    u[ncore:, nfrozen:] = act
    e, v = np.linalg.eigh(u.T @ fock[:ncore + ncas, :ncore + ncas] @ u)
    p = v[:nfrozen].T @ v[:nfrozen]
    return float((p ** 2)[abs(e[:, None] - e) > GAP].max(initial=0.))


def check_frozen(fock, nfrozen, ncore, ncas, dm_active=None):
    """ValueError if a frozen orbital clearly mixes core and active character
    (core_mixing above 1e-2), a warning if it does so slightly (1e-3)."""
    mix = core_mixing(fock, nfrozen, ncore, ncas, dm_active)
    if mix > WARN:
        text = (f'the {nfrozen} frozen orbitals mix core and active orbitals (sin^2 cos^2 = '
                f'{mix:.1e}). The CASSCF energy hardly depends on this rotation if the active '
                'orbitals are doubly occupied, but the correlation energy does. Use '
                'electrolites.frozen_core.separate_core(mc, nfrozen) as the reference')
        if mix > FAIL:
            raise ValueError(text)
        warnings.warn(text, RuntimeWarning, stacklevel=3)


def _state(mc):
    """Active density, averaged over the roots."""
    ci = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    if not ci:
        raise ValueError('expected at least one CAS state')
    w = np.asarray(getattr(mc.fcisolver, 'weights', np.full(len(ci), 1. / len(ci))))
    if (w.shape != (len(ci),) or not np.isfinite(w).all() or np.iscomplexobj(w)
            or (w < 0.).any() or not np.isclose(w.sum(), 1., atol=1e-8, rtol=0.)):
        raise ValueError('expected one real nonnegative weight per state, summing to one')
    shape = tuple(comb(mc.ncas, n) for n in mc.nelecas)
    dm = np.zeros((mc.ncas, mc.ncas))
    for x, c in zip(w, ci):
        v = np.asarray(host(c))
        if v.shape != shape or np.iscomplexobj(v) or not np.isfinite(v).all():
            raise ValueError('a full real CI vector is required for each state')
        v = np.asarray(v, dtype=np.float64, order='C')
        if abs(np.linalg.norm(v) - 1.) > 1.e-6:
            raise ValueError('a normalized CI vector is required for each state')
        dm += x * fci.direct_spin1.make_rdm1(v, mc.ncas, mc.nelecas)
    return dm


def separate_core(mc, nfrozen, core=None):
    """CASCI object whose first nfrozen orbitals are pure core orbitals.

    mc: a finished PySCF CASCI or CASSCF. The space of the inactive and the
    doubly occupied active orbitals (occupation above 1.98) is kept and only
    rotated. The core orbitals are its nfrozen lowest eigenvectors of the Fock
    matrix or, if core is given, the part of the space closest to these
    orbitals (AO coefficients, one column per frozen orbital). The CASCI is
    then solved again, starting from the old states. Its energy rises slightly if the
    active orbitals were not exactly doubly occupied; compare e_tot.
    """
    if not isinstance(mc, mcscf.casci.CASBase) or mc.ci is None:
        raise TypeError('need a finished PySCF CASCI or CASSCF object')
    mo = np.array(host(mc.mo_coeff), copy=True)
    if mo.ndim != 2 or np.iscomplexobj(mo) or not np.isfinite(mo).all():
        raise ValueError('finite real restricted orbitals are required')
    mo = mo.astype(np.float64, copy=False)
    ncore, ncas = int(mc.ncore), int(mc.ncas)
    if (not isinstance(nfrozen, (int, np.integer)) or isinstance(nfrozen, bool)
            or not 0 < nfrozen <= ncore):
        raise ValueError('nfrozen must lie between 1 and ncore')
    if mo.shape[0] != mc.mol.nao_nr() or mo.shape[1] < ncore + ncas:
        raise ValueError('expected orbitals covering all core and active functions')
    dm = _state(mc)
    occ, u = np.linalg.eigh(-dm)
    mo[:, ncore:ncore + ncas] = mo[:, ncore:ncore + ncas] @ u
    nd = ncore + int((-occ > DOUBLY).sum())
    c = mo[:, :nd]
    ovlp = mc.mol.intor_symmetric('int1e_ovlp')
    if core is None:
        a = mo[:, :ncore + ncas]
        d = (a * np.concatenate([np.full(ncore, 2.), -occ])) @ a.T
        vj, vk = scf.hf.get_jk(mc.mol, d)
        v = np.linalg.eigh(c.T @ (np.asarray(host(mc.get_hcore())) + vj - .5 * vk) @ c)[1]
    else:
        core = np.asarray(host(core))
        if core.shape != (len(mo), nfrozen):
            raise ValueError(f'core must have the shape {(len(mo), nfrozen)}')
        if np.iscomplexobj(core) or not np.isfinite(core).all():
            raise ValueError('core orbitals must be finite and real')
        norm = np.einsum('pi,pq,qi->i', core, ovlp, core)
        if not (norm > 0.).all():
            raise ValueError('each core orbital must have positive norm')
        core = core / np.sqrt(norm)
        v, w, _ = np.linalg.svd(c.T @ ovlp @ core)
        if w[-1] < .9:
            raise ValueError('the given core orbitals are not in the doubly occupied space')
    # active orbitals: the part of the rest closest to the old ones
    rest = c @ v[:, nfrozen:]
    s = c[:, ncore:].T @ ovlp @ rest
    rest = rest @ np.linalg.eigh(s.T @ s)[1]
    c = np.hstack([c @ v[:, :nfrozen], rest])
    mo[:, :nd] = c
    out = mc.copy()
    out.fcisolver = mc.fcisolver.copy()
    out.fcisolver.conv_tol = min(mc.fcisolver.conv_tol, 1e-12)
    out.fcisolver.max_cycle = max(mc.fcisolver.max_cycle, 200)
    # the old states, exact for doubly occupied orbitals, start the CI solver
    guess = [fci.addons.transform_ci_for_orbital_rotation(np.asarray(host(x)), ncas, mc.nelecas, u)
             for x in (mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci])]
    guess = guess if isinstance(mc.ci, (list, tuple)) else guess[0]
    if isinstance(mc, mcscf.mc1step.CASSCF):
        out.e_tot, out.e_cas, out.ci = out.casci(mo, guess)[:3]
        out.converged = bool(mc.converged and np.all(out.fcisolver.converged))
        out.mo_coeff = mo
    else:
        out.mo_coeff = mo
        out.canonicalization = False
        out.kernel(mo, guess)
    return out
