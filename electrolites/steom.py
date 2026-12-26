"""Closed-shell STEOM-CCSD and IH-FSMR-CCSD vertical excitation energies.

IP- and EA-EOM-CCSD roots define the second transformation {exp(S)}. The
twice transformed Hamiltonian is diagonalized in the space of singles.
Works on converged PySCF RCCSD (CPU) and GPU4PySCF CCSD / DFCCSD objects.
See docs/M3_STEOM.md for the equations, active space and validation.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np

from ._population import array_module, host

__all__ = ['prepare', 'STEOM', 'Charged', 'Result', 'Densities', 'Properties', 'densities',
           'properties', 'transition_dipoles', 'oscillator_strengths']

_DENSE = 1500       # largest singles space sent to a full diagonalization


@dataclass(frozen=True)
class Charged:
    """Followed IP or EA roots. Rows of r1 and singles_weight follow energies.

    An excluded root (used False) may be unconverged, see residuals.
    """

    energies: np.ndarray
    singles_weight: np.ndarray      # |r1|^2 of the normalized right vector
    used: np.ndarray                # False: excluded from S
    residuals: np.ndarray
    r1: np.ndarray


@dataclass(frozen=True)
class Result:
    """Energies in Eh and right vectors C[root, i, a] with sum C^2 = 1.

    C is the singles part of {exp(S)}|R> in the correlated MOs of the CC
    object. active_character is the fraction (0 to 1) of C^2 in the active
    space.
    """

    energies: np.ndarray
    vectors: np.ndarray
    active_character: np.ndarray
    residuals: np.ndarray
    triplet: bool
    method: str
    valence: bool = False           # core roots coupled to valence singles


@dataclass(frozen=True)
class Densities:
    """One-electron densities over correlated MOs, <O> = sum_pq g[k, p, q] O[p, q].

    right: ground to excited, left: excited to ground. state (one per root) and
    ground (one matrix) are state densities minus the Hartree-Fock density.
    ground_amplitude is r0 of the right vectors.
    """

    right: np.ndarray
    left: np.ndarray
    state: np.ndarray
    ground: np.ndarray
    ground_amplitude: np.ndarray


@dataclass(frozen=True)
class Properties:
    """Dipoles in atomic units (electron charge -1), rows follow the roots.

    oscillator = 2/3 w (right . left). ground_dipole and state_dipoles are
    unrelaxed totals including nuclei.
    """

    right: np.ndarray
    left: np.ndarray
    oscillator: np.ndarray
    ground_dipole: np.ndarray
    state_dipoles: np.ndarray


def _einsum(xp):
    if xp is np:
        from pyscf import lib
        return lib.einsum
    return xp.einsum


def _gpu(cc):
    return type(cc).__module__.startswith(('gpu4pyscf', 'electrolites'))


def _check_cc(cc, *, fixed_t=False):
    mf = cc._scf
    if (not mf.istype('RHF') or mf.istype('ROHF') or mf.istype('KohnShamDFT')
            or cc.mol.spin != 0 or np.ndim(host(cc.mo_occ)) != 1):
        raise NotImplementedError('STEOM-CCSD requires a closed-shell RHF reference')
    if getattr(cc, 't1', None) is None or cc.t2 is None or (not cc.converged and not fixed_t):
        raise RuntimeError('converge CCSD before STEOM-CCSD')
    if np.iscomplexobj(cc.mo_coeff) or host(cc.t1).dtype.kind == 'c':
        raise NotImplementedError('STEOM-CCSD requires real orbitals')
    if cc.t1.shape[0] < 1 or cc.t1.shape[1] < 1:
        raise ValueError('STEOM-CCSD requires correlated occupied and virtual orbitals')


def _intermediates(cc, eris):
    """First transformed Hamiltonian, bare (ov|ov), (oo|vv) and Fock matrix."""
    if _gpu(cc):
        from . import eom_gpu
        if eris is not None:
            raise ValueError('eris is accepted for CPU references only')
        h = eom_gpu._make_ea(eom_gpu._Imds(cc), cc)
        return h, h.fock, h.ovov, h.oovv
    from pyscf.cc import eom_rccsd
    h = eom_rccsd._IMDS(cc, cc.ao2mo() if eris is None else eris)
    h.make_ip().make_ea()
    return h, h.eris.fock, np.asarray(h.eris.ovov), np.asarray(h.eris.oovv)


def _add_diagonal(w, foo, fvv, xp):
    """Add  delta_ij f_ab - delta_ab f_ji  to w[i,a,j,b] in place."""
    no, nv = w.shape[:2]
    i, a = xp.arange(no), xp.arange(nv)
    w[i, :, i, :] += fvv[None]
    w[:, a, :, a] -= foo.T[None]
    return w


def _cis_matrix(fock, ovov, oovv, no, triplet, xp):
    w = -oovv.transpose(0, 2, 1, 3)
    if not triplet:
        w = w + 2 * ovov
    return _add_diagonal(xp.array(w), fock[:no, :no], fock[no:, no:], xp)


def _eigenpairs(matrix, nroots, tol, max_cycle):
    """Lowest real right eigenpairs of a dense matrix, host rows and residuals."""
    from pyscf import lib
    xp, n = array_module(matrix), len(matrix)
    if nroots > n:
        raise ValueError('more roots requested than the singles space contains')
    if n <= _DENSE:
        w, v = np.linalg.eig(host(matrix))
        order = np.argsort(w.real, kind='stable')[:nroots]
        if np.max(abs(w[order].imag)) > 1e-8:
            raise RuntimeError('complex STEOM eigenvalue, change the active space')
        w, v = w[order], v[:, order].T
        # A tied level can come out as conjugate pairs. The real and the
        # imaginary part are then two independent vectors of the level.
        v = np.where(w.imag[:, None] < 0, v.imag, v.real)
        w = w.real
    else:
        diag = host(matrix.diagonal())
        # Two extra roots protect against missing a close-lying state.
        want = min(n, nroots + 2)
        guess = np.zeros((min(n, 2 * want), n))
        guess[np.arange(len(guess)), np.argsort(diag, kind='stable')[:len(guess)]] = 1

        def action(rows):
            return list(host(xp.asarray(np.asarray(rows)) @ matrix.T))

        def precond(r, e, x):
            d = e - diag
            return r / np.where(abs(d) < 1e-8, 1e-8, d)

        _, w, v = lib.davidson_nosym1(
            action, list(guess), precond, tol=max(1e-13, 1e-4*tol), tol_residual=tol,
            lindep=1e-24, max_cycle=max_cycle, max_space=30, nroots=want, verbose=0)
        order = np.argsort(w)[:nroots]
        w, v = np.asarray(w)[order], np.asarray(v)[order]
    v /= np.linalg.norm(v, axis=1)[:, None]
    res = np.linalg.norm(host(xp.asarray(v) @ matrix.T) - w[:, None] * v, axis=1)
    if np.max(res) > max(10 * tol, 1e-9):
        raise RuntimeError(f'singles diagonalization did not converge, residuals {res}')
    return w, v, res


def _natural_active(blocks, othresh, vthresh):
    """Orbitals with averaged CIS hole and particle occupation above a cutoff."""
    x = np.concatenate(blocks)
    hole = np.einsum('nia,nja->ij', x, x) / len(x)
    part = np.einsum('nia,nib->ab', x, x) / len(x)
    out = []
    for rho, cut in ((hole, othresh), (part, vthresh)):
        occ, c = np.linalg.eigh(rho)
        occ, c = occ[::-1], c[:, ::-1]
        if not np.any(occ > cut):
            raise ValueError('no natural orbital exceeds the active-space threshold')
        out.append((c[:, occ > cut], occ))
    return out


def _frontier(n, na, holes):
    if isinstance(na, bool) or not isinstance(na, (int, np.integer)) or not 0 < na <= n:
        raise ValueError('active counts must be integers within the correlated space')
    return np.eye(n)[:, n - na:][:, ::-1] if holes else np.eye(n)[:, :na]


def _columns(q, n):
    q = np.asarray(host(q))
    if (q.ndim != 2 or q.shape[0] != n or not 0 < q.shape[1] <= n or q.dtype.kind not in 'fiu'
            or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-8)):
        raise ValueError('active orbitals must be orthonormal columns in the correlated MO basis')
    return q.astype(float)


def _weights(r1, r2, sector):
    """Weight of r1 in normalized spin-adapted doublets, r2 in PySCF's layout."""
    swap = (0, 2, 1, 3) if sector == 'IP' else (0, 1, 3, 2)
    one = np.einsum('ni,ni->n', r1, r1)
    two = np.array([np.vdot(x, 2 * x - y) for x, y in zip(r2, r2.transpose(swap))])
    return one / (one + two)


def _follow(action, diag, guess, q, tol, max_cycle):
    """Right eigenpairs with the largest overlap with the columns of q.

    q spans the leading components of the vectors. Rows of host arrays, sorted
    by energy, with residual norms.
    """
    from pyscf import lib

    def pick(w, v, n, envs):
        x = lib.linalg_helper._gen_x0(envs['v'], envs['xs'])
        s = np.linalg.norm(np.asarray(x)[:, :len(q)] @ q, axis=1)
        return lib.linalg_helper._eigs_cmplx2real(w, v, np.argsort(-s)[:n], True)

    def precond(r, e, x):
        d = e - diag
        return r / np.where(abs(d) < 1e-8, 1e-8, d)

    _, e, x = lib.davidson_nosym1(
        action, list(guess), precond, pick=pick, tol=max(1e-13, 1e-4*tol), tol_residual=tol,
        lindep=1e-24, max_cycle=max_cycle, max_space=30, nroots=len(guess), verbose=0)
    e, x = np.asarray(e).real, np.asarray(x)
    order = np.argsort(e)
    e, x = e[order], x[order] / np.linalg.norm(x[order], axis=1)[:, None]
    return e, x, np.linalg.norm(np.asarray(action(list(x))) - e[:, None] * x, axis=1)


def _charged_roots(cc, h, q, sector, tol, max_cycle, core=None):
    """Follow the principal roots that overlap most with active orbitals q.

    core projects the IP problem on configurations with a selected hole.
    """
    from pyscf.cc import eom_rccsd
    if _gpu(cc):
        from . import eom_gpu as module
    else:
        module = eom_rccsd
    eom = (module.EOMIP if sector == 'IP' else module.EOMEA)(cc)
    action, diag = eom.gen_matvec(h)
    n1, nroots = q.shape
    guess = np.zeros((nroots, eom.vector_size()))
    guess[:, :n1] = q.T
    if core is not None:
        from .cvs import space
        full, mask = action, np.zeros(guess.shape[1])
        mask[space(cc, core, 'IP').indices] = 1

        def action(rows):
            return [host(y) * mask for y in full([x * mask for x in rows])]
    e, x, res = _follow(action, diag, guess, q, tol, max_cycle)
    no, nv = cc.t1.shape
    shape = (nroots, no, no, nv) if sector == 'IP' else (nroots, no, nv, nv)
    return e, x[:, :n1], x[:, n1:].reshape(shape), res


def _normalize(q, r1, r2, keep, exclusion):
    """Intermediate normalization <m|psi_n> = delta_mn on the active space.

    'project' removes the direction of an excluded root: the active space
    becomes the projection of the retained r1 vectors on the original one.
    'omit' normalizes with all roots and leaves the excluded ones out of S.
    """
    if exclusion == 'project' and not keep.all():
        r1, r2 = r1[keep], r2[keep]
        u, _, _ = np.linalg.svd(q.T @ r1.T, full_matrices=False)
        q, keep = q @ u, np.ones(len(r1), bool)
    c = q.T @ r1.T
    if np.linalg.cond(c) > 1e6:
        raise RuntimeError('active orbitals and charged roots are linearly dependent')
    c = keep[:, None] * np.linalg.inv(c)
    s1 = r1.T @ c
    return q, s1 - q @ (q.T @ s1), np.tensordot(r2, c, (0, 0))


def _doubles_action(h, u, v, s, t, qo, qv, triplet, xp):
    """<ia| Hbar |doubles + triples of {exp S}(me)>, as w[i,a,m,e].

    s[i,j,b,m] and t[j,a,b,e] are the active SIP and SEA doubles, u and v the
    hole and particle singles factors 1 + S1.
    """
    ein = _einsum(xp)
    f, wo, wv, g = h.Fov, h.Wooov, h.Wvovv, h.Woovv
    no, nv = f.shape
    s1, t1 = s.transpose(1, 0, 2, 3), t.transpose(0, 2, 1, 3)
    ss, tt = 2*s - s1, 2*t - t1
    # Contributions of one sector with the other quasiparticle as a spectator.
    hole = ein('ld,ildm->im', f, ss) - ein('klid,kldm->im', wo, ss)
    part = ein('ld,lade->ae', f, tt) + ein('alcd,lcde->ae', wv, tt)
    # Triplets keep only the first member of each spin pair (s, s - 2 s1).
    k = 0. if triplet else 2.
    sx, tx = s - k*s1, t - k*t1
    ks = -ein('ld,ilam->iadm', f, sx)
    ks += ein('alcd,ildm->iacm', wv, ss) - ein('aldc,ildm->iacm', wv, sx)
    ks += ein('klid,klam->iadm', wo, sx)
    kt = -ein('ld,iade->iale', f, tx)
    kt -= ein('alcd,icde->iale', wv, tx)
    kt += ein('lkid,lade->iake', wo, tx) - ein('klid,lade->iake', wo, tt)
    # Both doubles, contracted with the bare integral.
    fp = ein('klcd,lcde->ke', g, tt)
    fh = ein('klcd,kldm->cm', g, ss)
    r = -ein('le,ilam->iame', fp, sx) - ein('dm,iade->iame', fh, tx)
    if triplet:
        a1, a2 = 2*t - t1, -t
        x = ein('klcd,idce->klie', g, t)
        r += ein('klie,klam->iame', x, s)
    else:
        a1, a2 = 2*t - t1, 2*t1 - t
        x = ein('klcd,icde->klie', g, 2*t - t1)
        r -= ein('klie,klam->iame', x, s)
    r += ein('kdae,ikdm->iame', ein('lkcd,lace->kdae', g, tt), ss)
    r -= ein('kdae,ikdm->iame', ein('klcd,lace->kdae', g, a1), s)
    r -= ein('kdae,ikdm->iame', ein('klcd,lace->kdae', g, a2), s1)
    x = None
    w = ein('iame,ge->iamg', r, qv)
    w += ein('iadm,de->iame', ks, v)
    w += ein('im,ae->iame', hole, v)
    w = ein('iame,nm->iane', w, qo)
    kt = ein('iale,ge->ialg', kt, qv)
    w += ein('iale,lm->iame', kt, u)
    w += ein('im,ae->iame', u, part @ qv.T)
    return w


class STEOM:
    """Charged roots and S amplitudes. Reuse for spins, methods and root counts.

    ip and ea are Charged records, active_occ and active_vir the final active
    orbitals (columns over correlated MOs), hole_occupations and
    particle_occupations the CIS natural occupations or None. core marks the
    correlated occupied orbitals of a core-valence separation, or is None.
    """

    def __init__(self, cc, h, ip, ea, qo, qv, occupations, core=None):
        self._cc, self._h, self.core = cc, h, core
        self.ip, self.ea = ip[0], ea[0]
        self.active_occ, self.active_vir = qo, qv
        self.hole_occupations, self.particle_occupations = occupations
        self._s, self._t = ip[1:], ea[1:]

    def singles_hamiltonian(self, triplet=False, method='steom'):
        """Dense matrix [ia, jb] whose eigenvalues are excitation energies."""
        method = method.lower() if isinstance(method, str) else method
        if method not in ('steom', 'ih-fsmr'):
            raise ValueError("method must be 'steom' or 'ih-fsmr'")
        run = self._build
        if _gpu(self._cc):
            from .eom_gpu import _on_pool
            run = _on_pool(run)
        return run(bool(triplet), method)

    def _build(self, triplet, method):
        h = self._h
        xp = array_module(h.Fov)
        ein = _einsum(xp)
        no, nv = h.Fov.shape
        qo, qv = xp.asarray(self.active_occ), xp.asarray(self.active_vir)
        ds, s = (xp.asarray(x) for x in self._s)
        dt, t = (xp.asarray(x) for x in self._t)
        u, v = xp.eye(no) + ds @ qo.T, xp.eye(nv) + dt @ qv.T
        bare = -h.Wovov.transpose(2, 1, 0, 3)
        if not triplet:
            bare = bare + 2 * h.Wovvo.transpose(3, 1, 0, 2)
        bare = _add_diagonal(xp.array(bare), h.Loo, h.Lvv, xp)
        w = _doubles_action(h, u, v, s, t, qo, qv, triplet, xp)
        if method == 'ih-fsmr':
            w = ein('iame,mn->iane', w, qo @ qo.T)
            w = bare + ein('iame,eg->iamg', w, qv @ qv.T)
        else:
            # G = X^-1 (H X + W), X = u v. Use the similar matrix H + W X^-1,
            # whose vectors are the singles part of {exp S}|R>.
            w = ein('iale,lm->iame', w, xp.linalg.inv(u))
            w = bare + ein('iame,eg->iamg', w, xp.linalg.inv(v))
        return w.reshape(no * nv, no * nv)

    def _roots(self, a, nroots, valence, tol, max_cycle):
        """Right eigenpairs of a (singles_hamiltonian or its transpose)."""
        if self.core is None:
            return _eigenpairs(a, nroots, tol, max_cycle)
        xp = array_module(a)
        rows = np.flatnonzero(np.repeat(self.core, self._cc.t1.shape[1]))
        ix = xp.asarray(rows)
        e, v, res = _eigenpairs(a[ix[:, None], ix], nroots, tol, max_cycle)
        c = np.zeros((nroots, len(a)))
        c[:, rows] = v
        if valence:
            def action(x):
                return list(host(xp.asarray(np.asarray(x)) @ a.T))
            e, c, res = _follow(action, host(a.diagonal()), c, np.linalg.qr(c.T)[0], tol,
                                max_cycle)
            if np.max(res) > max(10 * tol, 1e-9):
                raise RuntimeError(f'coupled core roots did not converge, residuals {res}')
        return e, c, res

    def solve(self, nroots=5, *, triplet=False, method='steom', valence=False,
              conv_tol=1e-8, max_cycle=200):
        """Lowest excitation energies of one spin. conv_tol bounds the residual.

        With core orbitals selected in prepare, roots come from the singles with
        a core hole. valence=True then lets them mix with the valence singles.
        """
        _positive(nroots, 'nroots')
        _positive(max_cycle, 'max_cycle')
        if valence and self.core is None:
            raise ValueError('valence applies to core excitations only')
        no, nv = self._cc.t1.shape
        a = self.singles_hamiltonian(triplet, method)
        e, c, res = self._roots(a, nroots, valence, conv_tol, max_cycle)
        c = c.reshape(-1, no, nv)
        act = np.einsum('im,nia,ae->nme', self.active_occ, c, self.active_vir, optimize=True)
        return Result(e, c, np.einsum('nme,nme->n', act, act), res, bool(triplet),
                      method.lower(), bool(valence))


def _positive(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f'{name} must be a positive integer')


def prepare(cc, nroots=5, *, active=None, average='singlet', othresh=1e-3, vthresh=1e-3,
            min_singles=.8, exclusion='project', core=None, conv_tol=1e-8, max_cycle=100,
            eris=None):
    """Select the active space, solve IP/EA-EOM-CCSD and extract S.

    active: None averages nroots CIS states ('singlet', or 'both' for the same
    number of singlets and triplets) and keeps natural orbitals with occupation
    above othresh / vthresh. A pair of integers takes that many highest occupied
    and lowest virtual MOs. A pair of matrices gives the orbitals directly, as
    orthonormal columns over the correlated MOs. Charged roots with a singles
    weight below min_singles are excluded: 'project' also removes their
    direction from the active space, 'omit' keeps the space and only drops
    their amplitudes (needs all roots converged).

    core: MO columns (full MO basis, integer or sequence) for core excitations
    with core-valence separation. IP roots and CIS states then contain a core
    hole, the active holes are core orbitals and min_singles applies to EA only.
    """
    _check_cc(cc)
    _positive(nroots, 'nroots')
    _positive(max_cycle, 'max_cycle')
    if exclusion not in ('project', 'omit'):
        raise ValueError("exclusion must be 'project' or 'omit'")
    if average not in ('singlet', 'both'):
        raise ValueError("average must be 'singlet' or 'both'")
    for x, name in ((othresh, 'othresh'), (vthresh, 'vthresh'), (min_singles, 'min_singles')):
        if not np.isfinite(x) or not 0 <= x < 1:
            raise ValueError(f'{name} must be in [0, 1)')
    if not np.isfinite(conv_tol) or conv_tol <= 0:
        raise ValueError('conv_tol must be finite and positive')
    run = partial(_prepare, cc, nroots, active, average, othresh, vthresh, min_singles,
                  exclusion, core, conv_tol, max_cycle, eris)
    if _gpu(cc):
        from .eom_gpu import _on_pool
        run = _on_pool(run)
    return run()


def _prepare(cc, nroots, active, average, othresh, vthresh, min_singles, exclusion, core,
             tol, max_cycle, eris, charged_solver=None):
    no, nv = cc.t1.shape
    holes = np.ones(no, bool)
    if core is not None:
        from .cvs import _columns as columns, _holes
        core = columns(core)
        holes = _holes(host(cc.get_frozen_mask()), no, core)
        if not holes.any():
            raise ValueError('select at least one core orbital')
    if active is not None:
        if len(active) != 2:
            raise ValueError('active needs an occupied and a virtual entry')
        if np.ndim(active[0]) == 0:
            qo, qv = _frontier(no, active[0], True), _frontier(nv, active[1], False)
            if core is not None:
                if active[0] != len(core):
                    raise ValueError('the active hole count must equal the number of core orbitals')
                qo = np.eye(no)[:, holes]
        else:
            qo, qv = _columns(active[0], no), _columns(active[1], nv)
        if np.any(abs(qo[~holes]) > 1e-8):
            raise ValueError('active holes must be core orbitals')
        occupations = None, None
    h, fock, ovov, oovv = _intermediates(cc, eris)
    if active is None:
        xp, vectors = array_module(fock), []
        ix = xp.asarray(np.flatnonzero(np.repeat(holes, nv)))
        for triplet in ((False, True) if average == 'both' else (False,)):
            a = _cis_matrix(fock, ovov, oovv, no, triplet, xp).reshape(no*nv, no*nv)
            x = np.zeros((nroots, no, nv))
            x[:, holes] = _eigenpairs(a[ix[:, None], ix], nroots, tol,
                                      max_cycle)[1].reshape(nroots, -1, nv)
            vectors.append(x)
        (qo, occ_h), (qv, occ_p) = _natural_active(vectors, othresh, vthresh)
        occupations = occ_h, occ_p
    solve = _charged_roots if charged_solver is None else charged_solver
    out = []
    for sector, q in (('IP', qo), ('EA', qv)):
        cvs = core if sector == 'IP' else None
        e, r1, r2, res = solve(cc, h, q, sector, tol, max_cycle, cvs)
        weight = _weights(r1, r2, sector)
        keep = weight >= (min_singles if cvs is None else 0)
        need = keep if exclusion == 'project' else np.ones_like(keep)
        if np.any(res[need] > max(10 * tol, 1e-9)):
            raise RuntimeError(f'{sector}-EOM-CCSD roots did not converge, residuals {res}. '
                               'Change the active space or max_cycle.')
        if not keep.any():
            raise RuntimeError(f'no {sector} root passes min_singles, weights {weight}')
        q, s1, s2 = _normalize(q, r1, r2, keep, exclusion)
        out.append((Charged(e, weight, keep, res, r1), s1, s2, q))
    ip, ea = out
    return STEOM(cc, h, ip[:3], ea[:3], ip[3], ea[3], occupations,
                 None if core is None else holes)


def transition_dipoles(cc, result):
    """CIS-like length dipoles sqrt(2) sum_ia C_ia <i|r|a> in atomic units.

    Only the normalized right vector enters. The CC density, Lambda and S do
    not contribute, so these are estimates and not STEOM transition moments.
    """
    if result.triplet:
        return np.zeros((len(result.energies), 3))
    mo = host(cc.mo_coeff)[:, host(cc.get_frozen_mask())]
    no = cc.t1.shape[0]
    r = np.einsum('xpq,pi,qa->xia', cc.mol.intor_symmetric('int1e_r', comp=3),
                  mo[:, :no], mo[:, no:], optimize=True)
    return -np.sqrt(2) * np.einsum('nia,xia->nx', result.vectors, r)


def oscillator_strengths(cc, result):
    """CIS-like length oscillator strengths 2/3 w |mu|^2 (see transition_dipoles)."""
    mu = transition_dipoles(cc, result)
    return 2 / 3 * result.energies * np.einsum('nx,nx->n', mu, mu)


def _left_vectors(model, result, left):
    """Left vectors with sum_ia L[k, ia] C[l, ia] = delta_kl."""
    n, c = len(result.energies), result.vectors
    flat = c.reshape(n, -1)
    if left == 'inverse':
        return np.linalg.pinv(flat).T.reshape(c.shape)
    from .ueom_dyson import _pair
    a = model.singles_hamiltonian(False, 'steom')
    tol = max(1e-9, float(result.residuals.max()))
    e, v, _ = model._roots(a.T, n, result.valence, tol, 200)
    return _pair(result.energies, flat, e, v).reshape(c.shape)


def _doubles(model, c, xp):
    """Doubles x[i,j,a,b] of {exp S} C: operator 1/2 x E_ai E_bj."""
    ein = _einsum(xp)
    s, t = xp.asarray(model._s[1]), xp.asarray(model._t[1])
    hole = c.T @ xp.asarray(model.active_occ)
    part = c @ xp.asarray(model.active_vir)
    x = ein('am,ijbm->ijab', hole, s) + ein('ie,jabe->ijab', part, t)
    return (x + x.transpose(1, 0, 3, 2)) / np.sqrt(2)


def _exchange(x):
    return 2*x - x.transpose(0, 1, 3, 2)


def _to_ground(left, t1, t2, xp):
    """<0| L1 exp(-T) E_pq exp(T) |0>."""
    ein, no, r2 = _einsum(xp), len(t1), np.sqrt(2)
    g = xp.zeros((sum(t1.shape),)*2)
    g[no:, :no] = r2 * left.T
    g[:no, :no] = -r2 * t1 @ left.T
    g[no:, no:] = r2 * left.T @ t1
    g[:no, no:] = r2 * (ein('nf,nlfd->ld', left, _exchange(t2)) - t1 @ left.T @ t1)
    return g


def _between(left, right, t1, x, xp):
    """Connected <0| L1 {exp S}^-1 exp(-T) E_pq exp(T) {exp S} R1 |0>."""
    ein, no = _einsum(xp), len(t1)
    g = xp.zeros((sum(t1.shape),)*2)
    g[:no, :no] = -right @ left.T
    g[no:, no:] = left.T @ right
    g[:no, no:] = (np.sqrt(2) * ein('nf,nlfd->ld', left, _exchange(x))
                   - t1 @ left.T @ right - right @ left.T @ t1)
    return g


def densities(model, result, *, left='exact', l2=True):
    """STEOM-CCSD densities of singlets, Ghosh et al., Mol. Phys. 118, e1818858.

    The ground-state left vector is approximated by T. l2 adds its doubles,
    and first-order left doubles from S to the state densities. left='exact'
    solves the left eigenproblem. 'inverse' takes the generalized inverse of
    the given right vectors, which depends on the number of roots.
    """
    if result.triplet or result.method != 'steom':
        raise NotImplementedError('densities are available for STEOM-CCSD singlets')
    if left not in ('exact', 'inverse'):
        raise ValueError("left must be 'exact' or 'inverse'")
    lv, h = _left_vectors(model, result, left), model._h
    xp = array_module(h.Fov)
    ein = _einsum(xp)
    t1, t2 = xp.asarray(h.t1), xp.asarray(h.t2)
    no, r2 = len(t1), np.sqrt(2)
    lam = r2 * t1
    base, tt, gg = _to_ground(lam, t1, t2, xp), _exchange(t2), _exchange(h.Woovv)
    out = [], [], [], []
    for w, c, y in zip(result.energies, result.vectors, lv):
        c, y = xp.asarray(c), xp.asarray(y)
        x = _doubles(model, c, xp)
        r0 = float(r2 * ein('ia,ia->', h.Fov, c) + ein('ijab,ijab->', gg, x)) / w
        right = _between(lam, c, t1, x, xp) + r0 * base
        right[:no, no:] += r2 * c
        state = _between(y, c, t1, x, xp)
        state[:no, no:] += 2 * t1
        if l2:
            right[no:, :no] += r2 * ein('nlfd,ld->fn', tt, c)
            z = _exchange(_doubles(model, y, xp))
            state[no:, :no] += r2 * ein('nlfd,ld->fn', z, c)
        down = _to_ground(y, t1, t2, xp)
        for dest, g in zip(out, (right, down, state + r0 * down)):      # R = r0 + R1
            dest.append(host(g))
        out[3].append(r0)
    base[:no, no:] += 2 * t1
    return Densities(*(np.asarray(x) for x in out[:3]), host(base), np.asarray(out[3]))


def properties(model, result, *, left='exact', l2=True):
    """Length dipoles, oscillator strengths and unrelaxed state dipoles."""
    d, cc = densities(model, result, left=left, l2=l2), model._cc
    mol = cc.mol
    mo = host(cc.mo_coeff)
    c, core = mo[:, host(cc.get_frozen_mask())], host(cc.mo_occ) > 0
    ao = mol.intor_symmetric('int1e_r', comp=3)
    r = np.einsum('xpq,pi,qj->xij', ao, c, c, optimize=True)
    right, lv, state = (-np.einsum('kpq,xpq->kx', g, r) for g in (d.right, d.left, d.state))
    scf = mol.atom_charges() @ mol.atom_coords()
    scf = scf - 2 * np.einsum('xpq,pi,qi->x', ao, mo[:, core], mo[:, core], optimize=True)
    f = 2 / 3 * result.energies * np.einsum('kx,kx->k', right, lv)
    ground = scf - np.einsum('pq,xpq->x', d.ground, r)
    return Properties(right, lv, f, ground, scf + state)
