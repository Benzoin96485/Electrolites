"""Core-valence separation for IP and neutral EOM-CCSD.

Keep determinants with at least one selected hole. Indices are zero-based
columns of the full CC reference, including any frozen orbitals. The
selected holes must be active. See docs/M3_CVS.md.
"""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Space:
    """The selected entries of a full PySCF EOM vector in packing order."""

    sector: str
    spin: str | None
    full_size: int
    indices: np.ndarray
    singles: np.ndarray  # locations *within* indices

    @property
    def size(self):
        return len(self.indices)

    def restrict(self, vectors):
        """Gather a full host vector or batch into the projected space."""
        x = np.asarray(vectors)
        if x.ndim == 0 or x.shape[-1] != self.full_size:
            raise ValueError(f'expected full vectors of length {self.full_size}')
        return x[..., self.indices]

    def expand(self, vectors):
        """Restore the full host layout with zeros outside the CVS space."""
        x = np.asarray(vectors)
        if x.ndim == 0 or x.shape[-1] != self.size:
            raise ValueError(f'expected CVS vectors of length {self.size}')
        out = np.zeros((*x.shape[:-1], self.full_size), dtype=x.dtype)
        out[..., self.indices] = x
        return out


@dataclass(frozen=True)
class Roots:
    """One row per root. Energies are in Eh and vectors use the full layout."""

    energies: np.ndarray
    vectors: np.ndarray
    converged: np.ndarray
    space: Space


def _columns(selection):
    if np.isscalar(selection):
        selection = (selection,)
    try:
        cols = list(selection)
    except TypeError as exc:
        raise ValueError('core must contain integer MO indices') from exc
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           for i in cols):
        raise ValueError('core must contain integer MO indices')
    if len(cols) != len(set(cols)):
        raise ValueError('repeated core orbital')
    return cols


def _holes(mask, no, cols):
    active = np.flatnonzero(mask)[:no]
    if not set(cols).issubset(active):
        raise ValueError('selected core orbitals must be occupied and unfrozen')
    return np.isin(active, cols)


def _selections(core, unrestricted):
    """Canonicalize column iterables once, preserving spin-specific choices."""
    if isinstance(core, Mapping):
        if not unrestricted:
            raise ValueError('spin-dependent core selections require unrestricted CCSD')
        if set(core) - {'alpha', 'beta'}:
            raise ValueError('core spin keys must be alpha or beta')
        return _columns(core.get('alpha', ())), _columns(core.get('beta', ()))
    return (_columns(core),) * (2 if unrestricted else 1)


def _singlet_doubles(holes, nv):
    # Lower triangle of (ia,jb), including the diagonal. Generate only
    # retained entries, avoiding two dense (ov)^2 triangle-index arrays.
    rows = np.flatnonzero(np.repeat(holes, nv))
    for i, selected in enumerate(holes):
        lo, hi = i * nv, (i + 1) * nv
        if selected:
            yield np.arange(lo*(lo+1)//2, hi*(hi+1)//2)
        else:
            cols = rows[:np.searchsorted(rows, lo)]
            if len(cols):
                p = np.arange(lo, hi)
                yield ((p*(p+1)//2)[:, None] + cols).ravel()


def space(cc, core, sector='IP', spin=None):
    """Build a CVS projector for a PySCF or Electrolites CCSD reference.

    A shared integer or sequence selects the same MO columns in both
    spins. For unrestricted references a mapping with keys 'alpha' and
    'beta' selects the columns independently. A missing spin selects no
    holes in that channel. For IP, spin='alpha' or 'beta' additionally
    selects the net removed spin, including spectator-hole configurations.
    """
    sector = sector.upper()
    if sector not in ('IP', 'EE'):
        raise ValueError("CVS sector must be 'IP' or 'EE'")
    unrestricted = not np.isscalar(cc.nocc)
    if spin is not None and (not unrestricted or sector != 'IP'
                             or spin not in ('alpha', 'beta')):
        raise ValueError('spin selects alpha or beta removal for unrestricted IP only')
    masks = cc.get_frozen_mask()
    selections = _selections(core, unrestricted)
    if unrestricted:
        na, nb = map(int, cc.nocc)
        va, vb = int(cc.nmo[0])-na, int(cc.nmo[1])-nb
        a, b = (_holes(m, n, c) for m, n, c in zip(masks, (na, nb), selections))
        if not (a.any() or b.any()):
            raise ValueError('select at least one core orbital')
    else:
        na, va = int(cc.nocc), int(cc.nmo-cc.nocc)
        a = _holes(masks, na, selections[0])
        if not a.any():
            raise ValueError('select at least one core orbital')

    parts, singles = [], []
    offset = kept = 0

    def block(rows, width, single=False, include=True):
        nonlocal offset, kept
        rows = rows.ravel()
        if include and width:
            ix = np.flatnonzero(rows)
            if len(ix):
                part = offset + (ix[:, None]*width + np.arange(width)).ravel()
                if single:
                    singles.append(np.arange(kept, kept + len(part)))
                parts.append(part)
                kept += len(part)
        offset += len(rows)*width

    def pairs(h):
        i, j = np.tril_indices(len(h), -1)
        return h[i] | h[j]

    if not unrestricted:
        block(a, 1 if sector == 'IP' else va, single=True)
        if sector == 'IP':
            block(a[:, None] | a, va)
        else:
            parts.extend(offset + x for x in _singlet_doubles(a, va))
            offset += (na*va)*(na*va+1)//2
    elif sector == 'IP':
        # 1h alpha, beta, then 2h1p aaa, baa, abb, bbb.
        alpha, beta = spin != 'beta', spin != 'alpha'
        block(a, 1, single=True, include=alpha)
        block(b, 1, single=True, include=beta)
        block(pairs(a), va, include=alpha)
        block(b[:, None] | a, va, include=beta)
        block(a[:, None] | b, vb, include=alpha)
        block(pairs(b), vb, include=beta)
    else:
        # UCCSD packs alpha singles and pairs before beta singles and
        # pairs, followed by the full opposite-spin tensor.
        block(a, va, single=True)
        block(pairs(a), va*(va-1)//2)
        block(b, vb, single=True)
        block(pairs(b), vb*(vb-1)//2)
        block(a[:, None] | b, va*vb)
    if not parts:
        raise ValueError('empty CVS space for this sector and spin')
    return Space(sector, spin, offset, np.concatenate(parts),
                 np.concatenate(singles) if singles else np.empty(0, dtype=int))


def _initial(p, diag, nroots, koopmans, guess):
    """Build trial vectors directly in the compact space."""
    import cupy as cp
    from electrolites.dfueom import _complete_ties

    if guess is not None:
        x = cp.asarray(guess)
        if x.shape != (nroots, p.full_size) or cp.iscomplexobj(x):
            raise ValueError(f'expected {nroots} full real guesses of length {p.full_size}')
        x = x[:, cp.asarray(p.indices)].astype(cp.float64, copy=False)
        norm = cp.linalg.norm(x, axis=1)
        if not bool(cp.all(cp.isfinite(norm) & (norm > 0))):
            raise ValueError('each projected guess must be finite and nonzero')
        x /= norm[:, None]
        if np.linalg.matrix_rank(cp.asnumpy(x @ x.T)) < nroots:
            raise ValueError('linearly dependent projected guesses')
        return x
    if koopmans:
        if len(p.singles) < nroots:
            raise ValueError('too few core singles for the requested Koopmans roots')
        single = cp.asarray(p.singles)
        idx = single[cp.argsort(diag[single])[:nroots]]
    else:
        count = min(p.size, nroots + max(3, nroots//2))
        idx = cp.argsort(diag)[:count]
    x = cp.zeros((len(idx), p.size))
    x[cp.arange(len(idx)), idx] = 1.
    return x if koopmans else _complete_ties(x, diag, len(idx))


def _restricted_action(cc, sector, left):
    """Return a device diagonal and batched action in the full RHF layout."""
    import cupy as cp
    from electrolites import eom_gpu as eg

    if sector == 'IP':
        imds = eg._Imds(cc).make_ip()
        no = imds.nocc
        diag = cp.hstack([a.ravel() for a in eg._ip_diag(imds)])
        sigma = eg._lip_sigma if left else eg._ip_sigma

        def action(x):
            r2 = x[:, no:].reshape(len(x), no, no, imds.nvir)
            s1, s2 = sigma(imds, x[:, :no], r2)
            return cp.hstack((s1, s2.reshape(len(x), -1)))
        return diag, action

    imds = eg._make_ee(eg._Imds(cc), cc)
    d1, d2 = eg._ee_diag(imds, cc)
    diag = eg._pack_singlet(d1[None], d2[None])[0]
    del d1, d2
    if left:
        from electrolites import ccsd_lambda_gpu
        del imds
        imds = ccsd_lambda_gpu.make_intermediates(eg._Imds(cc))
        sigma = ccsd_lambda_gpu.lambda_linear
    else:
        sigma = eg._ee_sigma

    def action(x):
        x1, x2 = eg._unpack_singlet(x, imds.nocc, imds.nvir)
        return eg._pack_singlet(*sigma(imds, cc, x1, x2))
    return diag, action


def _run(eom, p, nroots, left, koopmans, guess, imds=None, diag=None):
    """Davidson on P H P. Only the transient sigma batches use full vectors."""
    import cupy as cp
    from pyscf.lib import logger
    from electrolites import dfueom, eom_gpu as eg
    from electrolites.fastccsd import _avail

    if not 1 <= nroots <= p.size:
        raise ValueError(f'nroots must be between 1 and {p.size}')
    if eom.max_cycle < 1 or eom.max_space < 1:
        raise ValueError('positive max_cycle and max_space required')
    if p.full_size != eom.vector_size():
        raise ValueError('CVS space and EOM vector layout disagree')
    if hasattr(eom, '_base_cc'):
        imds, diag = dfueom._action_data(eom, imds, diag, left)

        def action(x):
            return dfueom._sigma_batch(eom, imds, x, left=left)[1]
    else:
        diag, action = _restricted_action(eom._cc, p.sector, left)
    idx = cp.asarray(p.indices)
    diag = cp.asarray(diag)[idx]
    if cp.iscomplexobj(diag) or not bool(cp.isfinite(diag).all()):
        raise ValueError('CVS requires a finite real diagonal')
    x0 = _initial(p, diag, nroots, koopmans, guess)

    def projected(rows):
        # Budget full trial and output vectors independently of the
        # compressed subspace. EE also needs unpacked doubles and ladders.
        out = cp.empty_like(rows)
        start = 0
        while start < len(rows):
            per = (32 if p.sector == 'EE' else 8) * 8 * p.full_size
            batch = min(len(rows)-start, max(1, int(.5 * _avail() // per)))
            full = cp.zeros((batch, p.full_size))
            full[:, idx] = rows[start:start+batch]
            out[start:start+batch] = action(full)[:, idx]
            del full
            start += batch
        return out

    log = logger.new_logger(eom)
    log.info('CVS-%s active dimension %d / %d', p.sector, p.size, p.full_size)
    conv, w, vectors = eg._davidson_nosym(
        projected, x0, diag, nroots, eom.conv_tol, min(eom.conv_tol**.5, 1e-9),
        eom.max_cycle, eom.max_space + len(x0), log,
        target=guess is not None or koopmans)
    return Roots(np.asarray(w), p.expand(cp.asnumpy(vectors)), np.asarray(conv), p)


def solve(cc, core, sector='IP', nroots=1, *, spin=None, left=False,
          koopmans=False, guess=None, conv_tol=1e-11):
    """Projected EOM-IP or EE roots in the original full packed layout.

    Use DFUCCSD on UHF or high-spin ROHF, or GPU CCSD/DFCCSD on RHF.
    EE is spin-conserving for DFUCCSD and a singlet for RHF. Left RHF
    singlets use the Lambda metric. User guesses are full packed vectors.
    Check the returned convergence flags before using the energies.
    """
    from gpu4pyscf.cc import ccsd_incore
    from pyscf.lib import logger
    from electrolites import dfueom, eom_gpu as eg
    from electrolites.dfuccsd import DFUCCSD

    dfueom._check_nroots(nroots)
    if isinstance(nroots, bool) or conv_tol <= 0 or not np.isfinite(conv_tol):
        raise ValueError('positive nroots and finite positive conv_tol required')
    if not cc.converged:
        raise RuntimeError('converge CCSD before CVS-EOM')
    p = space(cc, core, sector, spin)
    if isinstance(cc, DFUCCSD):
        eom = cc.EOMIP() if p.sector == 'IP' else cc.EOMEESpinKeep()
    elif isinstance(cc, ccsd_incore.CCSDBase):
        eom = eg.EOMIP(cc) if p.sector == 'IP' else eg.EOMEESinglet(cc)
    else:
        raise TypeError('CVS requires GPU CCSD, DFCCSD or DFUCCSD')
    eom.conv_tol = conv_tol
    args = (eom, p, nroots, left, koopmans, guess)
    if p.sector == 'EE' and isinstance(cc, ccsd_incore.CCSDBase):
        return eg._on_pool(eg._drop_vvvv_on_oom)(cc, logger.new_logger(eom), _run, *args)
    return eg._on_pool(_run)(*args)


def _singlet_dual(vectors, no, nv):
    """Map singlet right vectors to the dual of the packed Lambda basis."""
    from pyscf.cc import ccsd

    dual = np.empty_like(vectors)
    for i, v in enumerate(vectors):
        r1, r2 = ccsd.vector_to_amplitudes(v, no+nv, no)
        # Sum over both (ia,jb) orders off the diagonal of the packed pair.
        t = 2*r2 - r2.swapaxes(2, 3)
        dual[i] = ccsd.amplitudes_to_vector(2*r1, 2*t)
        k = np.arange(no*nv)
        dual[i, no*nv + k*(k+3)//2] *= .5
    return dual


def absorption(cc, core, nroots=1, *, guess=None, koopmans=False, conv_tol=1e-11,
               with_density=False):
    """Length-gauge CVS-EE dipoles and oscillator strengths.

    Return the right Roots and a transition_properties dictionary. Use
    the full CCSD ground-state Lambda to impose ground-state orthogonality.
    Request both ordered active MO spin densities with with_density=True.
    """
    from electrolites import eom_gpu as eg

    if not np.isscalar(cc.nocc):
        from electrolites import ueom_properties
        from electrolites.dfuccsd import DFUCCSD
        if not isinstance(cc, DFUCCSD):
            raise TypeError('open-shell CVS requires DFUCCSD')
        if core is None:
            raise ValueError('select at least one core orbital')
        props, roots = eg._on_pool(ueom_properties._solve)(
            cc, nroots, core, koopmans, guess, conv_tol, with_density)
        return roots, props
    right = solve(cc, core, 'EE', nroots, guess=guess, koopmans=koopmans, conv_tol=conv_tol)
    if not right.converged.all():
        raise RuntimeError('right CVS-EE roots did not converge')
    left = solve(cc, core, 'EE', nroots, guess=right.vectors, left=True, conv_tol=conv_tol)
    if not left.converged.all():
        raise RuntimeError('left CVS-EE roots did not converge')
    props = _singlet_properties(cc, right.energies, right.vectors, left.energies,
                                left.vectors, with_density)
    return right, props


def _singlet_properties(cc, er, right, el, left, with_density):
    """Pair valence or CVS singlets in the spin-adapted metric."""
    from electrolites import ccsd_lambda_gpu, eom_gpu as eg
    from electrolites.ueom_dyson import _pair
    dual = _singlet_dual(right, cc.nocc, cc.nmo-cc.nocc)
    lv, order = _pair(er, dual, el, left, return_order=True)
    # Recompute Lambda so a previous triples correction cannot enter the
    # transition density, even on CC classes without a Lambda cache tag.
    conv, l1, l2 = ccsd_lambda_gpu.kernel(cc, max_cycle=cc.max_cycle, tol=cc.conv_tol_normt)
    cc.converged_lambda = conv
    if hasattr(cc, '_lambda_kind'):
        cc._lambda_kind = 'ccsd'
    if not conv:
        raise RuntimeError('ground-state CCSD Lambda did not converge')
    props = eg.transition_properties(cc, er, right, lv, l1, l2, with_density=with_density)
    if with_density:
        props.update(right=right, left=lv, e_left=el[order],
                     converged=np.ones(len(er), dtype=bool))
    return props
