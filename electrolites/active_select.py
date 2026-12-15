"""DMET-CAS and APC-N active spaces from molecular SCF references.

The orbital matrix stays on the input backend. Small spectra, ranking and
diagnostic arrays are on the host. See docs/M3_ACTIVE_SELECTION.md.
"""
from math import comb
from numbers import Integral

import numpy as np

from ._population import array_module, host, real_array

__all__ = ['apc', 'dmet_cas']


def _reference(mf):
    if hasattr(mf.mol, 'lattice_vectors'):
        raise NotImplementedError('only molecular orbitals are supported')
    if mf.mo_coeff is None or not mf.converged:
        raise ValueError('converge the SCF before selecting an active space')
    xp = array_module(mf.mo_coeff[0])
    c = real_array(xp, mf.mo_coeff, 'MO coefficients')
    occ = host(mf.mo_occ)
    if (c.ndim not in (2, 3) or (c.ndim == 3 and c.shape[0] != 2)
            or c.shape[-2] != mf.mol.nao or occ.shape != c.shape[:-2]+c.shape[-1:]):
        raise ValueError('expected spatial restricted or alpha/beta orbitals')
    if mf.mol.spin < 0:
        raise NotImplementedError('choose the alpha-majority spin sector')
    return xp, c, occ


def _space(mol, mo, ncore, ncas, **info):
    na, nb = (int(x-ncore) for x in mol.nelec)
    if (ncore < 0 or ncore+ncas > mo.shape[1] or not 0 <= nb <= na <= ncas):
        raise ValueError('active space cannot accommodate the molecular spin and electron count')
    return dict(ncore=int(ncore), ncas=int(ncas), nelecas=na+nb, nelec=(na, nb), mo=mo,
                backend='cpu' if array_module(mo) is np else 'gpu', **info)


def _indices(mol, labels):
    if isinstance(labels, str):
        labels = [labels]
    labels = list(labels)
    if not labels:
        raise ValueError('empty impurity')
    if all(isinstance(x, str) for x in labels):
        matches = [mol.search_ao_label(x) for x in labels]
        if any(len(found) == 0 for found in matches):
            raise ValueError('each impurity pattern must match at least one AO')
        idx = np.unique(np.concatenate(matches))
    elif all(isinstance(x, Integral) and not isinstance(x, bool) for x in labels):
        idx = np.asarray(labels, dtype=int)
    else:
        raise ValueError('use AO label patterns or zero-based AO indices')
    if (len(idx) == 0 or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= mol.nao):
        raise ValueError('impurity needs unique, in-range AO indices or matching labels')
    return np.sort(idx)


def _orth(mol, s, method, xp):
    from pyscf.lo import orth
    if method not in ('lowdin', 'meta_lowdin'):
        raise ValueError("choose 'lowdin' or 'meta_lowdin'")
    if xp is np:
        return orth.orth_ao(mol, method=method, pre_orth_ao='ANO', s=s)
    from .population import orth_ao_meta_lowdin, _lowdin
    if method == 'meta_lowdin':
        return orth_ao_meta_lowdin(mol, pre_orth_method='ANO', s=s)
    pre = xp.asarray(orth.restore_ao_character(mol, 'ANO'))
    return pre @ _lowdin(pre.T @ s @ pre)


def _bath_cut(occ, nimp, nelec, spin, threshold, cutoff):
    """Choose a near-integer active occupation compatible with doubly occupied core."""
    nb = int(np.count_nonzero((occ > cutoff) & (occ < 2-cutoff)))
    cumulative = np.r_[nimp, nimp + np.cumsum(occ[:nb])]
    for k, total in enumerate(cumulative):
        count = int(np.rint(total))
        tail = k == nb or min(occ[k], 2-occ[k]) < threshold
        if (tail and abs(total-count) < threshold and (nelec-count) % 2 == 0
                and spin <= count <= nelec):
            return k, (nelec-count)//2, float(total-count)
    raise ValueError('no spin-compatible integer bath cut, decrease occ_cutoff or adjust threshold')


def dmet_cas(mf, impurity, *, dm=None, threshold=.05, occ_cutoff=1e-6,
             orth_method='meta_lowdin', canonicalize=True, freeze_imp=False):
    """Choose a DMET impurity and entangled bath for a CAS calculation.

    impurity gives PySCF AO patterns or unique zero-based indices. Use
    a total or spin-resolved real AO density. Environment natural orbitals
    are ranked by proximity of their occupation to one. The Löwdin bases
    include the ANO pre-projection used by PySCF. Canonicalization uses
    the reference MO energies (alpha for unrestricted references).
    freeze_imp keeps the impurity and bath in separate canonical blocks.
    """
    if not 0 <= occ_cutoff < threshold < 1:
        raise ValueError('require 0 <= occ_cutoff < threshold < 1')
    mol = mf.mol
    xp, c, _ = _reference(mf)
    indices = _indices(mol, impurity)
    env = np.setdiff1d(np.arange(mol.nao), indices)
    s = real_array(xp, mf.get_ovlp(), 'overlap')
    d = real_array(xp, mf.make_rdm1() if dm is None else dm, 'density')
    if d.shape == (2, mol.nao, mol.nao):
        d = d.sum(axis=0)
    if d.shape != s.shape or not bool(xp.allclose(d, d.T, rtol=0, atol=1e-9)):
        raise ValueError('expected a symmetric molecular AO density')
    basis = _orth(mol, s, orth_method, xp)
    inverse = basis.T @ s
    if not bool(xp.allclose(inverse @ basis, xp.eye(mol.nao), rtol=0, atol=1e-8)):
        raise ValueError('DMET-CAS requires a linearly independent AO basis')
    d = inverse @ d @ inverse.T
    if abs(float(d.trace()) - mol.nelectron) > 1e-6:
        raise ValueError('density trace disagrees with molecular electron count')

    def block(idx):
        if not len(idx):
            return np.empty(0), basis[:, :0]
        n, u = xp.linalg.eigh(d[xp.ix_(xp.asarray(idx), xp.asarray(idx))])
        return host(n), basis[:, idx] @ u

    oi, ci = block(indices)
    oe, ce = block(env)
    if min(oi[0], oe.min(initial=0.)) < -1e-7 or max(oi[-1], oe.max(initial=2.)) > 2+1e-7:
        raise ValueError('unphysical impurity or bath occupations')
    order = np.argsort(abs(oe-1), kind='stable')
    oe, ce = oe[order], ce[:, order]
    nb, nc, error = _bath_cut(oe, oi.sum(), mol.nelectron, mol.spin, threshold, occ_cutoff)
    remaining = ce[:, nb + np.argsort(-oe[nb:], kind='stable')]
    imp, bath = ci[:, ::-1], ce[:, :nb]
    blocks = [remaining[:, :nc], imp, bath, remaining[:, nc:]]
    if not freeze_imp:
        blocks[1:3] = [xp.hstack((imp, bath))]
    if canonicalize or freeze_imp:
        e = real_array(xp, mf.mo_energy, 'MO energies')
        if c.ndim == 3:
            c, e = c[0], e[0]
        sc = s @ c
        fock = (sc * e) @ sc.T
        blocks = [b @ xp.linalg.eigh(b.T @ fock @ b)[1] if b.shape[1] else b for b in blocks]
    return _space(mol, xp.hstack(blocks), nc, len(indices)+nb,
                  impurity=indices, nimp=len(indices), nbath=nb, impurity_occ=oi[::-1],
                  bath_occ=oe, occupation_error=error, orth_method=orth_method,
                  boundary=(float(oe[nb-1]) if nb else None, float(oe[nb]) if nb < len(oe) else None))


def _entropy(t, xp):
    """Binary entropy of a normalized reference plus its pair configurations."""
    w = t / (1+t)
    p = 1 / (1+t)
    return -w * xp.log(xp.where(w > 0, w, 1.)) - p * xp.log(p)


def _rank(f, k, occ, n, eps, xp):
    doubly, singly, virtual = (np.flatnonzero(occ == i) for i in (2, 1, 0))
    if len(doubly) == 0 or n >= len(virtual):
        raise ValueError('APC-N needs a doubly occupied orbital and more than n virtuals')
    coupling = .5 * k[virtual]
    delta = f[virtual][None, :] - f[doubly][:, None]
    hyp = xp.hypot(delta, coupling)
    # Rationalize the negative-gap branch to avoid cancellation.
    if bool(xp.any((coupling == 0) & (delta <= 0))):
        raise ValueError('undefined APC for uncoupled, degenerate or inverted orbital pair')
    coeff = xp.where(delta >= 0, coupling / xp.where(delta >= 0, hyp+delta, 1.),
                     (hyp-delta) / xp.where(coupling != 0, coupling, 1.))
    weight = coeff**2
    if not bool(xp.isfinite(weight).all()):
        raise ValueError('nonfinite APC pair weights')
    # Virtual scores do not depend on other virtuals. Removing the top N
    # columns reproduces the sequential promotions with one score evaluation.
    virtual_score = host(_entropy(weight.sum(axis=0), xp))
    order = np.argsort(-virtual_score, kind='stable')
    removed, kept = order[:n], order[n:]
    score = np.zeros(len(occ))
    score[virtual[kept]] = virtual_score[kept]
    score[doubly] = host(_entropy(weight[:, kept].sum(axis=1), xp))
    peak = score.max() + (eps if len(singly) or n else 0.)
    score[singly] = peak + 2*eps - np.arange(len(singly)) * eps * .01
    score[virtual[removed]] = peak + eps - np.arange(n) * eps * .01
    return score, virtual[removed]


def _csfs(ne, no):
    # Minimal-spin CSF count used as the PySCF size budget, even for
    # higher-spin targets. Python integers keep this exact for large spaces.
    a, b = (ne+1)//2, ne//2
    return comb(no, a)*comb(no, b) - (comb(no, a+1)*comb(no, b-1) if b else 0)


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _choose(occ, score, max_size, fixed):
    """Select a legal active set, pinning every singly occupied orbital."""
    doubly, singly, virtual = (np.flatnonzero(occ == i) for i in (2, 1, 0))
    if _integer(max_size):
        if fixed or max_size <= 0:
            raise ValueError('fixed selection needs (electrons, orbitals), or give a positive cap')
        budget = int(max_size)
        def measure(ne, no):
            return no
    else:
        if not (isinstance(max_size, (list, tuple)) and len(max_size) == 2
                and all(_integer(x) for x in max_size) and 0 < max_size[0] < 2*max_size[1]):
            raise ValueError('max_size must be a positive orbital cap or (electrons, orbitals)')
        ne, no = map(int, max_size)
        if fixed:
            nd, odd = divmod(ne-len(singly), 2)
            nv = no-len(singly)-nd
            if odd or not 0 <= nd <= len(doubly) or not 0 <= nv <= len(virtual):
                raise ValueError('requested CAS is incompatible with spin or available orbitals')
            doc = doubly[np.argsort(-score[doubly], kind='stable')[:nd]]
            vir = virtual[np.argsort(-score[virtual], kind='stable')[:nv]]
            return np.sort(np.concatenate((doc, singly, vir)))
        budget = _csfs(ne, no)
        measure = _csfs
    keep = np.ones(len(occ), dtype=bool)
    ne, no = int(occ.sum()), len(occ)
    for i in np.argsort(score, kind='stable'):
        if measure(ne, no) <= budget:
            break
        if occ[i] != 1 and 0 < ne-occ[i] < 2*(no-1):
            keep[i] = False
            ne, no = ne-int(occ[i]), no-1
    if measure(ne, no) > budget:
        raise ValueError('APC budget too small to preserve singly occupied orbitals and spin')
    return np.flatnonzero(keep)


def apc(mf, max_size=(8, 8), *, n=2, fixed=False, eps=1e-3):
    """APC-N ranking and selection following the PySCF spatial-orbital convention.

    With fixed=True, max_size specifies an exact (electrons, orbitals)
    target. Otherwise it gives a reference CSF count or an integer orbital
    cap. The returned active_idx is zero-based in the input orbitals.
    Unrestricted references use alpha orbitals, average F and summed K.
    Singly occupied orbitals are always retained.
    """
    if not _integer(n) or n < 0 or not np.isfinite(eps) or eps <= 0:
        raise ValueError('use a nonnegative integer n and a finite positive eps')
    xp, c, occ = _reference(mf)
    if occ.ndim == 2:
        if (not np.isin(occ, (0, 1)).all() or np.any(occ[1] > occ[0])):
            raise ValueError('APC requires nested integer occupations in alpha and beta')
        c, occ = c[0], occ.sum(axis=0)
    if (not np.isin(occ, (0, 1, 2)).all() or (occ == 1).sum() != mf.mol.spin
            or occ.sum() != mf.mol.nelectron):
        raise ValueError('APC requires integer high-spin determinant occupations')
    f = real_array(xp, mf.get_fock(), 'Fock matrix')
    k = real_array(xp, mf.get_k(mf.mol, mf.make_rdm1()), 'exchange matrix')
    if f.ndim == 3:
        f = f.mean(axis=0)
    if k.ndim == 3:
        k = k.sum(axis=0)
    fdiag, kdiag = ((c * (a @ c)).sum(axis=0) for a in (f, k))
    score, promoted = _rank(fdiag, kdiag, occ, n, eps, xp)
    active = _choose(occ, score, max_size, fixed)
    excluded = np.ones(len(occ), dtype=bool)
    excluded[active] = False
    core = np.flatnonzero(excluded & (occ == 2))
    virtual = np.flatnonzero(excluded & (occ == 0))
    order = np.concatenate((core, active, virtual))
    boundary = {}
    for label, count in [('doubly', 2), ('virtual', 0)]:
        inside = score[~excluded & (occ == count)]
        outside = score[excluded & (occ == count)]
        boundary[label] = (float(inside.min()) if len(inside) else None,
                           float(outside.max()) if len(outside) else None)
    return _space(mf.mol, c[:, order], len(core), len(active), active_idx=active,
                  order=order, entropies=score, promoted=promoted, boundary=boundary)
