"""Genealogical CSF spaces for ROCIS on a reference CSF with any spin coupling."""
from functools import lru_cache
from itertools import combinations, product

import numpy as np
from pyscf.fci import cistring

from ._rocis_space import parity
from .csf_rohf import ci_vector
from .rohf_cis import _window

CLASSES = ('is', 'sa', 'ia', 'ista')
SPACES = ('published', 'couplings', 'complete')


@lru_cache(maxsize=None)
def _paths(n, spin):
    """All sign sequences of n electrons that end at 2S=spin."""
    paths = [((), 0)]
    for left in range(n-1, -1, -1):
        paths = [(p+(s,), k+s) for p, k in paths for s in (1, -1)
                 if k+s >= 0 and abs(k+s-spin) <= left]
    return tuple(p for p, k in paths if k == spin)


@lru_cache(maxsize=None)
def _vectors(n, spin):
    """Alpha masks at M=S and the matrix (determinants, CSFs) of all couplings.

    The phase between the PySCF string order and alpha-then-beta masks is
    constant within one configuration.
    """
    if not n:
        return (0,), np.ones((1, 1))
    na = (n+spin)//2
    masks = tuple(sum(1 << k for k in up) for up in combinations(range(n), na))
    a = [cistring.str2addr(n, na, m) for m in masks]
    b = [cistring.str2addr(n, n-na, (1 << n)-1-m) for m in masks]
    return masks, np.array([ci_vector(p)[a, b] for p in _paths(n, spin)]).reshape(-1, len(masks)).T


def _determinants(occupation, spin):
    """Alpha-then-beta masks of one configuration in the order of _vectors."""
    n = len(occupation)
    opened = [k for k, x in enumerate(occupation) if x == 1]
    closed = sum(1 << k for k, x in enumerate(occupation) if x == 2)
    out = []
    for mask in _vectors(len(opened), spin)[0]:
        up = sum(1 << p for k, p in enumerate(opened) if mask >> k & 1)
        down = sum(1 << p for k, p in enumerate(opened) if not mask >> k & 1)
        out.append(closed | up | (closed | down) << n)
    return out


def _excite(state, q, p, n):
    """Singlet operator E_qp on a dictionary of determinants."""
    out = {}
    for det, x in state.items():
        for s in (0, n):
            if det >> (p+s) & 1:
                mid = det ^ 1 << (p+s)
                if not mid >> (q+s) & 1:
                    new = mid | 1 << (q+s)
                    out[new] = out.get(new, 0.)+x*parity(det, p+s)*parity(new, q+s)
    return out


@lru_cache(maxsize=None)
def _connected(signs, kind, t, u):
    """Couplings with a nonzero matrix element with the reference CSF.

    Prototype with one closed and one virtual orbital. t accepts from the
    closed orbital and u donates to the virtual one. A pair of replacements
    counts in both pairings, E_ti E_au and E_ai E_tu.
    """
    s, spin = len(signs), sum(signs)
    n = s+2
    chains = {'ia': [[(n-1, 0)]], 'sa': [[(n-1, u)]], 'is': [[(t, 0)]],
              'ista': [[(n-1, u), (t, 0)], [(n-1, 0), (t, u)]]}[kind]
    found = set()
    for steps in chains:
        occ = [2, *(1,)*s, 0]
        state = dict(zip(_determinants(occ, spin),
                         _vectors(s, spin)[1][:, _paths(s, spin).index(signs)]))
        for q, p in steps:
            state = _excite(state, q, p, n)
            occ[q] += 1
            occ[p] -= 1
        x = np.array([state.get(k, 0.) for k in _determinants(occ, spin)])
        found.update(np.flatnonzero(abs(x @ _vectors(occ.count(1), spin)[1]) > 1.e-10).tolist())
    return tuple(sorted(found))


def _configurations(d, s, v, donors, acceptors, classes, change, kind):
    """Yield (class, orbitals, occupation) in active order."""
    ref = (2,)*d+(1,)*s+(0,)*v
    virtual = range(d+s, d+s+v)

    def moved(*pairs):
        occ = list(ref)
        for i, a in pairs:
            occ[i] -= 1
            occ[a] += 1
        return tuple(occ)

    if kind == 'complete':
        # Hole in the donors, particle in the virtual window, any SOMO occupation.
        for i, a in product((None, *range(d)), (None, *virtual)):
            outer = [(2,)*d, (0,)*v]
            electrons = s+(i is not None)-(a is not None)
            if i is not None:
                outer[0] = tuple(1 if k == i else 2 for k in range(d))
            if a is not None:
                outer[1] = tuple(1 if k == a else 0 for k in virtual)
            for occ in product((2, 1, 0), repeat=s):
                if sum(occ) == electrons:
                    full = outer[0]+occ+outer[1]
                    label = ('ref' if full == ref else
                             {(0, 0): 'ss', (1, 0): 'is', (0, 1): 'sa', (1, 1): 'ia'}
                             [i is not None, a is not None])
                    yield label, tuple(k for k in (i, a) if k is not None), full
        return
    if not change:
        yield 'ref', (), ref
    elif change < 0:
        yield 'ss', (), ref
        for t, u in product(donors, acceptors):
            if t != u:
                yield 'ss', (t, u), moved((t, u))
    for name, pairs in (('is', product(range(d), acceptors)), ('sa', product(donors, virtual)),
                        ('ia', product(range(d), virtual))):
        if name in classes:
            for pair in pairs:
                yield name, pair, moved(pair)
    if not change and 'ista' in classes:
        for i, a, t, u in product(range(d), virtual, acceptors, range(d, d+s)):
            if t != u:
                yield 'ista', (i, t, u, a), moved((i, t), (u, a))


def space(signs, closed, nmo, orbwin, classes, change, limit, kind):
    """Select the CSFs of one spin. Closed donors precede SOMOs and virtuals."""
    signs = tuple(signs)
    s = len(signs)
    occ = np.array([2]*closed+[1]*s+[0]*(nmo-closed-s))
    lo, hi, start, stop = _window(occ, orbwin)
    idx = np.arange(nmo)
    active = np.concatenate((idx[(occ == 2) & (idx >= lo) & (idx <= hi)], idx[occ == 1],
                             idx[(occ == 0) & (idx >= start) & (idx <= stop)]))
    d = int(np.sum(occ[active] == 2))
    v = len(active)-d-s
    donors = [k for k in range(d, d+s) if lo <= active[k] <= hi]
    acceptors = [k for k in range(d, d+s) if start <= active[k] <= stop]
    if kind not in SPACES:
        raise ValueError(f'space must be one of {SPACES}')
    if (classes is not None and (isinstance(classes, str) or not classes
                                 or any(k not in CLASSES for k in classes))):
        raise ValueError(f'choose excitation classes from {CLASSES}')
    if kind == 'complete' and (classes is not None or len(donors) != s or len(acceptors) != s):
        raise ValueError("space='complete' needs all SOMOs in both windows and all classes")
    spin = sum(signs)+2*change
    if spin < 0:
        raise ValueError('the reference spin is too low for S-1')
    records, ndet, ncsf = [], 0, 0
    for name, mos, occupation in _configurations(d, s, v, donors, acceptors,
                                                 CLASSES if classes is None else classes,
                                                 change, kind):
        n = occupation.count(1)
        if n < spin:
            continue
        # Published S: couplings reached from the reference. S+1 and S-1: all.
        if change or kind != 'published':
            pick = tuple(range(len(_paths(n, spin))))
        elif name == 'ref':
            pick = (_paths(s, spin).index(signs),)
        else:
            t, u = dict(ia=(0, 0), sa=(0, mos[0]-d+1)).get(name) or (
                mos[1]-d+1, mos[2]-d+1 if name == 'ista' else 0)
            pick = _connected(signs, name, t, u)
        if not pick:
            continue
        ndet += len(_vectors(n, spin)[0])
        ncsf += len(pick)
        if 8.e-6*ndet**2 > limit:
            raise MemoryError('ROCIS determinant space exceeds max_memory')
        records.append((name, mos, occupation, pick))
    if not ncsf or (not change and ncsf == 1):
        raise ValueError('empty ROCIS excitation space')
    spec = dict(active=active, ndet=ndet, ncsf=ncsf, spin=spin, change=change, space=kind,
                lower_space=kind, occupation=(2,)*d+(1,)*s+(0,)*v)
    spec['basis'] = _basis(records, active, spin, ndet, ncsf)
    spec['couplings'] = [_pattern(occupation, _paths(occupation.count(1), spin)[k])
                         for _, _, occupation, pick in records for k in pick]
    return spec


def _pattern(occupation, path):
    """Occupation and coupling of the active orbitals, as in the CSF input."""
    signs = iter(path)
    return ''.join(str(x) if x != 1 else '+' if next(signs) > 0 else '-' for x in occupation)


def _basis(records, active, spin, ndet, ncsf):
    dets, labels = [], []
    u = np.zeros((ndet, ncsf))
    for name, mos, occupation, pick in records:
        rows = _determinants(occupation, spin)
        block = _vectors(occupation.count(1), spin)[1][:, pick]
        u[len(dets):len(dets)+len(rows), len(labels):len(labels)+len(pick)] = block
        dets += rows
        labels += [(name, *(int(active[k]) for k in mos))]*len(pick)
    return dets, u, labels
