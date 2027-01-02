"""Highest-weight spin bases for high-spin ROCIS spatial configurations."""
from itertools import combinations, product
from math import comb

import numpy as np
from scipy.linalg import block_diag

from .rohf_cis import _window


CLASSES = ('is', 'sa', 'ia', 'isa', 'ista')
# One projected spin flip per pair. The second omits open-to-open flips.
CONTRACTED = ('contracted', 'contracted_external')


def donor_windows(occ, orbwin):
    """RIXS uses two ordered occupied ranges and one common acceptor range."""
    if not isinstance(orbwin, (list, tuple, np.ndarray)) or np.shape(orbwin) != (6,):
        raise ValueError('RIXS orbwin requires six integer MO indices')
    a, b, start, stop = _window(occ, (*orbwin[:2], *orbwin[4:]))
    c, d, _, _ = _window(occ, orbwin[2:])
    if b >= c or np.any(occ[a:b+1] != 2) or np.any(occ[c:d+1] == 0):
        raise ValueError('choose disjoint ordered closed core and occupied second donors')
    return a, b, c, d, start, stop


def donor_mask(occ, orbwin):
    """Donor orbitals of one window or of two RIXS windows, and the acceptor range."""
    idx = np.arange(len(occ))
    if isinstance(orbwin, (list, tuple, np.ndarray)) and np.shape(orbwin) == (6,):
        a, b, c, d, start, stop = donor_windows(occ, orbwin)
        return ((idx >= a) & (idx <= b)) | ((idx >= c) & (idx <= d)), start, stop
    lo, hi, start, stop = _window(occ, orbwin)
    return (idx >= lo) & (idx <= hi), start, stop


def space(occ, orbwin, classes, change, limit, lower_space, *, virtual_count=None):
    """Order the active MOs by occupation. Retain all spin spectators."""
    if (classes is not None and (not isinstance(classes, (tuple, list, set, frozenset))
            or not classes or any(k not in CLASSES for k in classes))):
        raise ValueError(f'choose excitation classes from {CLASSES}')
    idx = np.arange(len(occ))
    donor, start, stop = donor_mask(occ, orbwin)
    closed = idx[(occ == 2) & donor]
    opened = idx[occ == 1]
    virtual = idx[(occ == 0) & (idx >= start) & (idx <= stop)]
    if virtual_count is not None:
        virtual = virtual[:virtual_count]
    active = np.concatenate((closed, opened, virtual))
    d, s, v = map(len, (closed, opened, virtual))
    donors = [u for u in range(d, d+s) if donor[active[u]]]
    acceptors = [u for u in range(d, d+s) if start <= active[u] <= stop]
    if change and classes is not None:
        raise ValueError('individual class switches apply to the reference spin only')
    if change < 0:
        if lower_space == 'core':
            if s < 2 or not d or donors or len(acceptors) != s:
                raise ValueError('core lower spin needs closed donors and all SOMOs (at least two) as acceptors')
        elif lower_space in CONTRACTED:
            if s < 2 or not (d or donors) or len(acceptors) != s:
                raise ValueError('contracted lower spin needs donors and all SOMOs (at least two) as acceptors')
        elif s < 2 or len(donors) != s or len(acceptors) != s:
            raise ValueError('lower spin requires at least two SOMOs and all SOMOs in both windows')
    selected = set(CLASSES if classes is None else classes)
    groups = _groups(d, s, v, donors, acceptors, selected, change, lower_space)
    spin = s+2*change
    ref = (2,)*d+(1,)*s+(0,)*v
    records = []
    ndet = ncsf = 0
    for kind, mos in groups:
        occupation = list(ref)
        for i, a in zip(mos[::2], mos[1::2]):
            occupation[i] -= 1
            occupation[a] += 1
        n = occupation.count(1)
        down = (n-spin)//2
        size = comb(n, down)
        count = size-(comb(n, down-1) if down else 0)
        if change < 0 and lower_space in CONTRACTED and mos:
            count = 1
        if kind == 'ia' and not change:
            count = int('ia' in selected)+s*int('isa' in selected)
        ndet += size
        ncsf += count
        if 8.e-6*ndet**2 > limit:
            raise MemoryError('ROCIS determinant space exceeds max_memory')
        records.append((kind, mos, occupation))
    if not ncsf or (not change and ncsf == 1):
        raise ValueError('empty ROCIS excitation space')
    return dict(active=active, ndet=ndet, ncsf=ncsf, spin=spin, change=change,
                lower_space=lower_space if change < 0 else None,
                records=records, classes=selected, occupation=ref)


def _groups(d, s, v, donors, acceptors, selected, change, lower_space):
    closed, opened, virtual = range(d), range(d, d+s), range(d+s, d+s+v)
    if change == 1:
        for pair in product(closed, virtual):
            yield 'ia', pair
        return
    if change < 0 and lower_space in CONTRACTED:
        for kind, particles in (('is', acceptors), ('ia', virtual)):
            for pair in product(closed, particles):
                yield kind, pair
        if donors and lower_space == 'contracted':
            # Flips without an orbital change span all s-1 couplings of
            # the reference occupation, for any open donor selection.
            yield 'ss', ()
            for t, u in product(donors, acceptors):
                if t != u:
                    yield 'ss', (t, u)
        for pair in product(donors, virtual):
            yield 'sa', pair
        return
    core = change < 0 and lower_space == 'core'
    if not core:
        yield ('ss' if change else 'ref'), ()
    if change < 0 and not core:
        for u, t in product(opened, repeat=2):
            if u != t:
                yield 'ss', (u, t)
    if 'is' in selected:
        for pair in product(closed, acceptors):
            yield 'is', pair
    if 'sa' in selected:
        for pair in product(donors, virtual):
            yield 'sa', pair
    for i, a in product(closed, virtual):
        if 'ia' in selected or 'isa' in selected:
            yield 'ia', (i, a)
        # For a selected closed donor, any other open orbital may
        # supply the promoted electron in the coupled configuration.
        if (not change and 'ista' in selected) or (change < 0 and lower_space != 'singles'):
            for t, u in product(acceptors, opened):
                if t != u:
                    yield 'ista', (i, t, u, a)
    if change < 0 and lower_space != 'singles':
        # At M = S-1 there can be at most two pairs or two holes in
        # the original SOMOs. Complete the remaining occupations with
        # at most one external hole and at most one external particle.
        for t, u in combinations(opened, 2):
            other = [p for p in opened if p != t and p != u]
            for p in other:
                for i in closed:
                    yield 'coupled', (i, t, p, u)
                if not core:
                    for a in virtual:
                        yield 'coupled', (t, p, u, a)
            for p, q in combinations(other, 2):
                for i, a in product(closed, virtual):
                    yield 'coupled', (i, t, p, u, q, a)


def parity(det, p):
    """Sign of removing or adding spin orbital p in alpha-then-beta order."""
    return -1 if (det & ((1 << p)-1)).bit_count() % 2 else 1


def _couplings(occupation, spin):
    """Enumerate fixed-M determinants and take the null space of S+."""
    n = len(occupation)
    opened = [i for i, k in enumerate(occupation) if k == 1]
    down = (len(opened)-spin)//2
    base = sum((1 << i) for i, k in enumerate(occupation) if k)
    base |= sum((1 << (i+n)) for i, k in enumerate(occupation) if k == 2)
    if not down:
        return [base], np.ones((1, 1))
    flips = list(combinations(opened, down))
    rows = {p: j for j, p in enumerate(combinations(opened, down-1))}
    raise_spin = np.zeros((len(rows), len(flips)))
    determinants = []
    for j, chosen in enumerate(flips):
        det = base
        for p in chosen:
            det ^= (1 << p) | (1 << (p+n))
        determinants.append(det)
        for k, p in enumerate(chosen):
            other = chosen[:k]+chosen[k+1:]
            raise_spin[rows[other], j] = parity(det, p+n)*parity(det, p)
    # For M >= 0 the raising matrix has full row rank.
    q = np.linalg.qr(raise_spin.T, mode='complete')[0]
    return determinants, q[:, len(rows):]


def _single(ref, det):
    hole = (ref & ~det).bit_length()-1
    particle = (det & ~ref).bit_length()-1
    return parity(ref, hole)*parity(det, particle)


def basis(spec):
    """Return determinant masks, determinant-by-CSF transform and MO labels."""
    dets, blocks, labels = [], [], []
    contracted = spec.get('lower_space') in CONTRACTED
    if contracted:
        occupation = spec['occupation']
        n = len(occupation)
        ref = sum(1 << j for j, k in enumerate(occupation) if k)
        ref |= sum(1 << (j+n) for j, k in enumerate(occupation) if k == 2)
    for kind, mos, occ in spec['records']:
        local, u = _couplings(occ, spec['spin'])
        if contracted and mos:
            # Project a^+_{a beta} a_{i alpha} |ref> onto ker(S+).
            # One normalized direction per spatial pair, independent of
            # the QR convention. Keep the sign for transition operators.
            i, a = mos
            target = ref ^ (1 << i) ^ (1 << (a+n))
            direction = u @ u[local.index(target)]
            u = (_single(ref, target)/np.linalg.norm(direction))*direction[:, None]
        names = [kind]*u.shape[1]
        if not spec['change'] and kind in ('is', 'sa', 'ia'):
            # Put the normalized E_ai direction first, including its phase.
            ref = dets[0]
            direct = np.array([_single(ref, d) if (ref ^ d).bit_count() == 2 else 0.
                               for d in local], dtype=float)
            direct /= np.linalg.norm(direct)
            if kind == 'ia':
                rot = np.linalg.qr((u.T @ direct)[:, None], mode='complete')[0]
                u = u @ rot
                names[1:] = ['isa']*(len(names)-1)
            u[:, 0] = direct
            keep = [k for k, label in enumerate(names) if label in spec['classes']]
            names = [names[k] for k in keep]
            u = u[:, keep]
        labels.extend((name, *(int(spec['active'][k]) for k in mos)) for name in names)
        dets.extend(local)
        blocks.append(u)
    return dets, block_diag(*blocks), labels
