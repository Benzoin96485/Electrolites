"""Natural population analysis, natural bond orbitals and NLMOs (roadmap J02).

Independent implementation. Natural atomic orbitals and
charges (Reed, Weinstock, Weinhold, J. Chem. Phys. 83, 735 (1985)), natural
bond orbitals (Foster, Weinhold, JACS 102, 7211 (1980); Reed, Curtiss,
Weinhold, Chem. Rev. 88, 899 (1988)) and natural localized molecular orbitals
(Reed, Weinhold, J. Chem. Phys. 83, 1736 (1985)). It neither contains nor
calls the NBO program. See docs/M3_NBO.md.

The algebra runs on the host. Densities, Fock matrices and SCF objects can
come from PySCF or GPU4PySCF.
"""
from collections.abc import Mapping
from itertools import combinations
from numbers import Integral
from types import SimpleNamespace

import numpy as np
from pyscf.data import elements
from pyscf.data.nist import HARTREE2EV
from pyscf.gto import mole
from pyscf.gto.ecp import core_configuration
from scipy.linalg import block_diag, eigh

from ._population import host, spin_dm

__all__ = ['npa', 'nbo', 'delete', 'write_47', 'read_47', 'NPA', 'NBO', 'Orbitals']

KCAL = HARTREE2EV * 23.060547830619
_L = 'spdfghiklmnoqrtuvwxyz'
_LIGHT = 1e-4              # NAOs below this occupancy are orthogonalized after the others
_MIN_SHARE = .01           # smallest weight of an atom in a multicenter bond
_EMPTY = 1e-8              # below this, occupancy does not define an orbital
_TIE = 1e-6                # occupancies closer than this are equivalent


# ------------------------------------------------------------- atomic shells
def _shells(z):
    """(core, core + valence) number of shells for s, p, d, f of a neutral atom.

    Valence shells are those filled in the period of the element: ns, np
    for the p block, (n-1)d and ns for the d block, and (n-2)f, (n-1)d, ns for
    the f block. The outer p shell of groups 1-12 is not part of the valence.
    """
    noble = [0, 2, 10, 18, 36, 54, 86, 118]
    if not 1 <= z <= 118:
        return (0,) * 4, (0,) * 4
    period = next(i for i in range(1, 8) if z <= noble[i])
    n = z - noble[period - 1]
    core = [period - 1, max(period - 2, 0), max(period - 4, 0), max(period - 6, 0)]
    val = [1, 0, 0, 0]
    if period in (2, 3):
        val[1] = int(n > 2)
    elif period in (4, 5):
        val[2] = int(2 < n <= 12)
        core[2] += int(n > 12)
        val[1] = int(n > 12)
    elif period > 5:
        val[3] = int(2 < n <= 16)
        core[3] += int(n > 16)
        val[2] = int(2 < n <= 26)
        core[2] += int(n > 26)
        val[1] = int(n > 26)
    return tuple(core), tuple(c + v for c, v in zip(core, val))


def _parse_valence(text):
    out = [0] * 4
    if (not isinstance(text, str) or not text or len(text) % 2
            or len(set(text[1::2])) != len(text)//2):
        raise ValueError("valence must look like '1s1p' (number of shells per l)")
    for n, sym in zip(text[::2], text[1::2]):
        if not n.isdigit() or sym not in 'spdf':
            raise ValueError("valence must look like '1s1p' (number of shells per l)")
        out[_L.index(sym)] = int(n)
    return out


def _pure_shells(mol):
    """Transformation of the AOs to pure functions, and (atom, l) -> shell indices.

    A Cartesian shell of degree l holds pure functions l, l-2, ... The latter are
    r^2 S(l-2), and count as extra shells of lower angular momentum.
    """
    blocks, groups, offset = [], {}, 0
    for ib in range(mol.nbas):
        atom, ang, nctr = mol.bas_atom(ib), mol.bas_angular(ib), mol.bas_nctr(ib)
        t, parts = np.eye(2 * ang + 1), [ang]
        if mol.cart and ang > 1:
            t, parts = _cart_to_pure(ang)
        for _ in range(nctr):
            blocks.append(t)
            for k in parts:
                groups.setdefault((atom, k), []).append(np.arange(offset, offset + 2*k + 1))
                offset += 2 * k + 1
    return block_diag(*blocks), {k: np.array(v) for k, v in sorted(groups.items())}


def _monomials(ang):
    return [(x, y, ang - x - y) for x in range(ang, -1, -1) for y in range(ang - x, -1, -1)]


def _cart_to_pure(ang):
    cols, parts = [], []
    target = {m: i for i, m in enumerate(_monomials(ang))}
    for k in range(ang, -1, -2):
        c = mole.cart2sph(k, normalized=None)
        source = _monomials(k)
        for _ in range((ang - k) // 2):           # multiply by r^2
            up = _monomials(sum(source[0]) + 2)
            row = {m: i for i, m in enumerate(up)}
            new = np.zeros((len(up), c.shape[1]))
            for i, m in enumerate(source):
                for axis in range(3):
                    m2 = list(m)
                    m2[axis] += 2
                    new[row[tuple(m2)]] += c[i]
            source, c = up, new
        out = np.zeros_like(c)
        for i, m in enumerate(source):
            out[target[m]] = c[i]
        cols.append(out)
        parts.append(k)
    return np.hstack(cols), parts


# ----------------------------------------------------- natural atomic orbitals
def _natural(p, s, groups):
    """Diagonalize the angular average of p in each (atom, l) block with metric s."""
    t, occ = np.zeros_like(p), np.zeros(len(p))
    for idx in groups:
        pa = np.mean([p[np.ix_(c, c)] for c in idx.T], axis=0)
        sa = np.mean([s[np.ix_(c, c)] for c in idx.T], axis=0)
        e, v = eigh(pa, sa)
        # A fixed phase keeps the result independent of the LAPACK version.
        v = v * np.where(v[abs(v).argmax(axis=0), np.arange(len(e))] < 0, -1, 1)
        for c in idx.T:
            t[np.ix_(c, c)] = v[:, ::-1]
            occ[c] = e[::-1]
    return t, occ


def _weighted_orth(s, w):
    """Occupancy-weighted symmetric orthogonalization W (W S W)^-1/2.

    Functions with almost no occupancy make it ill conditioned. They are
    orthogonalized to the others and then symmetrically among themselves, which
    is the limit of small equal weights.
    """
    out = np.zeros_like(s)
    big, small = np.where(w > _LIGHT)[0], np.where(w <= _LIGHT)[0]
    if len(big):
        out[np.ix_(big, big)] = _inverse_root(s[np.ix_(big, big)], w[big])
    if len(small):
        t = np.eye(len(s))[:, small]
        t -= out @ (out.T @ s[:, small])
        out[:, small] = t @ _inverse_root(t.T @ s @ t, np.ones(len(small)))
    return out


def _inverse_root(s, w):
    e, v = eigh(w[:, None] * s * w)
    if e[0] <= 1e-15 * e[-1]:
        raise ValueError('the AO basis is linearly dependent')
    return w[:, None] * (v / np.sqrt(e)) @ v.T


def _nao(p, s, pure, groups, minimal, *, core=None):
    """AO -> NAO matrix. p = S D S; minimal[(atom, l)] = core + valence shells.

    With explicit core counts, orthogonalize the cores first and keep them
    fixed during the final rediagonalization (Szczepanik 2026, Sec. 2.1).
    """
    p, s = pure.T @ p @ pure, pure.T @ s @ pure
    if core is not None:
        eig = np.linalg.eigvalsh(s)
        if eig[0] < 1.e-12 * eig[-1]:
            raise ValueError('core_first requires a linearly independent AO basis')
    t, occ = _natural(p, s, groups.values())
    low, high, frozen, mobile = [], [], [], []
    for key, idx in groups.items():
        n = minimal[key]
        nc = 0 if core is None else core[key]
        frozen.extend(idx[:nc].ravel())
        low.extend(idx[nc:n].ravel())
        if len(idx) > n:
            high.append(idx[n:])
        if len(idx) > nc:
            mobile.append(idx[nc:])
    c = t.copy()

    def project(ids, onto):
        # CGS2 for the core-first construction. The original Reed sequence
        # projects the Rydberg functions onto the minimal complement once.
        for _ in range(1 if core is None else 2):
            c[:, ids] -= c[:, onto] @ (c[:, onto].T @ s @ c[:, ids])

    if frozen:
        a = c[:, frozen]
        c[:, frozen] = a @ _weighted_orth(a.T @ s @ a, occ[frozen])
        if low:
            project(low, frozen)
    if low:
        a = c[:, low]
        c[:, low] = a @ _weighted_orth(a.T @ s @ a, occ[low])
    if high:
        r = np.concatenate([x.ravel() for x in high])
        project(r, frozen + low)
        t, occ = _natural(c.T @ p @ c, c.T @ s @ c, high)
        c[:, r] = c[:, r] @ t[np.ix_(r, r)]
        c[:, r] = c[:, r] @ _weighted_orth(c[:, r].T @ s @ c[:, r], occ[r])
    t = _natural(c.T @ p @ c, np.eye(len(p)), mobile)[0]
    if frozen:
        t[frozen, frozen] = 1.
    c = c @ t
    if core is not None and abs(c.T @ s @ c - np.eye(len(p))).max() > 1.e-7:
        raise ValueError('loss of orthonormality in the core_first basis')
    return pure @ c


class NPA:
    """Natural atomic orbitals and populations.

    coeff[:, i] is NAO i in the AO basis, dm[spin] the density in the NAO basis.
    For a restricted density dm has one block with occupancies up to 2.
    """

    def __init__(self, mol, dm, s, labels, coeff, nao_method='reed'):
        self.mol, self.s, self.coeff = mol, s, coeff
        self.nao_method = nao_method
        self.atom = np.array([x[0] for x in labels])
        self.shell = [x[1] for x in labels]          # e.g. '2p'
        self.component = [x[2] for x in labels]
        self.kind = np.array([x[3] for x in labels])     # 'core', 'valence', 'rydberg'
        self.angular = np.array([_L.index(x[1][-1]) for x in labels])
        back = coeff.T @ s
        self.dm = np.array([back @ d @ back.T for d in dm])
        self.occupancy = np.einsum('sii->si', self.dm)
        self.restricted = len(self.dm) == 1
        total = self.occupancy.sum(axis=0)
        n = mol.natm
        self.population = np.bincount(self.atom, total, n)
        self.charges = mol.atom_charges() - self.population
        self.parts = {k: np.bincount(self.atom, total * (self.kind == k), n)
                      for k in ('core', 'valence', 'rydberg')}
        spin = 0 * total if self.restricted else self.occupancy[0] - self.occupancy[1]
        if self.restricted and mol.spin:
            # An imported spin-summed open-shell density has no spin partition.
            spin.fill(np.nan)
        self.orbital_spin = spin
        self.spin = np.bincount(self.atom, spin, n)

    @property
    def wiberg(self):
        """Wiberg indices, sum of squared density matrix elements between atoms.

        With spin blocks 2 (Pa^2 + Pb^2), which is P^2 for a closed shell. The
        diagonal is zero. The row sums are the atomic totals.
        """
        if self.restricted and self.mol.spin:
            raise ValueError('Wiberg indices require the missing open-shell spin blocks')
        by_atom = np.eye(self.mol.natm)[self.atom]
        w = (2 / (3 - len(self.dm))) * by_atom.T @ (self.dm**2).sum(axis=0) @ by_atom
        np.fill_diagonal(w, 0)
        return w

    def configuration(self, atom, cutoff=.005):
        """Natural electron configuration of one atom as {shell: population}."""
        out = {}
        for i in np.where((self.atom == atom) & (self.kind != 'core'))[0]:
            out[self.shell[i]] = out.get(self.shell[i], 0) + self.occupancy[:, i].sum()
        return {k: float(v) for k, v in out.items() if v >= cutoff}

    def report(self):
        lines = ['Natural population analysis',
                 'atom       charge      core   valence   rydberg      spin  configuration']
        for a in range(self.mol.natm):
            conf = ' '.join(f'{k}({v:.2f})' for k, v in self.configuration(a).items())
            c, v, r = (self.parts[k][a] for k in ('core', 'valence', 'rydberg'))
            lines.append(f'{a:3d} {self.mol.atom_symbol(a):4s} {self.charges[a]:9.5f} {c:9.5f} '
                         f'{v:9.5f} {r:9.5f} {self.spin[a]:9.5f}  {conf}')
        return '\n'.join(lines)


def _prepare(obj, dm):
    """Return mol, mean field or None, and the density blocks on the host."""
    mol, mf = (obj, None) if isinstance(obj, mole.MoleBase) else (obj.mol, obj)
    if dm is None and mf is None:
        raise ValueError('pass an SCF object or a density')
    if mf is not None and dm is None and not getattr(mf, 'converged', True):
        raise ValueError('converge the SCF or supply an explicit density')
    raw = mf.make_rdm1() if dm is None else dm
    d = host(spin_dm(SimpleNamespace(mol=mol), raw)[1])
    ndim = raw[0].ndim + 1 if isinstance(raw, (tuple, list)) else raw.ndim
    return mol, mf, d.sum(axis=0)[None] if ndim == 2 else d


def npa(obj, dm=None, *, valence=None, nao_method='reed'):
    """Natural population analysis of an SCF object, or of a Mole and a density.

    dm is the total AO density (closed shells) or the alpha/beta pair, for
    example a relaxed or unrelaxed correlated density. valence replaces
    the number of valence shells of an element, such as {'Li': '1s1p'}.
    'reed' orthogonalizes core and valence functions together. 'core_first'
    orthogonalizes the core separately and holds it fixed. This is the
    full-rank standard procedure, not the two-cycle frozen-NMB variant.
    """
    mol, _, d = _prepare(obj, dm)
    return _npa(mol, d, valence=valence, nao_method=nao_method)


def _npa(mol, d, *, valence=None, nao_method='reed'):
    if nao_method not in ('reed', 'core_first'):
        raise ValueError("nao_method must be 'reed' or 'core_first'")
    s = mol.intor_symmetric('int1e_ovlp')
    pure, groups = _pure_shells(mol)
    valence = {k: _parse_valence(v) for k, v in (valence or {}).items()}
    core, minimal, offset = {}, {}, {}
    for (a, ang), idx in groups.items():
        symbol = mol.atom_pure_symbol(a)
        ghost = mole.is_ghost_atom(mol.atom_symbol(a))
        z = 0 if ghost else elements.charge(symbol)
        nc, nv = _shells(z)
        if symbol in valence and not ghost:
            nv = [c + v for c, v in zip(nc, valence[symbol])]
        skip = 0
        if not ghost and mol.atom_nelec_core(a) and ang < 4:
            skip = core_configuration(mol.atom_nelec_core(a), symbol)[ang]
        offset[a, ang] = skip
        core[a, ang] = max(nc[ang] - skip, 0) if ang < 4 else 0
        minimal[a, ang] = max(nv[ang] - skip, 0) if ang < 4 else 0
        if minimal[a, ang] > len(idx):
            raise ValueError(f'the basis of atom {a} has too few {_L[ang]} functions')
    if not any(minimal.values()):
        raise ValueError('no occupied atomic shells')
    c = _nao(s @ d.sum(axis=0) @ s, s, pure, groups, minimal,
             core=core if nao_method == 'core_first' else None)
    labels = [None] * mol.nao
    for (a, ang), idx in groups.items():
        names = ['x', 'y', 'z'] if ang == 1 else [f'{m:+d}' if ang else '' for m in range(-ang, ang+1)]
        for k, row in enumerate(idx):
            kind = 'core' if k < core[a, ang] else 'valence' if k < minimal[a, ang] else 'rydberg'
            for i, m in zip(row, names):
                labels[i] = (a, f'{ang + 1 + k + offset[a, ang]}{_L[ang]}', m, kind)
    return NPA(mol, d, s, labels, c, nao_method)


# --------------------------------------------------------- search for the NBOs
class _Search:
    """One spin block. Orbitals are vectors in the NAO basis."""

    def __init__(self, npa_, p, ncore, npair, qmax, projection, fock=None, *, project_1c=False):
        self.p, self.npair, self.qmax, self.projection = p, npair, qmax, projection
        self.project_1c = project_1c
        self.floor = 0.
        self.fock, self.angular = fock, npa_.angular
        self.natm = npa_.mol.natm
        self.idx = [np.where(npa_.atom == a)[0] for a in range(self.natm)]
        self.nval = np.bincount(npa_.atom, npa_.kind == 'valence', self.natm).astype(int)
        self.ncore = ncore
        self.atom, self.core = npa_.atom.tolist(), np.where(npa_.kind == 'core')[0]
        by_atom = np.eye(self.natm)[npa_.atom]
        self.link = by_atom.T @ p**2 @ by_atom / qmax**2 * 4
        self.pairs = [x for x in combinations(range(self.natm), 2) if self.link[x] > .02]
        near = [np.where((x > .1) & (np.arange(self.natm) != a))[0].tolist()
                for a, x in enumerate(self.link)]
        self.triples = sorted({tuple(sorted((a, *x))) for a, n in enumerate(near)
                               for x in combinations(n, 2)})

    def _start(self):
        self.rest = self.p.copy()                   # without all orbitals found
        self.lone_free = self.p.copy()              # without core orbitals and lone pairs
        self.found = []                             # kind, atoms, vector
        self.hybrids = [[] for _ in self.idx]
        for i in self.core:                         # unhybridized core NAOs
            self._accept('CR', (self.atom[i],), np.eye(len(self.p))[i], self.p[i, i])

    def _top(self, p, idx):
        """Eigenvalues (descending) and eigenvectors in the full space of one block.

        Equal occupancies do not define their orbitals: the block of a diatomic
        molecule is the whole density, where sigma and pi bonds both have 2. Such sets
        are made eigenvectors of the mean angular momentum of their NAOs, lowest first.
        """
        e, v = np.linalg.eigh(p[np.ix_(idx, idx)])
        e, v = e[::-1], v[:, ::-1].copy()
        for same in np.split(np.arange(len(e)), np.where(-np.diff(e) > _TIE)[0] + 1):
            if len(same) > 1 and e[same[0]] > self.floor:
                x = v[:, same]
                v[:, same] = x @ np.linalg.eigh(x.T * self.angular[idx] @ x)[1]
        full = np.zeros((len(p), len(idx)))
        full[idx] = v
        return e, full

    def _new(self, atoms, vec):
        """Every hybrid must add a new direction on its atom."""
        parts = []
        for a in atoms:
            h = np.zeros_like(vec)
            h[self.idx[a]] = vec[self.idx[a]]
            norm = np.linalg.norm(h)
            if norm**2 < (_MIN_SHARE if len(atoms) > 1 else .5):
                return None
            h /= norm
            if self.hybrids[a]:
                q = np.linalg.qr(np.array(self.hybrids[a]).T)[0]
                if np.sum((h - q @ (q.T @ h))**2) < self.projection:
                    return None
            parts.append(h)
        return parts

    def _accept(self, kind, atoms, vec, occ):
        parts = self._new(atoms, vec)
        if parts is None:
            return False
        for a, h in zip(atoms, parts):
            self.hybrids[a].append(h)
        self.found.append((kind, atoms))
        active = (self.rest, self.lone_free) if len(atoms) == 1 else (self.rest,)
        if self.project_1c and len(atoms) == 1:
            # Q D Q with Q = 1 - h h^T, including the off-diagonal
            # couplings to this one-center orbital (Glendening et al. 2013).
            for matrix in active:
                matrix -= np.outer(matrix @ vec, vec)
                matrix -= np.outer(vec, vec @ matrix)
        else:
            for matrix in active:
                matrix -= occ * np.outer(vec, vec)
        return True

    def _multicenter(self, sets, threshold, kind):
        """Take n-center orbitals in the order of occupancy, lowest atoms first in a tie.

        The vectors come from the density without lone pairs. Removing earlier
        bonds as well would make equivalent bonds different.
        """
        cache = {}
        while len(self.found) < self.npair:
            best = None
            for atoms in sets:
                if atoms not in cache:
                    cache[atoms] = self._candidate(atoms)
                occ, vec, value = cache[atoms] or (0., None, 0.)
                if vec is None or occ < threshold - _TIE:
                    self.rejected = max(self.rejected, occ)
                elif best is None or occ > best[0] + _TIE:
                    best = occ, atoms, vec, value
            if best is None:
                return
            _, atoms, vec, value = best
            self._accept(kind, atoms, vec, value)
            cache = {k: v for k, v in cache.items() if not set(k) & set(atoms)}

    def _candidate(self, atoms):
        """Occupancy left by the orbitals found, best new vector, and its eigenvalue."""
        idx = np.concatenate([self.idx[a] for a in atoms])
        e, v = self._top(self.lone_free, idx)
        left = np.linalg.eigvalsh(self.rest[np.ix_(idx, idx)])[-1]
        if left < self.floor:
            return None
        for k in np.where(e >= self.floor)[0]:
            if self._new(atoms, v[:, k]) is not None:
                return min(left, e[k]), v[:, k], e[k]
        return None

    def _lone(self, threshold):
        for a, idx in enumerate(self.idx):
            e, v = self._top(self.rest, idx)
            for k in range(len(e)):
                if e[k] < threshold - _TIE:
                    if e[k] >= self.floor:
                        self.rejected = max(self.rejected, e[k])
                    break
                if len(self.found) < self.npair:
                    self._accept('LP', (a,), v[:, k], e[k])

    def run(self, threshold, floor, triples=False, seed=None):
        """Core, lone pairs, bonds, then the most occupied one-center orbitals."""
        self.floor, self.rejected = floor, 0.
        self._start()
        self._lone(threshold)
        if seed is not None:
            e, v = self._top(self.lone_free, np.concatenate([self.idx[a] for a in seed]))
            if len(self.found) < self.npair:
                self._accept('BD', seed, v[:, 0], e[0])
        self._multicenter(self.pairs, threshold, 'BD')
        if triples:
            self._multicenter(self.triples, threshold, '3C')
        return self._finish() if self._fill() else None

    def _fill(self):
        while len(self.found) < self.npair:
            best = []
            for a, idx in enumerate(self.idx):
                e, v = self._top(self.rest, idx)
                best += [(e[k], a, v[:, k]) for k in range(len(e))
                         if self._new((a,), v[:, k]) is not None][:1]
            if not best:
                return False
            top = max(x[0] for x in best)
            e, a, v = next(x for x in best if x[0] > top - _TIE)
            self._accept('LP', (a,), v, e)
        return True

    def chosen(self, structure):
        """Directed search: a given number of lone pairs and n-center bonds."""
        if not isinstance(structure, Mapping) or set(structure)-{'lone', 'bond'}:
            raise ValueError("a structure uses the 'lone' and 'bond' mappings")
        if any(not isinstance(v, Mapping) for v in structure.values()):
            raise ValueError('the lone pairs and bonds must be specified by mappings')
        self._start()
        jobs = [('LP', (a,), n) for a, n in structure.get('lone', {}).items()]
        seen = set()
        for k, n in structure.get('bond', {}).items():
            if not isinstance(k, tuple) or not all(isinstance(i, Integral) for i in k):
                raise ValueError('a bond key must be a tuple of atom indices')
            key = tuple(sorted(k))
            if key in seen:
                raise ValueError('duplicate bond in the structure')
            jobs.append(('BD' if len(k) == 2 else '3C', key, n))
            seen.add(key)
        for kind, atoms, n in jobs:
            if (len(set(atoms)) != len(atoms) or len(atoms) != {'LP': 1, 'BD': 2, '3C': 3}[kind]
                    or any(not isinstance(i, Integral) or not 0 <= i < self.natm for i in atoms)):
                raise ValueError(f'invalid atoms {atoms} in the structure')
            if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
                raise ValueError('orbital counts in the structure must be nonnegative integers')
            e, v = self._top(self.lone_free, np.concatenate([self.idx[a] for a in atoms]))
            done = 0
            for k in range(len(e)):
                done += done < n and self._accept(kind, atoms, v[:, k], e[k])
            if done < n:
                raise ValueError(f'cannot place {n} orbitals on atoms {atoms}')
        if len(self.found) != self.npair:
            raise ValueError(f'the structure has {len(self.found)} orbitals, {self.npair} needed')
        return self._finish()

    def _finish(self):
        """Orthogonalize the hybrids on each atom and build the complete NBO set."""
        orth, extra = [], []
        for a, idx in enumerate(self.idx):
            nh = len(self.hybrids[a])
            h = np.array(self.hybrids[a]).reshape(nh, -1).T[idx] if nh else \
                np.zeros((len(idx), 0))
            u, _, vt = np.linalg.svd(h, full_matrices=True)
            orth.append(iter((u[:, :nh] @ vt).T))
            res = u[:, nh:]
            if res.shape[1]:
                p = self.p[np.ix_(idx, idx)]
                e, v = np.linalg.eigh(res.T @ p @ res)
                res, none = res @ v[:, ::-1], e[::-1] < _EMPTY
                if self.fock is not None and none.any():
                    # Occupancy leaves these undefined, so take them in order of energy.
                    x = res[:, none]
                    res[:, none] = x @ np.linalg.eigh(x.T @ self.fock[np.ix_(idx, idx)] @ x)[1]
            empty = max(self.nval[a] + self.ncore[a] - nh, 0)
            for k, x in enumerate(res.T):
                full = np.zeros(len(self.p))
                full[idx] = x
                extra.append(('LV' if k < empty else 'RY', (a,), full, [full]))
        lewis, anti = [], []
        for kind, atoms in self.found:
            hyb = []
            for a in atoms:
                full = np.zeros(len(self.p))
                full[self.idx[a]] = next(orth[a])
                hyb.append(full)
            hyb = np.array(hyb).T
            e, v = np.linalg.eigh(hyb.T @ self.p @ hyb)
            for k in range(len(atoms))[::-1]:
                name = kind if k == len(atoms) - 1 else kind + '*'
                target = lewis if name == kind else anti
                target.append((name, atoms, hyb @ v[:, k], list(hyb.T)))
        rank = {'CR': 0, 'LP': 1, 'BD': 2, '3C': 3, 'BD*': 0, '3C*': 1, 'LV': 2, 'RY': 3}
        lewis.sort(key=lambda x: (rank[x[0]], x[1]))
        anti = sorted(anti + extra, key=lambda x: (rank[x[0]], x[1]))
        c = np.array([x[2] for x in lewis + anti]).T
        occ = np.einsum('pi,pq,qi->i', c, self.p, c)
        return dict(orbitals=lewis + anti, coeff=c, occupancy=occ, nlewis=len(lewis),
                    rho=occ[len(lewis):].sum())


def _best_structure(search, threshold, lowest, three_center):
    """Lower the threshold, then try other first bonds and three-center bonds."""
    q = search.qmax / 2
    floor, best, trials = lowest * q, None, []

    def scan(**kwargs):
        nonlocal best
        t = threshold * q
        while t >= floor:
            r = search.run(t, floor, **kwargs)
            if r is None:                            # no free valence orbital is left
                break
            r['threshold'] = t
            r['centers'] = max((len(x[1]) for x in r['orbitals'][:r['nlewis']]), default=0)
            r['low'] = int(np.sum(r['occupancy'][:r['nlewis']] < threshold * q))
            trials.append({k: r[k] for k in ('threshold', 'rho', 'low', 'centers')})
            if best is None or r['rho'] < best['rho'] - _TIE:
                best = r
            if not r['low'] or search.rejected < floor or search.rejected >= t:
                break
            t = search.rejected
        return best is not None and best['low'] == 0

    done = scan() or three_center and scan(triples=True)
    if best is None:
        raise ValueError('no Lewis structure with the required number of orbitals')
    if not done:
        bonds = [x for x in search.pairs if search.link[x] > .3]
        for pair in bonds:
            r = search.run(best['threshold'], floor, seed=pair)
            if r is not None and r['rho'] < best['rho'] - _TIE:
                r['threshold'], r['centers'] = best['threshold'], 2
                r['low'] = int(np.sum(r['occupancy'][:r['nlewis']] < threshold * q))
                best = r
    best['trials'] = trials
    return best


def _jacobi(dm, n):
    """Block-diagonalize the density, rotating only Lewis against non-Lewis.

    Largest-pivot search and tie tolerances after Reed and Weinhold (1985),
    p. 1737. We use a simultaneous SVD rotation for tied pivots, including
    overlapping pairs. This avoids order-dependent products of rotations.
    """
    size = len(dm)
    t, d = np.eye(size), .5 * (dm + dm.T)
    if n in (0, size):
        return t
    for _ in range(max(500, 30 * n * (size - n))):
        block = np.abs(d[:n, n:])
        i, j = np.unravel_index(block.argmax(), block.shape)
        peak = block[i, j]
        if peak < 2.e-12:
            return t
        j += n
        a, b = np.where(block >= .999 * peak)
        b += n
        tied = ((abs(d[a, a] - d[i, i]) <= .005 * abs(d[i, i])) &
                (abs(d[b, b] - d[j, j]) <= .005 * abs(d[j, j])))
        a, b = a[tied], b[tied]
        if len(a) == 1:
            ids = [i, j]
            angle = .5 * np.arctan2(2 * d[i, j], d[i, i] - d[j, j])
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
        else:
            # Diagonalize [[alpha I, G], [G.T, beta I]] locally, with
            # G the signed near-ties. Each singular pair is a 2x2 pivot.
            rows, x = np.unique(a, return_inverse=True)
            cols, y = np.unique(b, return_inverse=True)
            ids = np.r_[rows, cols]
            coupling = np.zeros((len(rows), len(cols)))
            coupling[x, y] = d[a, b]
            u, sv, vt = np.linalg.svd(coupling, full_matrices=False)
            gap = d[rows, rows].mean() - d[cols, cols].mean()
            angle = .5 * np.arctan2(2 * sv, gap)
            angle[sv < 1.e-14 * sv[0]] = 0.
            c, s = np.cos(angle), np.sin(angle)
            off = u * s @ vt
            rotation = np.eye(len(ids)) + np.block([
                [u * (c - 1) @ u.T, -off],
                [off.T, vt.T * (c - 1) @ vt],
            ])
        t[:, ids] = t[:, ids] @ rotation
        d[:, ids] = d[:, ids] @ rotation
        d[ids] = rotation.T @ d[ids]
    raise RuntimeError('Jacobi NLMO rotations did not converge')


class Orbitals:
    """NBOs of one density block. Lewis orbitals come first.

    coeff is in the AO basis and nao_coeff in the NAO basis. kind is CR, LP, BD, 3C
    for Lewis orbitals and BD*, 3C*, LV (empty valence), RY for the others.
    """

    def __init__(self, npa_, spin, result, fock):
        self.npa, self.spin = npa_, spin
        self.kind = [x[0] for x in result['orbitals']]
        self.atoms = [x[1] for x in result['orbitals']]
        self.hybrids = [x[3] for x in result['orbitals']]
        self.nlewis = result['nlewis']
        self.nao_coeff = result['coeff']
        self.coeff = npa_.coeff @ self.nao_coeff
        self.occupancy = result['occupancy']
        self.non_lewis = float(result['rho'])
        self.threshold = result.get('threshold')
        self.trials = result.get('trials', [])
        self.dm = self.nao_coeff.T @ npa_.dm[spin] @ self.nao_coeff
        self.fock = None if fock is None else self.coeff.T @ fock @ self.coeff
        self.energy = None if fock is None else np.diag(self.fock).copy()
        self.qmax = 2. if npa_.restricted else 1.

    def label(self, i):
        mol = self.npa.mol
        return f'{self.kind[i]:3s} ' + '-'.join(f'{mol.atom_symbol(a)}{a}' for a in self.atoms[i])

    def polarization(self, i):
        """Weight of orbital i on each of its atoms."""
        return np.array([np.sum(self.nao_coeff[self.npa.atom == a, i]**2)
                         for a in self.atoms[i]])

    def character(self, i):
        """Fractions of s, p, d, ... of each normalized atomic hybrid of orbital i."""
        ang = self.npa.angular
        return np.array([np.bincount(ang, h**2, ang.max() + 1) for h in self.hybrids[i]])

    def units(self):
        """Molecular unit of every atom, connected by Lewis bonds."""
        unit = np.arange(self.npa.mol.natm)
        for atoms in self.atoms[:self.nlewis]:
            unit[np.isin(unit, unit[list(atoms)])] = unit[list(atoms)].min()
        return np.unique(unit, return_inverse=True)[1]

    def second_order(self, threshold=.5, inter_unit=False):
        """Donor-acceptor energies E(2) = q F_ij^2 / (e_j - e_i) in kcal/mol.

        q is 2 for a closed shell and 1 for a spin block. Returns a list of dicts
        with donor, acceptor, energy (positive, stabilizing), gap and fock (Eh),
        largest first. Pairs with a gap below 1e-3 Eh are not perturbative
        and get energy nan.
        """
        if self.fock is None:
            raise ValueError('second-order energies need a Fock matrix')
        n, unit, out = self.nlewis, self.units(), []
        for i in range(n):
            for j in range(n, len(self.kind)):
                if inter_unit and unit[self.atoms[i][0]] == unit[self.atoms[j][0]]:
                    continue
                gap, f = self.energy[j] - self.energy[i], self.fock[i, j]
                e2 = self.qmax * f**2 / gap * KCAL if gap > 1e-3 else np.nan
                if e2 >= threshold or (np.isnan(e2) and abs(f) > 1e-6):
                    out.append(dict(donor=i, acceptor=j, energy=float(e2), gap=float(gap),
                                    fock=float(f)))
        return sorted(out, key=lambda x: -np.nan_to_num(x['energy'], nan=np.inf))

    def nlmo(self, method='polar'):
        """Natural localized molecular orbitals.

        'polar' gives the closest unitary to the identity that decouples the
        high-occupancy subspace from the remainder. 'jacobi' uses successive
        rotations between Lewis and non-Lewis orbitals, preserving ties by
        simultaneous rotations. Returns coeff (AO), nbo_coeff, occupancy and
        parent, the weight of the parent NBO in each NLMO.
        """
        if method not in ('polar', 'jacobi'):
            raise ValueError("the NLMO method must be 'polar' or 'jacobi'")
        n = self.nlewis
        values, u = np.linalg.eigh(self.dm)
        u = u[:, ::-1]
        a, sv, bt = np.linalg.svd(u[:n, :n])
        if len(sv) and sv.min() < .1:
            raise ValueError('the occupied space does not match the Lewis structure')
        if method == 'jacobi':
            t = _jacobi(self.dm, n)
        else:
            t = np.zeros_like(u)
            t[:, :n] = u[:, :n] @ (a @ bt).T
            a, _, bt = np.linalg.svd(u[n:, n:])
            t[:, n:] = u[:, n:] @ (a @ bt).T
        occ = np.einsum('pi,pq,qi->i', t, self.dm, t)
        if abs(occ[:n].sum() - values[::-1][:n].sum()) > 1.e-8:
            raise ValueError('NLMOs do not span the high-occupancy space')
        return dict(coeff=self.coeff @ t, nbo_coeff=t, occupancy=occ, parent=np.diag(t)**2)

    def report(self, threshold=.5, non_lewis=.005):
        lines = [f'Natural bond orbitals, non-Lewis occupancy {self.non_lewis:.5f}',
                 '  i  orbital            occupancy    energy  hybrids']
        for i in range(len(self.kind)):
            if i >= self.nlewis and self.occupancy[i] < non_lewis:
                continue
            hyb = ' '.join(
                f'{100 * w:.1f}% ' + ''.join(f'{_L[ang]}{100 * x:.0f}' for ang, x in enumerate(c)
                                             if x > .005)
                for w, c in zip(self.polarization(i), self.character(i)))
            e = '' if self.energy is None else f'{self.energy[i]:10.5f}'
            lines.append(f'{i:3d}  {self.label(i):18s} {self.occupancy[i]:9.5f} {e:>10s}  {hyb}')
        if self.fock is not None:
            lines.append('donor -> acceptor                             E(2) kcal/mol')
            lines += [f"{x['donor']:3d} {self.label(x['donor']):18s} -> {x['acceptor']:3d} "
                      f"{self.label(x['acceptor']):18s} {x['energy']:8.2f}"
                      for x in self.second_order(threshold)]
        return '\n'.join(lines)


class NBO:
    """NBO analysis. orbitals has one entry, or alpha and beta."""

    def __init__(self, npa_, orbitals):
        self.npa, self.orbitals = npa_, orbitals

    def __getitem__(self, spin):
        return self.orbitals[spin]

    def report(self, threshold=.5):
        names = [''] if self.npa.restricted else ['alpha: ', 'beta: ']
        return '\n\n'.join([self.npa.report()] + [n + o.report(threshold)
                                                  for n, o in zip(names, self.orbitals)])


def _fock_blocks(mf, fock, nblock):
    if fock is None:
        fock = mf.get_fock(dm=mf.make_rdm1())
    if nblock == 2 and hasattr(fock, 'focka'):               # ROHF
        fock = (fock.focka, fock.fockb)
    fock = host(fock)
    fock = fock[None] if fock.ndim == 2 else fock
    if fock.ndim != 3 or len(fock) != nblock:
        raise ValueError('the Fock matrix and the density need the same spin blocks')
    nao = (mf if isinstance(mf, mole.MoleBase) else mf.mol).nao
    if (fock.shape[1:] != (nao, nao) or np.iscomplexobj(fock) or not np.isfinite(fock).all()
            or not np.allclose(fock, fock.transpose(0, 2, 1), atol=1e-9, rtol=1e-10)):
        raise ValueError('the Fock matrix must be real, symmetric and in the same AO basis')
    return fock


def nbo(obj, dm=None, *, fock=None, valence=None, structure=None, threshold=1.90,
        lowest=1.50, three_center=True, projection=.20, project_1c=False, nao_method='reed'):
    """Find the natural bond orbitals of an SCF object, or of a Mole and a density.

    threshold and lowest are pair occupancies (halved for spin blocks): the
    search lowers the first towards the second until all Lewis orbitals are found
    and keeps the structure with the smallest non-Lewis occupancy.
    structure requests one Lewis structure, for example
    {'lone': {1: 2}, 'bond': {(0, 1): 2, (0, 2): 1}}, or a pair of them for
    alpha and beta. Core orbitals are implied. The SCF Fock matrix is used
    only if dm is not given. For another density pass fock explicitly.
    With project_1c=True, remove core and lone-pair orbitals by two-sided
    projection before the multicenter search. The default subtracts their
    populations. The choice of NAOs (nao_method) is independent of the
    depletion rule, see npa.
    """
    if not 0 < lowest <= threshold <= 2 or not 0 < projection < 1:
        raise ValueError('need 0 < lowest <= threshold <= 2 and 0 < projection < 1')
    pop = npa(obj, dm, valence=valence, nao_method=nao_method)
    nblock = len(pop.dm)
    if fock is not None or (dm is None and not isinstance(obj, mole.MoleBase)):
        fock = _fock_blocks(obj, fock, nblock)
    qmax = 3. - nblock
    if structure is not None and isinstance(structure, dict):
        structure = [structure] * nblock
    if structure is not None and len(structure) != nblock:
        raise ValueError('give one Lewis structure for each spin block')
    ncore = np.bincount(pop.atom, pop.kind == 'core', pop.mol.natm).astype(int)
    out = []
    for spin, p in enumerate(pop.dm):
        count = np.trace(p) / qmax
        npair = int(round(count))
        if abs(count - npair) > 1e-4 or npair < ncore.sum() or npair == 0 and nblock == 1:
            raise ValueError(f'cannot assign {np.trace(p):.4f} electrons to Lewis orbitals')
        f = None if fock is None else pop.coeff.T @ fock[spin] @ pop.coeff
        search = _Search(pop, p, ncore, npair, qmax, projection, f, project_1c=project_1c)
        if structure is None:
            result = _best_structure(search, threshold, lowest, three_center)
        else:
            result = search.chosen(structure[spin])
        out.append(Orbitals(pop, spin, result, None if fock is None else fock[spin]))
    return NBO(pop, out)


# ------------------------------------------------------------------- deletions
def _same_density(mf, result):
    """Check the reference before reusing an analysis in a state-specific calculation."""
    mol, _, dm = _prepare(mf, None)
    if len(dm) != len(result.orbitals):
        raise ValueError('the NBO result and the SCF object need the same spin blocks')
    s = mol.intor_symmetric('int1e_ovlp')
    p = result.npa
    if (s.shape != p.s.shape or not np.allclose(s, p.s, atol=1e-9, rtol=1e-9)
            or not np.array_equal(mol.atom_charges(), p.mol.atom_charges())
            or not np.allclose(p.dm, (p.coeff.T @ s) @ dm @ (s @ p.coeff),
                               atol=1e-7, rtol=1e-8)):
        raise ValueError('the NBO result does not belong to this SCF density')
    return s


def delete(mf, result, *, orbitals=(), elements=(), lewis=False, fragments=None):
    """Energy change after deleting elements of the NBO Fock matrix.

    The changed Fock matrix is diagonalized once and the energy functional is
    evaluated once with the new density (no further iterations).
    Only non-Lewis orbitals can be removed by this single-pass method.
    Elements are pairs (i, j) set to zero, lewis removes
    all non-Lewis orbitals, and fragments = [atoms, atoms, ...] removes all
    couplings between Lewis orbitals of one and non-Lewis orbitals of another
    fragment. For open shells give orbitals and elements as an (alpha, beta) pair.
    Returns energy, change (Eh), and the new occupancies.
    """
    blocks = result.orbitals
    if any(b.fock is None for b in blocks):
        raise ValueError('deletions need the SCF Fock matrix')
    _same_density(mf, result)
    for b, f in zip(blocks, _fock_blocks(mf, None, len(blocks))):
        if not np.allclose(b.fock, b.coeff.T @ f @ b.coeff, atol=1e-7, rtol=1e-8):
            raise ValueError('deletions need the Fock matrix of this SCF calculation')
    if fragments is not None:
        fragments = [tuple(x) for x in fragments]
        ids = [i for group in fragments for i in group]
        if (len(ids) != len(set(ids)) or any(not x for x in fragments)
                or any(not isinstance(i, Integral) or not 0 <= i < mf.mol.natm for i in ids)):
            raise ValueError('fragments must be disjoint groups of atom indices')
    if len(blocks) == 2:
        orbitals = orbitals or ((), ())
        elements = elements or ((), ())
        if len(orbitals) != 2 or len(elements) != 2:
            raise ValueError('give orbitals and elements for alpha and beta')
    else:
        orbitals, elements = (orbitals,), (elements,)
    dms, occs = [], []
    for b, gone, pairs in zip(blocks, orbitals, elements):
        n, f = len(b.kind), b.fock.copy()
        gone, pairs = list(gone), [tuple(pair) for pair in pairs]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError('elements must be pairs of orbital indices')
        if any(not isinstance(i, Integral) or not 0 <= i < n
               for i in gone + [i for pair in pairs for i in pair]):
            raise ValueError('orbital index out of range')
        if any(i < b.nlewis for i in gone):
            raise ValueError('single-pass deletion is restricted to non-Lewis orbitals')
        for i, j in pairs:
            if i == j:
                raise ValueError('only off-diagonal elements can be deleted')
            f[i, j] = f[j, i] = 0
        if fragments is not None:
            home = [next((k for k, x in enumerate(fragments) if set(a) <= set(x)), -1)
                    for a in b.atoms]
            for i in range(b.nlewis):
                for j in range(b.nlewis, n):
                    if home[i] != home[j] and min(home[i], home[j]) >= 0:
                        f[i, j] = f[j, i] = 0
        drop = set(gone) | (set(range(b.nlewis, n)) if lewis else set())
        keep = np.array([i for i in range(n) if i not in drop], dtype=int)
        if len(keep) < b.nlewis:
            raise ValueError('too many orbitals deleted')
        v = np.linalg.eigh(f[np.ix_(keep, keep)])[1][:, :b.nlewis]
        d = np.zeros((n, n))
        d[np.ix_(keep, keep)] = b.qmax * v @ v.T
        occs.append(np.diag(d).copy())
        dms.append(b.coeff @ d @ b.coeff.T)
    dm = dms[0] if len(dms) == 1 else np.array(dms)
    if hasattr(mf.make_rdm1(), '__cuda_array_interface__'):
        import cupy
        dm = cupy.asarray(dm)
    energy, reference = float(mf.energy_tot(dm=dm)), float(mf.energy_tot(dm=mf.make_rdm1()))
    return dict(energy=energy, change=energy - reference, occupancy=occs, dm=dm)


# ---------------------------------------------------------------- .47 archive
def _ao_labels(mol):
    center, label = [], []
    for ib in range(mol.nbas):
        ang = mol.bas_angular(ib)
        if mol.cart or ang < 2:
            shell = [100*ang + 1 + m + (0 if mol.cart else 50) for m in range((ang+1)*(ang+2)//2)]
        elif ang == 2:                         # xy yz z2 xz x2-y2
            shell = [251, 253, 255, 252, 254]
        else:                                  # m = -l..l; file order 0, c1, s1, c2, ...
            shell = [100*ang + 51 + (0 if m == 0 else 2*m - 1 if m > 0 else -2*m)
                     for m in range(-ang, ang + 1)]
        label += shell * mol.bas_nctr(ib)
        center += [mol.bas_atom(ib) + 1] * (len(shell) * mol.bas_nctr(ib))
    return center, label


def _contraction(mol):
    ncomp, nprim, ptr, exps, coef = [], [], [], [], []
    for ib in range(mol.nbas):
        ang, e = mol.bas_angular(ib), mol.bas_exp(ib)
        c = mol.bas_ctr_coeff(ib)                  # for normalized primitives
        for k in range(mol.bas_nctr(ib)):
            ncomp.append((ang + 1) * (ang + 2) // 2 if mol.cart else 2*ang + 1)
            nprim.append(len(e))
            ptr.append(len(exps) + 1)
            exps += list(e)
            coef += [(ang, x) for x in c[:, k]]
    out = [('NSHELL', [len(ncomp)]), ('NEXP', [len(exps)]), ('NCOMP', ncomp),
           ('NPRIM', nprim), ('NPTR', ptr), ('EXP', exps)]
    for ang in range(max(x[0] for x in coef) + 1):
        out.append(('C' + _L[ang].upper(), [x if k == ang else 0. for k, x in coef]))
    return out


def read_47(filename, mol=None, *, normalization='auto'):
    """Load an archive for NPA or NBO. See nbo_archive.read_47 for conventions."""
    from .nbo_archive import read_47 as read
    return read(filename, mol, normalization=normalization)


def write_47(filename, mf, dm=None, *, title='', keywords=''):
    """Write a FILE47 archive as documented in the NBO manual, section B.7.

    Free format, upper triangles, atomic units. dm replaces the SCF density,
    then the Fock matrix and the orbitals of mf are left out.
    """
    mol, _, d = _prepare(mf, dm)
    if mol.nbas and max(mol.bas_angular(i) for i in range(mol.nbas)) > (5 if mol.cart else 6):
        raise ValueError('the format covers l <= 6 (Cartesian l <= 5)')
    s = mol.intor_symmetric('int1e_ovlp')
    norm = 1 / np.sqrt(np.diag(s))                  # the format assumes normalized AOs

    def values(x):
        x = np.ravel(x)
        return '\n'.join(' ' + ' '.join(f'{y:.16E}' if isinstance(y, float) else str(y)
                                        for y in x[i:i + 5].tolist())
                         for i in range(0, len(x), 5))

    def triangle(ms):
        return '\n'.join(values(np.asarray(m)[np.tril_indices(mol.nao)]) for m in ms)

    def operator(ms):
        return triangle([norm[:, None] * m * norm for m in ms])

    center, label = _ao_labels(mol)
    text = f' $GENNBO NATOMS={mol.natm} NBAS={mol.nao} UPPER BODM BOHR'
    text += (' OPEN' if len(d) == 2 else '') + ' $END\n'
    text += f' $NBO {keywords} $END\n $COORD\n {title[:78]}\n'
    for a, xyz in enumerate(mol.atom_coords()):
        z = mol.atom_charge(a)
        full = 0 if mole.is_ghost_atom(mol.atom_symbol(a)) else z + mol.atom_nelec_core(a)
        text += f' {full} {z} ' + ' '.join(f'{x:.12f}' for x in xyz) + '\n'
    text += ' $END\n'
    lists = [('BASIS', '\n'.join(f' {k} =\n{values(v)}' for k, v in
                                 (('CENTER', center), ('LABEL', label)))),
             ('CONTRACT', '\n'.join(f' {k} =\n{values(v)}' for k, v in _contraction(mol))),
             ('OVERLAP', operator([s])),
             ('DENSITY', triangle([m / norm[:, None] / norm for m in d]))]
    if dm is None:
        lists.append(('FOCK', operator(_fock_blocks(mf, None, len(d)))))
        c = host(mf.mo_coeff)
        c = c[None] if c.ndim == 2 else c
        c = np.repeat(c, 2, axis=0) if len(c) < len(d) else c
        full = np.zeros((len(d), mol.nao, mol.nao))
        full[:, :, :c.shape[2]] = c / norm[:, None]
        lists.append(('LCAOMO', values(full.transpose(0, 2, 1))))
    lists += [('KINETIC', operator([mol.intor_symmetric('int1e_kin')])),
              ('DIPOLE', operator(mol.intor_symmetric('int1e_r', comp=3)))]
    text += ''.join(f' ${name}\n{body}\n $END\n' for name, body in lists)
    with open(filename, 'w') as f:
        f.write(text)
