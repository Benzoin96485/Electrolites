"""Block-sparse local RI for the external FIC-NEVPT2 equations.

Only retained pairs enter the integral schedule. For a given auxiliary
atom Q and internal orbital i we store (Q|i p) once, over just the union
of active and raw PAO columns p used in pairs containing this (Q,i).
"""

from collections import defaultdict
from functools import lru_cache, partial

import numpy as np
from pyscf import df, gto, lib
from scipy.linalg import solve_triangular


def fitting_centers(mol, aux, s, internal, nc, cutoff):
    """Atom-complete domains, with one shared active union."""
    available = np.unique(aux._bas[:, gto.ATOM_OF])
    if not cutoff:
        return [tuple(available)] * (nc + 1)
    # Ordinary Mulliken populations share an overlap contribution equally.
    # A diagonal-population-weighted split changes both fitting domains and
    # energies at the CH2 cluster threshold crossings in the ORCA archive.
    ao = internal * (s @ internal)
    pops = np.column_stack(
        [ao[lo:hi].sum(axis=0) for _, _, lo, hi in mol.aoslice_by_atom()]
    )
    maps = []
    for p in list(pops[:nc]) + [np.max(abs(pops[nc:]), axis=0)]:
        keep = available[abs(p[available]) > cutoff]
        if not len(keep):
            raise ValueError("t_cut_mkn leaves an empty auxiliary domain")
        maps.append(tuple(keep))
    return maps


def _union(maps, keys):
    return tuple(sorted(set().union(*(maps[k] for k in keys))))


def _metric(aux, atoms):
    """Factor only the metric on the union of the two fitting domains."""
    sub = aux.copy(deep=False)
    sub._bas = aux._bas[np.isin(aux._bas[:, gto.ATOM_OF], atoms)]
    return np.linalg.cholesky(sub.intor_symmetric("int2c2e"))


def _schedule(pairs, domains, maps, nc, ni, counts):
    """Build the extended PAO map before allocating any three-index tensors."""
    # One bit per raw column. This keeps the planning phase compact even
    # when weak screening gives nearly identical extended PAO unions.
    tasks = defaultdict(lambda: defaultdict(int))
    if domains.maps is None:
        masks = [(1 << domains.raw.shape[1]) - 1] * (nc + 1)
    else:
        masks = [
            int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")
            for mask in domains.maps
        ]
    largest = 0
    for keys in pairs:
        atoms = _union(maps, keys)
        largest = max(largest, sum(counts[i] for i in atoms))
        columns = masks[keys[0]] | masks[keys[-1]]
        for q in atoms:
            for g in set(keys):
                for i in range(nc, ni) if g == nc else (g,):
                    tasks[q][i] |= columns
    return tasks, largest


def _blocks(mol, aux, tasks, internal, raw, nact, slices, max_bytes):
    """Contract both orbital indices on small batches of auxiliary shells."""
    loc = aux.ao_loc_nr()
    n = mol.nao
    cap = max(1, int(max_bytes // (8 * n * n)))
    opt = gto.moleintor.make_cintopt(
        mol._atm, mol._bas, mol._env, mol._add_suffix("int3c2e")
    )
    factors = {}
    for q, work in tasks.items():
        start, end, lo, hi = slices[q]
        left = internal[:, list(work)].T
        for i, cols in work.items():
            mask = np.frombuffer(
                cols.to_bytes((raw.shape[1] + 7) // 8, "little"), np.uint8
            )
            index = np.flatnonzero(np.unpackbits(mask, bitorder="little")).astype(
                np.int32
            )
            factors[q, i] = index, np.empty((nact + len(index), hi - lo))
        while start < end:
            stop = np.searchsorted(loc, loc[start] + cap, side="right") - 1
            stop = int(min(end, max(start + 1, stop)))
            block = df.incore.aux_e2(
                mol,
                aux,
                aosym="s2ij",
                cintopt=opt,
                shls_slice=(0, mol.nbas, 0, mol.nbas, start, stop),
            )
            mats = lib.unpack_tril(block.T)
            tmp = (left @ mats).transpose(1, 0, 2)
            del block, mats
            sl = slice(loc[start] - lo, loc[stop] - lo)
            for z, i in enumerate(work):
                index, b = factors[q, i]
                b[:nact, sl] = (tmp[z] @ internal[:, -nact:]).T
                b[nact:, sl] = (tmp[z] @ raw[:, index]).T
            del tmp
            start = stop
    return factors


class SparsePlan:
    """Count retained entries before choosing a layout or evaluating ERIs."""

    def __init__(self, mol, s, internal, nc, auxbasis, cutoff, domains, pairs):
        self.aux = aux = df.addons.make_auxmol(mol, auxbasis)
        self.maps = fitting_centers(mol, aux, s, internal, nc, cutoff)
        self.slices = slices = aux.aoslice_by_atom()
        counts = slices[:, 3] - slices[:, 2]
        ni = internal.shape[1]
        self.nact = na = ni - nc
        self.tasks, self.largest = _schedule(pairs, domains, self.maps, nc, ni, counts)
        self.dense_entries = ni * mol.nao * aux.nao
        self.entries = int(
            sum(
                counts[q] * (na + cols.bit_count())
                for q, rows in self.tasks.items()
                for cols in rows.values()
            )
        )


class SparseExchange:
    """The same pair-domain metric and exchange as the dense RI route."""

    def __init__(self, mol, internal, raw, plan, memory):
        self.fit_sizes = []
        self.maps, self.nact = plan.maps, plan.nact
        self.separate_diagonal = tuple(
            not set(self.maps[-1]).issubset(g) for g in self.maps[:-1]
        )
        self.entries, self.dense_entries = plan.entries, plan.dense_entries
        aux = plan.aux
        # Reserve four cached Cholesky factors plus a metric and a new
        # factor, or one packed, unpacked and half-transformed AO block.
        room = memory * 1e6 - 8 * self.entries
        shell = int(np.diff(aux.ao_loc_nr()).max())
        if room < 8 * max(6 * plan.largest**2, 3 * shell * mol.nao**2):
            raise MemoryError("Insufficient max_memory for sparse local RI arrays")
        self._fit = lru_cache(maxsize=4)(partial(_metric, aux))
        self.blocks = _blocks(
            mol,
            aux,
            plan.tasks,
            internal,
            raw,
            self.nact,
            plan.slices,
            min(64 << 20, room / 3),
        )

    def __call__(self, i, j, external, keys, domain):
        """Gather raw columns, rotate to this pair's orthonormal PAOs, apply L^-1."""
        atoms = _union(self.maps, keys)
        chol = self._fit(atoms)
        self.fit_sizes.append(len(chol))
        na = self.nact
        columns = domain.columns if domain is not None else ()
        rot = domain.transform if domain is not None else np.empty((0, 0))
        if columns is None:
            columns = tuple(range(len(domain.u)))
            rot = domain.u
        columns = np.array(columns, dtype=np.int32)

        def factors(group):
            x = np.empty((len(group), external.shape[1], len(chol)))
            for p, orb in enumerate(group):
                start = 0
                for q in atoms:
                    index, b = self.blocks[q, orb]
                    idx = np.searchsorted(index, columns)
                    # A search insertion point alone does not establish
                    # membership. In particular an extended diagonal can
                    # require active PAOs absent from every other H pair.
                    if idx.size and (
                        idx[-1] >= len(index) or not np.array_equal(index[idx], columns)
                    ):
                        raise RuntimeError(
                            f"incomplete RI domain for auxiliary atom {q}, orbital {orb}"
                        )
                    stop = start + b.shape[1]
                    x[p, :na, start:stop] = b[:na]
                    x[p, na:, start:stop] = rot.T @ b[na + idx]
                    start = stop
            y = solve_triangular(
                chol, x.reshape(-1, len(chol)).T, lower=True, check_finite=False
            )
            return y.T.reshape(x.shape)

        left, right = list(i), list(j)
        x = factors(left)
        y = x if left == right else factors(right)
        return x[:, None] @ y[None].swapaxes(-1, -2)
