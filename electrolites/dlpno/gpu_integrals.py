"""GPU local three-center integrals and auxiliary-atom density contractions.

The host provider retains its bounded cache and discrete support maps.
Only one compact AO/auxiliary block is sent through the GPU at a time;
there is no global AO three-center integral or derivative allocation.
Two-center metrics and the small index maps remain on the CPU.
"""
import time

import numpy as np
import cupy as cp
from pyscf import gto
from gpu4pyscf.df.int3c2e_bdiv import (
    aux_e2, Int3c2eOpt, _int3c2e_ip1_evaluator,
    int3c2e_scheme_ip1, int3c2e_scheme_ipaux)

from .local_integrals import LocalRIBlocks, compact_molecule, shell_tiles, symmetric_density


def _screen_pairs(opt, pairs):
    """Apply the energy's symmetric mask after shell sorting, before Rys."""
    if pairs is None:
        return
    owner = cp.asarray(opt.mol._bas[:, gto.ATOM_OF])
    allowed = cp.asarray(pairs)
    for key, codes in opt.bas_ij_cache.items():
        i, j = divmod(codes, opt.mol.nbas)
        opt.bas_ij_cache[key] = codes[allowed[owner[i], owner[j]]]


def _screened_values(mol, aux, pairs):
    opt = Int3c2eOpt(mol, aux).build()
    _screen_pairs(opt, pairs)
    evaluate, sorting = opt.int3c2e_evaluator(reorder_aux=True, cart=mol.cart)[:2]
    coeff = cp.empty_like(opt.aux_coeff)
    coeff[sorting] = opt.aux_coeff
    address = opt.pair_and_diag_indices(cart=mol.cart)[0]
    rows, cols = divmod(address, mol.nao)
    block = evaluate() @ coeff
    values = cp.zeros((mol.nao, mol.nao, aux.nao))
    values[rows, cols] = values[cols, rows] = block
    return values


class GPULocalRIBlocks(LocalRIBlocks):
    def _evaluate_raw(self, mol, aux, intor, comp, pairs=None):
        kinds = {'int3c2e': ('', 1), 'int3c2e_ip1': ('ip1', 3),
                 'int3c2e_ip2': ('ip2', 3)}
        if intor not in kinds or kinds[intor][1] != comp:
            raise NotImplementedError(f'Unsupported GPU local integral {intor}, comp={comp}')
        start = time.perf_counter()
        # The Rys implementation supports independent AO/auxiliary atom
        # tables. Legacy VHFOpt incorrectly aliases their atom numbers
        # for independently compacted local domains.
        if comp == 1:
            value = aux_e2(mol, aux) if pairs is None else _screened_values(mol, aux, pairs)
        else:
            value = self._derivative(mol, aux, intor, pairs)
        result = value.get()
        self.counts['gpu_integral_calls'] = self.counts.get('gpu_integral_calls', 0)+1
        self.counts['gpu_integral_seconds'] = self.counts.get('gpu_integral_seconds', 0.)+time.perf_counter()-start
        self.counts['gpu_largest_integral_bytes'] = max(self.counts.get('gpu_largest_integral_bytes', 0), value.nbytes)
        return result

    @staticmethod
    def _derivative(mol, aux, intor, pairs=None):
        # ip1 is not symmetric in its AO indices. Request both shell
        # orientations, then restore contractions and spherical order.
        opt = Int3c2eOpt(mol, aux).build(cutoff=1e-14, tril=False)
        _screen_pairs(opt, pairs)
        # fill_int3c2e_ip1/ipaux have GOUT_IP1_WIDTH=27. The helper's
        # default omits this bound and leaves high-l output unwritten.
        scheme, kernel = ((int3c2e_scheme_ip1(gout_width=27), 'fill_int3c2e_ip1')
                          if intor == 'int3c2e_ip1' else
                          (int3c2e_scheme_ipaux(gout_width=27), 'fill_int3c2e_ipaux'))
        evaluate, sorting, offsets = _int3c2e_ip1_evaluator(
            opt, scheme, max(1, opt.auxmol.nao), kern=kernel)
        aux_coeff = cp.empty_like(opt.aux_coeff)
        aux_coeff[sorting] = opt.aux_coeff
        address = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
        rows, cols = divmod(address, opt.mol.nao)
        coeff = opt.coeff
        result = cp.zeros((3, mol.nao, mol.nao, aux.nao))
        for batch in range(len(offsets)-1):
            buffer = cp.zeros((3, address.size, offsets[batch+1]-offsets[batch]))
            block = evaluate(batch, out=buffer)
            matrix = cp.zeros((3, opt.mol.nao, opt.mol.nao, block.shape[-1]))
            matrix[:, rows, cols] = block
            result += cp.einsum('xmnp,mi,nj,pQ->xijQ', matrix, coeff, coeff,
                                aux_coeff[offsets[batch]:offsets[batch+1]], optimize=True)
        return result

    def _transform_raw(self, raw, left, right):
        start = time.perf_counter()
        result = cp.einsum('mnQ,mi,nj->Qij', cp.asarray(raw), cp.asarray(left),
                           cp.asarray(right), optimize=True).get()
        self.counts['gpu_transform_calls'] = self.counts.get('gpu_transform_calls', 0)+1
        self.counts['gpu_transform_seconds'] = self.counts.get('gpu_transform_seconds', 0.)+time.perf_counter()-start
        return result

    def _pullback_aux_atom(self, atom, terms, coefficient_bars, force):
        start = time.perf_counter()
        base = self.base
        kinds = dict(qij=('lmo', 'lmo'), qia=('lmo', 'pao'), qab=('pao', 'pao'))
        columns = dict(lmo=set(), pao=set())
        for name, _, i, j, _ in terms:
            left, right = kinds[name]
            columns[left].update(i)
            columns[right].update(j)
        columns = {k: np.asarray(sorted(v), dtype=int) for k, v in columns.items() if v}
        ao_atoms = np.unique(np.concatenate([self.maps.union(k, v) for k, v in columns.items()]))
        rows = np.concatenate([base.atom_bfs[int(a)] for a in ao_atoms])
        coeff = {k: cp.asarray(self.maps.matrix(k, v, ao_atoms)[1]) for k, v in columns.items()}
        nq = len(base.atom_ribfs[atom])
        h = {k: cp.zeros((nq, len(rows), len(v))) for k, v in columns.items()}
        for name, q, i, j, weight in terms:
            kind1, kind2 = kinds[name]
            left, right = np.unique(i), np.unique(j)
            p1, p2 = np.searchsorted(columns[kind1], left), np.searchsorted(columns[kind2], right)
            density = cp.zeros((nq, len(left), len(right)))
            indices = (np.searchsorted(base.atom_ribfs[atom], q),
                       np.searchsorted(left, i), np.searchsorted(right, j))
            indices = tuple(cp.asarray(index) for index in indices)
            weight = cp.asarray(weight)
            if weight.ndim == 3:
                if name == 'qab':
                    weight = weight*cp.asarray(self.pao_pair_mask[i[:, None], j])[None]
                indices = cp.ix_(*indices)
            cp.add.at(density, indices, weight)
            h[kind1][:, :, p1] += cp.einsum('nj,Qij->Qni', coeff[kind2][:, p2], density)
            h[kind2][:, :, p2] += cp.einsum('mi,Qij->Qmj', coeff[kind1][:, p1], density)
        raw = cp.asarray(self.raw(ao_atoms, [atom]))
        gamma = None if force is None or self.derivative_tile_ao else cp.zeros_like(raw)
        self.counts['largest_backtransform_ao'] = max(self.counts.get('largest_backtransform_ao', 0), len(rows))
        self.counts['peak_local_density_bytes'] = max(self.counts.get('peak_local_density_bytes', 0),
                                                     (0 if gamma is None else gamma.nbytes)
                                                     + sum(v.nbytes for v in h.values()))
        for kind, selected in columns.items():
            gradient = cp.einsum('mnQ,Qni->mi', raw, h[kind], optimize=True)
            gradient *= cp.asarray(self.maps.mask(kind, selected, rows))
            coefficient_bars[kind][np.ix_(rows, selected)] += gradient.get()
            if gamma is not None:
                gamma += .5*cp.einsum('mi,Qni->mnQ', coeff[kind], h[kind], optimize=True)
        if force is None:
            return
        if gamma is None:
            del raw
            self._contract_ip1(atom, ao_atoms, coeff, h, force)
        else:
            derivative = cp.asarray(self.raw(ao_atoms, [atom], 'int3c2e_ip1', 3))
            centers = -cp.einsum('mnQ,xmnQ->xm', gamma+gamma.transpose(1, 0, 2), derivative).get()
            for xyz in range(3):
                np.add.at(force[:, xyz], base.bf_atom[rows], centers[xyz])
            del derivative
            derivative = cp.asarray(self.raw(ao_atoms, [atom], 'int3c2e_ip2', 3))
            force[atom] -= cp.einsum('mnQ,xmnQ->x', gamma, derivative).get()
        self.counts['gpu_backtransform_atoms'] = self.counts.get('gpu_backtransform_atoms', 0)+1
        self.counts['gpu_backtransform_seconds'] = self.counts.get('gpu_backtransform_seconds', 0.)+time.perf_counter()-start

    def _contract_ip1(self, atom, ao_atoms, coefficients, h, force):
        """Contract packed Cartesian shell pairs directly on the device."""
        mol = compact_molecule(self.base.mol, ao_atoms)
        aux = compact_molecule(self.base.auxmol, [atom])
        opt = Int3c2eOpt(mol, aux).build(cutoff=1e-14, tril=False)
        _screen_pairs(opt, self._pair_mask(ao_atoms))
        loc = opt.mol.ao_loc
        owner = ao_atoms[opt.mol._bas[:, gto.ATOM_OF]]
        if np.all(owner == atom):
            return
        # Transform each factor once. The large AO pair density and
        # derivative need never be restored to a full square matrix.
        c = opt.coeff
        factors = {k: c @ a for k, a in coefficients.items()}
        other = {k: c @ b for k, b in h.items()}
        aux_c = opt.aux_coeff
        scheme = int3c2e_scheme_ip1(gout_width=27)
        delta = cp.zeros((opt.mol.nao, 3))
        for left, right, cache in _pair_tiles(opt, loc, owner == atom, self.derivative_tile_ao):
            opt.bas_ij_cache = cache
            evaluate, sorting, offsets = _int3c2e_ip1_evaluator(
                opt, scheme, max(1, opt.auxmol.nao), kern='fill_int3c2e_ip1')
            aux_sorted = cp.empty_like(aux_c)
            aux_sorted[sorting] = aux_c
            address = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
            rows, cols = divmod(address, opt.mol.nao)
            density = symmetric_density(factors, other, left, right)
            weights = density[:, rows-left.start, cols-right.start].T
            for batch, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
                block = cp.zeros((3, address.size, hi-lo))
                evaluate(batch, out=block)
                self._count_tile(block, density, other)
                self.counts['gpu_integral_calls'] += 1
                self.counts['gpu_largest_integral_bytes'] = max(
                    self.counts['gpu_largest_integral_bytes'], block.nbytes)
                values = cp.einsum('xpq,pq->px', block, weights @ aux_sorted[lo:hi].T)
                cp.add.at(delta, rows, -values)
                del block
        values = delta.get()
        np.add.at(force, np.repeat(owner, np.diff(loc)), values)
        force[atom] -= values.sum(axis=0)

    def statistics(self):
        result = super().statistics()
        result['producer'] = 'local_gpu_3center_host_metric'
        return result


def _pair_tiles(opt, loc, omit, limit):
    """Partition the engine's already screened shell pairs, preserving order."""
    cache = opt.bas_ij_cache
    tiles = list(shell_tiles(loc, limit))
    tile_id = np.empty(opt.mol.nbas, dtype=int)
    for t, (i, j) in enumerate(tiles):
        tile_id[i:j] = t
    spans = [slice(loc[i], loc[j]) for i, j in tiles]
    groups = {}
    for key, pairs in cache.items():
        codes = pairs.get()
        i, j = divmod(codes, opt.mol.nbas)
        keep = ~omit[i]
        labels = tile_id[i[keep]]*len(tiles)+tile_id[j[keep]]
        if not len(labels):
            continue
        order = np.argsort(labels, kind='stable')
        ids, first = np.unique(labels[order], return_index=True)
        for label, part in zip(ids, np.split(codes[keep][order], first[1:])):
            groups.setdefault(label, {})[key] = part
    # Keep empty diagonal categories for the engine's address layout.
    for label, selected in groups.items():
        i, j = divmod(label, len(tiles))
        yield spans[i], spans[j], {k: cp.asarray(selected[k]) if k in selected else v[:0]
                                  for k, v in cache.items()}
