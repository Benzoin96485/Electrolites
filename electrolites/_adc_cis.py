"""Principal CIS singles submatrices from the ADC active-space integrals."""
import numpy as np

from ._population import array_module


def _entries(tensor, i, a, j, b, xp, *, exchange=False):
    """Gather (ij|ab) or (ia|bj), using one occupied slice for HDF5."""
    if isinstance(tensor, xp.ndarray):
        return (tensor[i[:, None], j, a[:, None], b] if exchange
                else tensor[i[:, None], a[:, None], b, j])
    # Out-of-core CPU transformations expose h5py datasets. They do not
    # support the multi-axis gathering above.
    out = xp.empty((len(i), len(j)))
    for occ in np.unique(i):
        idx = i == occ
        slab = tensor[occ]
        out[idx] = (slab[j, a[idx, None], b] if exchange else slab[a[idx, None], b, j])
    return out


def _sector(energy, no, oovv, ovvo, weight, xp):
    nv = len(energy)-no
    gap = energy[no:]-energy[:no, None]
    diagonal = gap.copy()
    for i in range(no):
        diagonal[i] -= xp.asarray(oovv[i, i]).diagonal()
        if weight:
            diagonal[i] += weight*xp.asarray(ovvo[i, :, :, i]).diagonal()
    return (gap.ravel(), diagonal.ravel(), nv, oovv, ovvo, weight)


def matrix(es, eris, *, triplet=False, rows=None, size=None):
    """Diagonal and a principal submatrix in selected physical singles order.

    rows indexes the full active singles. For a closed-shell triplet these
    are the alpha representatives of the spin-odd orbits. A finite size
    selects the lowest diagonal entries, indexed relative to rows.
    """
    unrestricted = hasattr(es, 'mo_energy_a')
    xp = array_module(es.mo_energy_a if unrestricted else es.mo_energy)
    if unrestricted:
        i, j = es._nocc
        sectors = [_sector(es.mo_energy_a, i, eris.oovv, eris.ovvo, int(not triplet), xp)]
        if not triplet:
            sectors.append(_sector(es.mo_energy_b, j, eris.OOVV, eris.OVVO, 1, xp))
    else:
        sectors = [_sector(es.mo_energy, es._nocc, eris.oovv, eris.ovvo, 2, xp)]
    gap, diagonal = (xp.concatenate([s[k] for s in sectors]) for k in range(2))
    if rows is None:
        rows = xp.arange(len(gap))
    else:
        rows = xp.asarray(rows)
        gap, diagonal = gap[rows], diagonal[rows]
    selected = xp.arange(len(rows))
    if size is not None and size < len(rows):
        selected = xp.sort(xp.argsort(diagonal)[:size])
    ids = rows[selected]
    out = xp.zeros((len(ids), len(ids)))
    offset = 0
    orbital = []
    for delta, _, nv, oovv, ovvo, weight in sectors:
        idx = xp.flatnonzero((ids >= offset) & (ids < offset+len(delta)))
        offset_ids = ids[idx]-offset
        i, a = offset_ids//nv, offset_ids%nv
        orbital.append((idx, i, a))
        offset += len(delta)
        if not len(idx):
            continue
        block = -_entries(oovv, i, a, i, a, xp, exchange=True)
        if weight:
            block += weight*_entries(ovvo, i, a, i, a, xp)
        out[idx[:, None], idx] = block
    if len(orbital) == 2:
        (alpha, i, a), (beta, j, b) = orbital
        if len(alpha) and len(beta):
            ab = _entries(eris.ovVO, i, a, j, b, xp)
            out[alpha[:, None], beta] = ab
            out[beta[:, None], alpha] = ab.T
    loc = xp.arange(len(ids))
    out[loc, loc] += gap[selected]
    if not bool(xp.allclose(out.diagonal(), diagonal[selected], rtol=0., atol=1.e-10)):
        raise ArithmeticError('inconsistent CIS diagonal')
    return gap, diagonal, selected, out
