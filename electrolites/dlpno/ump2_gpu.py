"""Single-device three-center integrals and rectangular spin-PNO iterations.

Host and device backends use the same orbital, domain and PNO selection.
Only the converged pair amplitudes are needed by the host response tape.
"""
import numpy as np
import cupy as cp
from pyscf import lib

from .ccsd_gpu import _DeviceDIIS
from .ragged import ChainPlan, Layout, Ragged, op


def _budget(base):
    free, _ = cp.cuda.runtime.memGetInfo()
    # Leave workspace for the CUDA libraries and concurrent allocations.
    available = int(.70*free) + cp.get_default_memory_pool().free_bytes()
    if base.gpu_memory is not None:
        available = min(available, int(base.gpu_memory*(1 << 20)))
    return available


def _check(nbytes, budget, task):
    if nbytes > budget:
        raise MemoryError(f'DLPNO-UMP2 GPU {task} needs about {nbytes/(1<<20):.1f} MiB '
                          f'but only {budget/(1<<20):.1f} MiB is available')


def integral_memory(base, comp):
    """Limit each shell tile, allowing cartesian buffers and Rys workspace."""
    budget = _budget(base)
    nao = max(base.mol.nao, base.mol.nao_cart())
    width = int(np.diff(base.auxmol.ao_loc_nr()).max())
    _check(128*comp*nao**2*width, budget, 'integral tile')
    # _aux_blocks divides this size by 16*comp*nao_sph**2.
    return min(2.e9, budget/8*(base.mol.nao/nao)**2)


def ao_block(base, start, stop, intor):
    """Rys integral batches in the original AO/auxiliary order."""
    from gpu4pyscf.df.int3c2e_bdiv import aux_e2
    from .gpu_integrals import GPULocalRIBlocks
    aux = base.auxmol.copy(deep=False)
    aux._bas = aux._bas[start:stop].copy()
    stats = base.gpu_stats
    if intor == 'int3c2e':
        stats['integral_blocks'] += 1
        return aux_e2(base.mol, aux).transpose(2, 0, 1)
    if intor == 'int3c2e_ip1':
        stats['derivative_blocks'] += 1
        ip = GPULocalRIBlocks._derivative(base.mol, aux, intor)
        return ip.transpose(0, 3, 1, 2)
    raise NotImplementedError(f'unsupported DLPNO-UMP2 GPU integral {intor}')


def _coupling(base, layout, left, right):
    """Project T(q) to pair p by S_left(p,q) @ T(q) @ S_right(p,q).T."""
    terms = [(p, q, j, -sign*f) for p, row in enumerate(base.links)
             for j, (q, sign, f, *_) in enumerate(row)]
    budget = _budget(base)
    size = (13 + 2*base.opt['DIIS_MAX_VECS'])*layout.nbytes()
    if not terms:
        _check(size, budget, 'amplitudes')
        return None
    p, q = np.array([x[:2] for x in terms], dtype=np.int64).T
    left_layout = Layout(left[p], left[q])
    right_layout = Layout(right[p], right[q])
    size += left_layout.nbytes()+right_layout.nbytes()+64*len(terms)
    _check(size, budget, 'amplitudes and overlaps')
    sl = Ragged.from_list(left_layout, [base.overlap[i][0][j, :, :left[k]] for i, k, j, _ in terms])
    sr = Ragged.from_list(right_layout, [base.overlap[i][1][j, :, :right[k]] for i, k, j, _ in terms])
    w = cp.asarray([x[-1] for x in terms])
    ids = np.arange(len(terms))
    plan = ChainPlan(layout, p, [op(left_layout, ids), op(layout, q), op(right_layout, ids, True)],
                     max_batch_bytes=min(1 << 27, max(1, (budget-size)//4)))
    base.gpu_stats.update(links=len(terms), overlap_bytes=left_layout.nbytes()+right_layout.nbytes())
    return lambda residual, t: plan.run(residual, [sl, t, sr], w=w)


def iterate(base):
    """Batched Jacobi/DIIS with distinct alpha and beta ranks per pair."""
    pairs, opt = base.pair, base.opt
    left, right = np.array([d.k.shape for d in pairs]).T
    layout = Layout(left, right)
    base.gpu_stats.update(pairs=len(pairs), amplitude_bytes=layout.nbytes())
    coupling = _coupling(base, layout, left, right)
    t = Ragged.from_list(layout, [d.t for d in pairs])
    k = Ragged.from_list(layout, [d.k for d in pairs])
    gap = Ragged.from_list(layout, [d.gap for d in pairs])
    for a, mask in zip(gap.data, layout.mask()):
        a += 1.-mask                   # avoid 0/0 on padding
    same = cp.asarray([s == u for s, u, _, _ in base.selection.pairs])
    diis, previous = _DeviceDIIS(opt['DIIS_MAX_VECS']), 0.
    try:
        for cycle in range(1, opt['MAXITER']+1):
            residual = k + gap*t
            if coupling is not None:
                coupling(residual, t)
            error = cp.max(cp.abs(residual.flat()))
            energy = k.vdot_items(t)
            os, ss, error = cp.stack((energy @ (~same).astype(cp.float64),
                                      .5*(energy @ same.astype(cp.float64)), error)).get()
            base.iterations, base.residual = cycle, float(error)
            lib.logger.debug(base, 'GPU UMP2 cycle %d  E = %.10f  max residual %.2e',
                             cycle, os+ss, error)
            if error < opt['R_CONVERGENCE'] and abs(os+ss-previous) < opt['E_CONVERGENCE']:
                for d, final in zip(pairs, t.to_list()):
                    d.t = final
                base.gpu_stats.update(iterations=cycle, host_diis=bool(diis.host))
                return [float(os), float(ss)]
            previous = os+ss
            update = residual/gap
            t.set_flat(diis.update((t-update).flat(), update.flat()))
    finally:
        diis.close()
    raise RuntimeError(f'GPU DLPNO-UMP2 did not converge (residual {error:.1e})')
