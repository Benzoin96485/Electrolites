"""Same-vector and reoptimized CPU/GPU TDA Hessians with displaced controls."""
import argparse
from contextlib import contextmanager, nullcontext
import json
import resource
from time import perf_counter
from unittest.mock import patch

import numpy as np
from pyscf import dft, gto, scf

from .tda_cpcm import ATOMS, METHODS, differences, overlap
from .tda_hessian import flat
from .triplet_grad import _polish
from electrolites import _td_grid, _td_response, _tda_grid, soc_td, tda_hessian
from electrolites._population import array_module, host


def reference(mol, case, *, gpu, level=0, order=17, iterative=False):
    """Solve the reference and the full device TDA action at this geometry."""
    method, root, solvent = case.split('-')
    if (method not in METHODS or root not in {f'{s}{i}' for s in 'st' for i in range(1, 5)}
            or solvent not in ('vac', 'opt', 'eq', 'optswig', 'eqswig')):
        raise ValueError('specify a method, spin/root and cavity, e.g. cam-s1-opt')
    mf = scf.RHF(mol) if method == 'hf' else dft.RKS(mol, xc=METHODS[method])
    xp = np
    if gpu:
        import cupy as xp
        from gpu4pyscf import solvent as pcm, tdscf  # noqa: F401
        mf = mf.to_gpu()
    if method != 'hf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    if solvent != 'vac':
        mf = mf.PCM()
        surface = 'SWIG' if solvent.endswith('swig') else 'ISWIG'
        mf.with_solvent.set(eps=80.151, lebedev_order=order, surface_discretization_method=surface)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf)
    if solvent == 'vac':
        td = mf.TDA()
    else:
        equilibrium = solvent.startswith('eq')
        td = mf.TDA(equilibrium_solvation=equilibrium)
        if not equilibrium:
            td.with_solvent.eps = 1.3328**2
            td.with_solvent.build()
    td.singlet = root[0] == 's'
    n = mol.nelectron//2
    td.nstates = min(n*(mol.nao-n), 4)
    if iterative:
        td.run(conv_tol=1e-10, lindep=1e-22, max_cycle=150)
        if not np.all(td.converged):
            raise RuntimeError('TDA failed')
    else:
        soc_td._dense(td, n, mol.nao-n, True, td.nstates, xp, 1.e-10, use_action=True)
    return td


def same_vectors(cpu, gpu):
    """Load the CPU canonical solution and normalized roots on the native GPU drivers."""
    import cupy
    # GPU4PySCF deliberately clears J/K and NumInt handles when pickling.
    # Its native shallow views retain both sets of device drivers.
    td = gpu.copy()
    td._scf = gpu._scf.copy()
    for key in ('mo_energy', 'mo_occ', 'mo_coeff'):
        setattr(td._scf, key, cupy.asarray(getattr(cpu._scf, key)))
    td._scf.e_tot = cpu._scf.e_tot
    td.e = cupy.asarray(cpu.e)
    td.xy = [(cupy.asarray(x), 0) for x, _ in cpu.xy]
    td.converged = cpu.converged.copy()
    return td


def _delta(left, right):
    return {k: float(np.max(abs(left[k]-right[k]))) for k in ('energy', 'gradient', 'hessian')}


@contextmanager
def _profile_pool():
    """Route large Rys buffers through the default pool for this control only."""
    import cupy
    from gpu4pyscf.__config__ import num_devices
    if num_devices != 1:
        raise ValueError('use a single visible GPU to profile all Rys allocations')

    class Probe(cupy.cuda.MemoryHook):
        name = 'tda_hessian'
        peak = 0

        def malloc_postprocess(self, **kw):
            self.peak = max(self.peak, pool.used_bytes()-baseline)

    pool = cupy.get_default_memory_pool()
    baseline = pool.used_bytes()
    probe = Probe()
    usage = {}
    # The GPU4PySCF allocator normally bypasses the default memory pool
    # for buffers above 100 MiB, including the main Rys derivative queue.
    with cupy.cuda.using_allocator(pool.malloc), probe:
        yield usage
    usage.update(gpu_peak_mb=probe.peak/1e6, gpu_baseline_mb=baseline/1e6,
                 gpu_reserved_mb=pool.total_bytes()/1e6)


def _lxc_projection(mf, r, p, singlet, t, size):
    """Replay the explicit fourth-derivative term at the computed response."""
    xp = array_module(t)
    h = xp.zeros((len(t), len(t)))
    for center, coords, w, _, _ in _tda_grid._blocks(mf, size, second=False):
        a, a1, _ = _tda_grid._fields(mf, r.kind, center, coords, 2)
        rho = _td_grid._density(a, r.ground, r.kind, xp)
        q = _td_grid._density(a, .5*(p+p.T), r.kind, xp)
        dr = _tda_grid._density1(a, a1+a @ t[:, None], r.ground, r.kind)
        lpp = _tda_grid._kernels(mf, r.kind, rho, q, singlet, False)[-1]
        h += _tda_grid._pair(dr, w*xp.einsum('ijg,xjg->xig', lpp, dr))
    return host(.5*(h+h.T))


def check(case, basis='sto-3g', *, level=0, order=17, fd=None, step=.001, block_size=512,
          compare_reuse=False, audit_lxc=False):
    import cupy

    def run(td):
        stream = cupy.cuda.get_current_stream()
        stream.synchronize()
        watch = patch.object(_tda_grid, 'second', wraps=_tda_grid.second) if audit_lxc else nullcontext()
        with watch as second:
            start = perf_counter()
            result = tda_hessian.analyze(td, state, block_size=block_size)
            stream.synchronize()
            elapsed = perf_counter()-start
        if audit_lxc:
            if not second.called or _tda_grid._slater(td._scf):
                raise ValueError('the LXC audit requires a non-Slater functional')
            result['without_lxc'] = flat(result['hessian'])-_lxc_projection(*second.call_args.args)
            second.reset_mock()
        return result, elapsed

    def gpu_reference(m):
        return reference(m, case, gpu=True, level=level, order=order)

    mol = gto.M(atom=ATOMS['water'], basis=basis, verbose=0)
    state = int(case.split('-')[1][1:])
    cpu = reference(mol, case, gpu=False, level=level, order=order)
    gpu = gpu_reference(mol)
    control, cpu_s = run(cpu)
    same = same_vectors(cpu, gpu)
    with _profile_pool() as usage:
        fixed, _ = run(same)
    # Time the fresh GPU solution without the memory sampler or first-use JIT.
    native, gpu_s = run(gpu)
    row = dict(case=case, basis=basis, nao=mol.nao, level=level, order=order, block_size=block_size,
               cpu_s=cpu_s, gpu_s=gpu_s, fixed_workspace_mb=fixed['workspace_mb'], **usage,
               host_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               fixed=_delta(fixed, control), optimized=_delta(native, control),
               overlap=overlap(cpu, gpu, state), cpu_points=control.get('cpcm', {}).get('points'))
    row.update({k: v for k, v in native.items() if k not in ('gradient', 'hessian', 'without_lxc')})
    if audit_lxc:
        row['difference_without_lxc'] = {
            key: float(np.max(abs(control['without_lxc']-result['without_lxc'])))
            for key, result in (('fixed', fixed), ('optimized', native))}
    if compare_reuse:
        quadratic = _td_response.quadratic

        def krylov(*args, **kwargs):
            kwargs.pop('orbital_solver', None)
            return quadratic(*args, **kwargs)

        with patch.object(_td_response, 'quadratic', krylov):
            with _profile_pool() as old_usage:
                old_fixed, _ = run(same)
            old, old_s = run(gpu)
        if old['reused_cpscf'] or not native['reused_cpscf']:
            raise RuntimeError('CP-SCF reuse control failed')
        row['separate_adjoint'] = dict(gpu_s=old_s, fixed_workspace_mb=old_fixed['workspace_mb'],
                                       **old_usage, fixed=_delta(old_fixed, control),
                                       optimized=_delta(old, control), vs_reused=_delta(old, native))
    if fd:
        h = flat(native['hessian'])
        d = np.arange(1, 10, dtype=float).reshape(3, 3)
        d[1] *= -1.
        directions = np.eye(len(h)) if fd == 'full' else (d.ravel()/np.linalg.norm(d))[None]
        row['differences'] = differences(gpu, state, gpu_reference, directions, native['energy'],
                                         h, native['gradient'], (step*2, step))
    return row


def main():
    import cupy
    import gpu4pyscf
    import pyscf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+', help='method-root-vac|opt|eq|optswig|eqswig')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--order', type=int, default=17)
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--fd', choices=('direction', 'full'))
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--compare-reuse', action='store_true', help='also solve Z separately by Krylov')
    parser.add_argument('--audit-lxc', action='store_true', help='isolate the explicit fourth XC derivative')
    parser.add_argument('--fast', action='store_true', help='opt in to Electrolites J/K patches')
    args = vars(parser.parse_args())
    patches = ()
    if args.pop('fast'):
        import electrolites
        patches = electrolites.patch('fastj', 'fastk', 'fastjk', 'fastjkip1', 'fastejk2')
    device = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
    print(json.dumps(dict(device=device['name'].decode(), cupy=cupy.__version__,
                          gpu4pyscf=gpu4pyscf.__version__, pyscf=pyscf.__version__,
                          patches=patches)), flush=True)
    for case in args.pop('cases'):
        print(json.dumps(check(case, **args), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
