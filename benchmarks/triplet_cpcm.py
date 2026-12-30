"""Full-response triplet LR-C-PCM gradients from independently displaced energies.

    python -m benchmarks.triplet_cpcm water-hf-opt water-pbe0-eq --fd all --field
    python -m benchmarks.triplet_cpcm water-hf-eq water-cam-opt --gpu --fd axis

The default axis is oxygen y in water. The output records the matched root,
both centered slopes and their Richardson extrapolate. All units are atomic.
"""
import argparse
from functools import partial
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from .tda_cpcm import ATOMS, METHODS
from .triplet_cpcm_orca import H2S
from .triplet_fd import _match
from .triplet_grad import _polish
from electrolites import soc_td, triplet_grad
from electrolites._population import array_module, host


def _point_gpu_tdhf(td, xp):
    """Benchmark only. Restart failed Davidson solves with a fresh subspace."""
    for lindep in (1.e-16, 1.e-14, 1.e-20):
        # GPU4PySCF can reuse td.xy for the next starting vectors.
        td.xy = None
        td.run(conv_tol=1.e-8, lindep=lindep, max_cycle=200)
        if (len(td.e) != td.nstates or len(td.xy) != td.nstates
                or not np.all(host(td.converged))):
            continue
        xy = xp.stack([xp.concatenate((x.ravel(), y.ravel())) for x, y in td.xy])
        applied = td.gen_vind()[0](xy)
        errors = xp.linalg.norm(applied-xp.asarray(td.e)[:, None]*xy, axis=1)
        if bool(xp.all(errors < 1.e-8)):
            return td
    raise RuntimeError('point TDHF roots did not converge to the required residual')


def solve(mol, method='hf', *, tda=False, singlet=False, gpu=False, equilibrium=False,
          eps=80.151, optical=1.3328**2, surface='ISWIG', order=11, level=1,
          perturbation=None, iterative=False, nstates=4, point=False, width_table='jcp2005',
          switch_cutoff=None, diis=True):
    """Rebuild the entire PCM-SCF and response problem, without any gradient code."""
    mf = scf.RHF(mol) if method == 'hf' else dft.RKS(mol, xc=METHODS[method])
    xp = np
    if gpu:
        import cupy as xp
        from gpu4pyscf import solvent, tdscf  # noqa: F401
        mf = mf.to_gpu()
    if method != 'hf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    if not diis:
        mf.diis = False
    if perturbation is not None:
        h = xp.asarray(mf.get_hcore()) + xp.asarray(perturbation)
        mf.get_hcore = lambda *args: h
    if not point and (width_table != 'jcp2005' or switch_cutoff is not None):
        raise ValueError('custom width or cutoff requires the point solute model')
    if point:
        from electrolites import td_point_potential
        if eps is None:
            raise ValueError('point solute potentials require a C-PCM reference')
        mf = td_point_potential.attach(mf, eps=eps, lebedev_order=order,
                                       surface_discretization_method=surface,
                                       width_table=width_table, switch_cutoff=switch_cutoff)
    elif eps is not None:
        mf = mf.PCM()
        mf.with_solvent.set(eps=eps, lebedev_order=order, surface_discretization_method=surface)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    _polish(mf)
    if not tda and method != 'hf' and not iterative:
        # Use the full X/Y action even for pure KS. Its default Casida
        # action is a squared N-dimensional operator, not a 2N problem.
        if gpu:
            from gpu4pyscf.solvent.tdscf.pcm import make_tdscf_object as wrap
            from gpu4pyscf.tdscf.rks import TDDFT
        else:
            from pyscf.solvent._attach_solvent import _for_tdscf as wrap
            from pyscf.tdscf.rks import TDDFT
        td = TDDFT(mf)
        if eps is not None:
            td = wrap(td, equilibrium_solvation=equilibrium)
            if point:
                td = td_point_potential._protect_td(td)
    else:
        driver = mf.TDA if tda else mf.TDHF if method == 'hf' else mf.TDDFT
        td = driver() if eps is None else driver(equilibrium_solvation=equilibrium)
    if eps is not None and not equilibrium:
        td.with_solvent.eps = optical
        td.with_solvent.build()
    td.singlet = singlet
    n = mol.nelectron//2
    td.nstates = min(nstates, n*(mol.nao-n))
    if iterative:
        if gpu and point and method == 'hf' and not tda:
            return _point_gpu_tdhf(td, xp)
        td.run(conv_tol=1e-8, lindep=1e-22 if gpu else 1e-16, max_cycle=200)
        if len(td.e) != td.nstates or not np.all(host(td.converged)):
            raise RuntimeError('TD roots did not converge')
    else:
        soc_td._dense(td, n, mol.nao-n, tda, td.nstates, xp, 1e-10, use_action=True)
    return td


def _directions(td, result, fd, field, step):
    shape = (td.mol.natm, 3)
    if fd == 'direction':
        d = np.random.default_rng(1859).normal(size=shape)
        d /= np.linalg.norm(d)
        yield 'direction', d, float((result['gradient']*d).sum()), step
    elif fd in ('axis', 'all'):
        for i in ([1] if fd == 'axis' else range(3*td.mol.natm)):
            d = np.zeros(shape)
            d.flat[i] = 1.
            yield f'{i//3}{"xyz"[i%3]}', d, float(result['gradient'].flat[i]), step
    if field:
        z = td.mol.intor('int1e_r')[2]
        yield 'field_z', z, float((host(result['density'])*z).sum()), step/10


def ground_check(gradient, direction, h, energies):
    """Use the same four fresh SCF energies, before adding excitations."""
    a, b, c, d = energies
    slopes = [(a-b)/(2*h), (c-d)/h]
    estimate = (4*slopes[1]-slopes[0])/3
    target = float((gradient*direction).sum())
    return dict(target=target, energies=energies, slopes=slopes, estimate=estimate,
                error=target-estimate)


def differences(td, result, solver, *, fd='axis', field=False, step=.001):
    """Match the displaced state by its transition density across AO metrics."""
    rows = []
    ground = None
    if fd != 'none' and result.get('cpcm', {}).get('solute_potential') == 'point':
        from electrolites.td_point_potential import scf_gradient
        ground = scf_gradient(td._scf)
    for label, d, target, h in _directions(td, result, fd, field, step):
        slopes, energies, overlap, indices = [], [], [], []
        scf_energies = []
        for dx in (h, h/2):
            for sign in (1, -1):
                if label == 'field_z':
                    other = solver(td.mol, perturbation=sign*dx*d)
                else:
                    xyz = td.mol.atom_coords() + sign*dx*d
                    other = solver(td.mol.set_geom_(xyz, unit='Bohr', inplace=False))
                if getattr(td, 'with_solvent', None) is not None:
                    a, b = td.with_solvent.surface, other.with_solvent.surface
                    if not np.array_equal(a['gslice_by_atom'], b['gslice_by_atom']):
                        raise RuntimeError('surface point count changed across the displacement')
                k, score = _match(td, result['state'], other)
                indices.append(k+1)
                overlap.append(score)
                energies.append(float(other._scf.e_tot)+float(other.e[k]))
                scf_energies.append(float(other._scf.e_tot))
            slopes.append((energies[-2]-energies[-1])/(2*dx))
        extrapolated = (4*slopes[1]-slopes[0])/3
        rows.append(dict(direction=label, target=target, step=h, slopes=slopes,
                         extrapolated=extrapolated, error=target-extrapolated, energies=energies,
                         min_overlap=min(overlap), roots=indices))
        if ground is not None and label != 'field_z':
            rows[-1]['ground'] = ground_check(ground, d, h, scf_energies)
    return rows


def same_vectors(cpu, gpu):
    """Reevaluate the CPU orbitals and both amplitudes on the GPU operators."""
    import cupy as cp
    td = gpu.copy()
    td._scf = gpu._scf.copy()
    for key in ('mo_energy', 'mo_occ', 'mo_coeff'):
        setattr(td._scf, key, cp.asarray(getattr(cpu._scf, key)))
    td._scf.e_tot = cpu._scf.e_tot
    td.e = cp.asarray(cpu.e)
    td.xy = [(cp.asarray(x), 0 if np.isscalar(y) else cp.asarray(y)) for x, y in cpu.xy]
    td.converged = cpu.converged.copy()
    return td


def _delta(a, b):
    return {k: float(np.max(abs(host(a[k])-host(b[k]))))
            for k in ('energy', 'gradient', 'density', 'grid_gradient')}


def benchmark(case, *, basis='6-31g', gpu=False, state=1, fd='axis', step=.001,
              field=False, block_size=512, **options):
    system, method, regime = case.split('-')
    if regime not in ('eq', 'opt', 'vac'):
        raise ValueError('use eq, opt or vac as the last part of the case name')
    if regime == 'vac':
        options['eps'] = None
    mol = gto.M(atom=H2S if system == 'h2s' else ATOMS[system], basis=basis,
                charge=int(system == 'liwater'), verbose=0)
    solver = partial(solve, method=method, equilibrium=regime == 'eq', **options)
    start = perf_counter()
    td = solver(mol, gpu=gpu)
    xp = array_module(td._scf.mo_coeff)
    if gpu:
        xp.cuda.get_current_stream().synchronize()
    solved = perf_counter()
    r = triplet_grad.analyze(td, state, block_size=block_size)
    if gpu:
        xp.cuda.get_current_stream().synchronize()
    elapsed = perf_counter()-solved
    result = dict(case=case, basis=basis, solve_s=solved-start, gradient_s=elapsed, **options)
    for k in ('backend', 'state', 'energy', 'excitation', 'root_residual', 'orbital_residual', 'tda'):
        result[k] = r[k]
    result.update(y_norm=float(np.linalg.norm(host(td.xy[state-1][1]))),
                  roots=host(td.e).tolist(),
                  gradient=r['gradient'].tolist(),
                  translation=float(np.max(abs(r['gradient'].sum(axis=0)))))
    if regime != 'vac':
        result['workspace_mb'] = r['workspace_mb']
        result['cpcm'] = {k: v.tolist() if isinstance(v, np.ndarray) else v
                          for k, v in r['cpcm'].items()}
    result['checks'] = differences(td, r, partial(solver, gpu=gpu), fd=fd, field=field, step=step)
    if gpu:
        # Keep the independent CPU control fixed even when inspecting
        # the native GPU Davidson solver and its convergence.
        cpu = solver(mol, iterative=False)
        result['cpu_solver'] = 'dense'
        ref = triplet_grad.analyze(cpu, state, block_size=block_size)
        result['cpu_delta'] = _delta(ref, r)
        if regime != 'vac':
            result['cpu_points'] = ref['cpcm']['points']
        if (regime == 'vac' or (ref['cpcm']['points'] == r['cpcm']['points'] and
                np.allclose(cpu.with_solvent.surface['grid_coords'],
                            host(td.with_solvent.surface['grid_coords']), atol=1e-11, rtol=0))):
            same = triplet_grad.analyze(same_vectors(cpu, td), state, block_size=block_size)
            result['same_vector_delta'] = _delta(ref, same)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--point', action='store_true')
    parser.add_argument('--fast', action='store_true', help='enable optional GPU J/K kernels')
    parser.add_argument('--tda', action='store_true')
    parser.add_argument('--iterative', action='store_true')
    parser.add_argument('--field', action='store_true')
    parser.add_argument('--fd', choices=('none', 'axis', 'all', 'direction'), default='axis')
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--state', type=int, default=1)
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--surface', choices=('ISWIG', 'SWIG'), default='ISWIG')
    opts = vars(parser.parse_args())
    patches = ()
    if opts.pop('fast'):
        if not opts['gpu']:
            parser.error('--fast requires --gpu')
        import electrolites
        extras = ('fastpcmbatch',) if opts['point'] else ()
        patches = electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk', *extras)
    for case in opts.pop('cases'):
        print(json.dumps(dict(benchmark(case, **opts), patches=patches), allow_nan=False), flush=True)
