"""Local high-spin CCSD(T) probe with a growing number of active triples.

Place a neutral H5 doublet at the origin and add neutral H6 chains along
the three axes. A small transverse offset breaks fragment symmetries.
This synthetic series tests domain growth in separated fragments.
"""

import argparse
import json
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf

from benchmarks.dlpno_open_local import (CPUUDLPNO, TIGHT, _polish, _solve_with_pivots,
                                         native, signature)


def displacement(atoms, atom=0, seed=None):
    """One Cartesian coordinate or a unit vector with translation removed."""
    if seed is None:
        v = np.zeros((atoms, 3))
        v[atom, 0] = 1.
        return v
    v = np.random.default_rng(seed).normal(size=(atoms, 3))
    v -= v.mean(axis=0)
    return v/np.linalg.norm(v)


def reference(fragments, spacing, dx, fd_atom=0, fd_seed=None):
    directions = np.vstack((np.eye(3), -np.eye(3)))
    xyz = []
    for j in range(fragments+1):
        i = np.arange(5 if j == 0 else 6)
        x = 2.1*(i//2) + (1.3 if j == 0 else .80+.001*j)*(i % 2)
        coords = np.column_stack((x-x.mean(), .05*np.sin(i+.23*j), .11*np.cos(i-.13*j)))
        if j:
            coords += directions[j-1]*spacing
        xyz.extend(coords)
    mol = gto.M(atom=[('H', r) for r in xyz], spin=1, basis='sto-3g', verbose=0)
    if dx:
        coords = mol.atom_coords()
        coords += dx*displacement(mol.natm, fd_atom, fd_seed)
        mol.set_geom_(coords, unit='Bohr')
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160)
    if not mf.converged:
        mf = _polish(mf)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def energy(fragments, spacing, hops, pair_cut, dx=0., mf=None, fd_atom=0, fd_seed=None):
    if mf is None:
        mf = reference(fragments, spacing, dx, fd_atom, fd_seed)
    d = CPUUDLPNO(mf, reference='rohf', triples='t1', integral_backend='local',
                  lmo_cut=1e-5, pao_cut=1e-5, ri_pair_cut=pair_cut, somo_hops=hops,
                  ensure_minimum=True,
                  local_screening_options={}, dipole_tail_options=dict(order=6, theta=.25, leaf_width=4.),
                  verbose=0, **TIGHT)
    _solve_with_pivots(d)
    return d


def gradient(d, gpu, sources, polar):
    if gpu:
        import cupy as cp
        cp.cuda.get_current_stream().synchronize()
    with patch.dict(os.environ, DLPNO_OPEN_CCSD_SOURCES=str(int(sources)),
                    DLPNO_OPEN_CCSD_POLAR=str(int(polar))):
        t = time.perf_counter()
        gr = d.nuc_grad_method(backend='cupy' if gpu else 'numpy', ri_backend='gpu' if gpu else 'cpu')
        g = gr.kernel()
        if gpu:
            cp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter()-t
    ri = gr.profile['ri']
    result = dict(gpu=gpu, sources=sources, polar=polar, atoms=d.mol.natm, energy=d.e['tot'],
                  spatial_pairs=len(d.pl), spin_triples=len(d.sot), boys=d.localization_info,
                  gradient=g, gradient_seconds=elapsed, translation_max=np.max(abs(g.sum(0))),
                  timings=gr.profile['timings'], diagnostics=gr.diagnostics, somo=gr.profile['somo'],
                  envelopes=ri['ao_envelopes'], blocks=ri['integral_blocks'],
                  peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if gpu:
        result.update(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                      pool_bytes_after=cp.get_default_memory_pool().total_bytes())
    return result


def probe(fragments, *, spacing=10., hops=2, pair_cut=1e-4, gpu=False, compare=False,
          fd=False, fd_atom=0, fd_seed=None):
    t = time.perf_counter()
    mf = reference(fragments, spacing, 0.)
    result = dict(fragments=fragments, spacing=spacing, pair_cut=pair_cut,
                  scf_seconds=time.perf_counter()-t, slurm_job=os.environ.get('SLURM_JOB_ID'))
    for name, use_hops, sources in [('local', hops, True), ('control', None, False)]:
        if name == 'control' and not compare:
            break
        t = time.perf_counter()
        d = energy(fragments, spacing, use_hops, pair_cut, mf=mf)
        seconds = time.perf_counter()-t
        print(name, 'energy', d.mol.natm, d.e['tot'], 'pairs', len(d.pl),
              'spin triples', len(d.sot), 'seconds', seconds, flush=True)
        r = result[name] = gradient(d, gpu, sources, polar=name == 'local')
        r['energy_seconds'] = seconds
        print(name, 'gradient', r['gradient_seconds'], r['somo'], r['envelopes'],
              r['blocks'].get('derivative_elements'), r['peak_process_rss_kib'], flush=True)
        if name == 'local':
            selection = signature(d)
        else:
            result['max_gradient_change'] = np.max(abs(r['gradient']-result['local']['gradient']))
            result['energy_change'] = result['local']['energy']-r['energy']
            print('gradient change', result['max_gradient_change'], flush=True)
        del d
    if fd:
        h = 1e-4
        displaced = []
        for dx in (h, -h):
            d = energy(fragments, spacing, hops, pair_cut, dx=dx, fd_atom=fd_atom, fd_seed=fd_seed)
            labels = ('pairs', 'strong', 'PAOs', 'RI domains', 'ranks', 'triples',
                      'TNO scales', 'LMO support', 'PAO support', 'SOMOs', 'AO pairs',
                      'PAO pivots', 'tail')
            changed = [name for name, l, r in zip(labels, selection, signature(d), strict=True)
                       if l != r]
            if changed:
                raise RuntimeError(f'Discrete selections changed at {dx:+g} bohr: {changed}')
            displaced.append(d.e['tot'])
        diff = (displaced[0]-displaced[1])/(2*h)
        direction = displacement(mf.mol.natm, fd_atom, fd_seed)
        analytic = np.sum(result['local']['gradient']*direction)
        err = analytic-diff
        result.update(step_bohr=h, plus_minus=displaced, analytic=analytic,
                      finite_difference=diff, fd_error=err)
        if fd_seed is None:
            result.update(fd_atom=fd_atom % mf.mol.natm, fd_axis=0)
        else:
            result.update(fd_seed=fd_seed, direction=direction)
        print('FD error', err, flush=True)
        if not np.isfinite(err) or abs(err) > 2e-8:
            raise RuntimeError('Central difference outside tolerance')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fragments', type=int, required=True, choices=range(7))
    parser.add_argument('--spacing', type=float, default=10.)
    parser.add_argument('--hops', type=int, default=2)
    parser.add_argument('--pair-cut', type=float, default=1e-4)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--warmup', action='store_true', help='Run H5 before timing')
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--fd', action='store_true')
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument('--fd-atom', type=int, default=0, help='Zero-based atom for an x displacement')
    direction.add_argument('--fd-seed', type=int, help='Use a seeded displacement of all atoms')
    parser.add_argument('--output', type=Path)
    args = vars(parser.parse_args())
    path = args.pop('output')
    if args.pop('warmup'):
        probe(0, gpu=args['gpu'])
    result = json.dumps(probe(**args), indent=2, default=native)
    if path:
        path.write_text(result+'\n')
    else:
        print(result)


if __name__ == '__main__':
    main()
