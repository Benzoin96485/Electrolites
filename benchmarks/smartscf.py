"""End-to-end orbital solvers, exact J/K and independent PySCF controls.

   python -m benchmarks.smartscf
   python -m benchmarks.smartscf --gpu --fastjk
   python -m benchmarks.smartscf --rough
   python -m benchmarks.smartscf --start ao
   python -m benchmarks.smartscf --start mixed
   python -m benchmarks.smartscf --start mo
   python -m benchmarks.smartscf --start lean
   python -m benchmarks.smartscf --start lean2ah

See docs/M1_SMARTSCF.md and benchmarks.smartscf_orca for the ORCA controls.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.ormas import BOHR
from electrolites import smartscf, trah
from electrolites._population import host

WATER = 'O 0 0 0; H 0 .8 .6; H .1 -.75 .62'
ROUTES = ('bfgs', 'ah', 'nr', 'auto')
MOLECULES = {k: (WATER, k, int(k.startswith('U')), int(k.startswith('U')))
             for k in ('RHF', 'UHF', 'RKS', 'UKS')}
ROUGH = {'H2': ('H 0 0 0; H 0 0 2.5', 'UHF', 0, 0),
         'N2': ('N 0 0 0; N 0 0 2.2', 'UHF', 0, 0),
         'FeO': ('Fe 0 0 0; O 0 0 1.62', 'UHF', 0, 4)}


def small_reference(kind, *, fit=False, pcm=False, basis='6-31g'):
    """A small exact or fitted SCF for independent host and device controls."""
    charge = int(kind in ('UHF', 'UKS', 'ROHF', 'ROKS'))
    mol = gto.M(atom=WATER, charge=charge, spin=charge, basis=basis, verbose=0)
    if kind.endswith('KS'):
        mf = getattr(dft, kind)(mol, xc='pbe0')
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    else:
        mf = getattr(scf, kind)(mol)
    if fit:
        mf = mf.density_fit()
    if pcm:
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
    return mf


def tight(mf):
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    assert mf.converged
    return mf


def reference(spec, gpu=False):
    atom, kind, q, spin = spec
    xyz = []
    for line in atom.split(';'):
        label, *coords = line.split()
        xyz.append((label, np.array(coords, dtype=float)/BOHR))
    mol = gto.M(atom=xyz, basis='def2-svp', unit='Bohr', charge=q, spin=spin, verbose=0)
    if kind.endswith('KS'):
        mf = getattr(dft, kind)(mol, xc='pbe0')
        mf.grids.level = 4
        mf.small_rho_cutoff = 0
    else:
        mf = getattr(scf, kind)(mol)
    return mf.to_gpu() if gpu else mf


def main(gpu=False, rough=False, fastjk=False, start='diis'):
    if fastjk:
        if not gpu:
            raise ValueError('--fastjk requires --gpu')
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    if gpu:
        import cupy
        print(cupy.cuda.runtime.getDeviceProperties(0)['name'])
    for name, spec in (ROUGH if rough else MOLECULES).items():
        ref = None
        if not rough:
            ref = reference(spec).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
            if not ref.converged:
                raise RuntimeError(f'control for {name} failed')
        routes = ROUTES if start == 'diis' else ('diis', *ROUTES)
        if start == 'lean2ah':
            routes = ('ah',)
        for route in routes:
            mf = reference(spec, gpu)
            if gpu:
                cupy.cuda.get_current_stream().synchronize()
            tick = perf_counter()
            r = smartscf.kernel(mf, start=start, method=route, conv_tol_grad=1.e-8)
            if gpu:
                cupy.cuda.get_current_stream().synchronize()
            elapsed = perf_counter()-tick
            if not (r['converged'] and r['stable']):
                raise RuntimeError(f"{name}/{route} {r['status']}")
            _, g, _, _ = trah.gradient_hessian(mf)
            kinds = [row['kind'] for row in r['history'] if row['accepted']]
            item = dict(system=name, start=start, seconds=round(elapsed, 3), steps=kinds,
                        builds=r['fock_builds'], curvature=r['eigenvalues'][0],
                        norm_check=float(np.linalg.norm(host(g))))
            item.update({k: r[k] for k in ('method', 'backend', 'e_tot', 'gradient_norm', 'macro',
                                           'rejected', 'products', 'fallback', 'saddles')})
            if ref is not None:
                item['delta'] = mf.e_tot-ref.e_tot
                item['dm_max'] = float(abs(host(mf.make_rdm1())-ref.make_rdm1()).max())
                if abs(item['delta']) > 2.e-8 or item['dm_max'] > 1.e-6:
                    raise RuntimeError(item)
            print(json.dumps(item), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', choices=('diis', 'ao', 'mixed', 'mo', 'lean', 'lean2ah'), default='diis')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fastjk', action='store_true')
    parser.add_argument('--rough', action='store_true')
    main(**vars(parser.parse_args()))
