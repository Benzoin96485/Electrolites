"""Compare compact gradient sampling against displaced Hessians, ORCA 7 and A100.

python -m benchmarks.vibrational_average --hessians
python -m benchmarks.vibrational_average --backend both
python -m benchmarks.vibrational_average --grid-control
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.vibrational_average_orca import DATA, GEOMETRY
from electrolites import anharmonic as an
from electrolites import vibrational_average as va

TEMPERATURES = [0., 298.15, 900.]


def reference(name, gpu=False, tol=1e-9):
    mol = gto.M(atom=GEOMETRY[name], basis='def2-svp', spin=int(name == 'nh2'), verbose=0)
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.direct_scf_tol = 1e-15
    mf.run(conv_tol=1e-11, conv_tol_grad=tol, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    return mf


def properties(name):
    if name == 'h2o':
        return ('shielding', 'spin_spin'), dict(
            shielding=dict(tol=1e-11), spin_spin=dict(pairs=[(1, 2)], terms=['fc'], tol=1e-11))
    return ('hfc', 'g_tensor'), dict(g_tensor=dict(conv_tol=1e-11))


def compute(name, gpu, *, step, extrapolate, tol, hessians):
    t0 = perf_counter()
    mf = reference(name, gpu, tol)
    fields, options = properties(name)
    ff, p = va.scf_surfaces(mf, ('dipole', 'efg', 'polarizability', *fields),
                            options=options, step=step, extrapolate=extrapolate)
    results = {k: va.average(ff, **s, temperature=TEMPERATURES, rotation=True)
               for k, s in p.items()}
    print(name, 'GPU' if gpu else 'CPU', 'seconds', round(perf_counter()-t0, 3))
    print('frequency cm^-1', ff['frequency'])
    print('energy and gradient curvatures', ff['curvature'], ff['gradient_curvature'])
    print('T/K', TEMPERATURES, 'corrections with centrifugal term')
    orca = json.loads(DATA.read_text())['scalar']
    labels = dict(shielding='NMR-0.05-strict', spin_spin='JCOUPLING-0.05', hfc='Atensor-0.05-strict')
    for k, r in results.items():
        y = r['correction']
        if k == 'dipole':
            print('dipole vector, e bohr', y)
        elif k == 'efg':
            print('EFG at atom 0, a.u., largest absolute component', abs(y[:, 0]).max(axis=(1, 2)))
        else:
            trace = np.trace(y, axis1=-2, axis2=-1)/3
            print(k, 'trace/3', trace)
            if k in labels:
                print('  ZPVC minus ORCA 7', trace[0]-orca[labels[k]]['correction'])
    if hessians:
        full = an.force_field(mf, step=step, extrapolate=extrapolate)
        # Each mode sign is arbitrary. phi_ijj transforms with the sign of i only.
        s = np.sign(np.einsum('iax,iax->i', ff['modes'], full['modes']))
        delta = ff['cubic_ijj']-s[:, None]*np.einsum('ijj->ij', full['cubic'])
        r = va.dipole(full, p['dipole']['equilibrium'], temperature=TEMPERATURES, rotation=True)
        print('max differences from displaced Hessians, cm^-1 and e bohr',
              abs(delta).max()*an.CM, abs(r['correction']-results['dipole']['correction']).max())
    return {k: v['correction'] for k, v in results.items()}


def grid_control(grid):
    """HF molecule with PBE. Independent energy differences along the stretch."""
    mol = gto.M(atom='H 0 0 0; F 0 0 .916', basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='pbe')
    if isinstance(grid, tuple):
        mf.grids.prune = None
        mf.grids.atom_grid = grid
        mf.small_rho_cutoff = 0.
    else:
        mf.grids.level = grid
    mf = an.relax(mf.run(conv_tol=1e-11, conv_tol_grad=1e-9), tol=2e-7)
    h = .05
    ff, p = va.scf_surfaces(mf, 'dipole', step=h, extrapolate=True)
    q = va.average(ff, **p['dipole'])
    coords = mf.mol.atom_coords()

    def energy(j):
        obj = an._displaced(mf, coords+j*h*ff['displacement'][0])
        obj.direct_scf_tol = 1e-15
        obj.kernel(dm0=mf.make_rdm1())
        if not obj.converged:
            raise RuntimeError('unconverged energy')
        return float(obj.e_tot)

    third = sum(c*(energy(i)-energy(-i)) for i, c in enumerate((-13, 8, -1), 1))/(8*h**3)
    full = an.force_field(mf, step=h, extrapolate=True)
    r = va.dipole(full, p['dipole']['equilibrium'])
    print('PBE', grid, 'phi by gradient, energy', ff['cubic_ijj'][0, 0], third,
          'dipole ZPVC z by gradient, Hessian', q['correction'][2], r['correction'][2],
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu', 'both'], default='cpu')
    parser.add_argument('--molecule', choices=GEOMETRY)
    parser.add_argument('--step', type=float, default=.05)
    parser.add_argument('--tol', type=float, default=1e-9, help='SCF gradient tolerance')
    parser.add_argument('--three-point', action='store_true')
    parser.add_argument('--hessians', action='store_true', help='additional full CPU force field')
    parser.add_argument('--grid-control', action='store_true', help='separate PBE CPU comparison')
    args = parser.parse_args()
    if args.grid_control:
        if args.backend != 'cpu':
            parser.error('the PBE grid comparison runs on the CPU')
        for grid in [3, 4, 5, 6, (75, 302), (99, 590), (140, 770)]:
            grid_control(grid)
        raise SystemExit
    if args.backend == 'gpu' and args.hessians:
        parser.error('use cpu or both for the displaced-Hessian control')
    for name in ([args.molecule] if args.molecule else GEOMETRY):
        corr = {}
        for backend in (('cpu', 'gpu') if args.backend == 'both' else (args.backend,)):
            corr[backend] = compute(name, backend == 'gpu', step=args.step,
                                    extrapolate=not args.three_point, tol=args.tol,
                                    hessians=args.hessians and backend == 'cpu')
        if args.backend == 'both':
            print('largest CPU/GPU differences over all components and temperatures')
            for key, y in corr['cpu'].items():
                print(key, abs(y-corr['gpu'][key]).max())
