"""Test aqueous [FeCl4]2- root selection by three independent routes.

For a full reconstruction, first create the ORCA files for the original
B3LYP5 benchmark with benchmarks.mossbauer_water --run-orca DIR. Use that
directory for --run-orca, --paths and --seeds here. The --trah jobs require no ORCA
files. See docs/M3_MOSSBAUER_WATER.md for commands and interpretation.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from pyscf import dft, scf

from benchmarks import mossbauer_water as water
from electrolites import mossbauer as mb, trah


DATA = water.DATA.with_name('mossbauer_chloride.json')
METHODS = ('B3LYP5', *water.CONTROL_METHODS)
CASES = list(product(METHODS, water.IRON))


def orca_inputs(root):
    vacuum = json.loads(water.base.DATA.read_text())
    for m, b in CASES:
        if m != 'B3LYP5':
            deck = water.deck('fe2cl4', b, vacuum, stable=True).replace('B3LYP', m)
            yield root/'chloride-controls'/f'{m}-{b}', deck


def collect(root):
    records = {}
    for folder, inp in orca_inputs(root):
        r = water.collect(folder, inp)
        if not r['stability_min']:
            raise ValueError(f'no stability information in {folder}')
        records[folder.name] = r
    return records


def _site(mf):
    a, = mb.analyze(mf)
    return dict(energy_Eh=float(mf.e_tot), rho0=a['rho0'], dEQ_mm_s=a['dEQ_mm_s'],
                V=a['V'].tolist())


def stabilize(mf):
    """Leave an internal saddle if present, changing the supplied SCF object in place."""
    start = _site(mf)
    result = trah.kernel(mf, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, conv_tol=1.e-10,
                         conv_tol_grad=1.e-6, max_macro=50, max_micro=100)
    if not (result['converged'] and result['stable']):
        raise RuntimeError('the chloride solution is not confirmed stable')
    stats = {k: result[k] for k in ('macro', 'products', 'saddles', 'eigenvalues', 'residuals',
                                    'stable', 'status', 'gradient_norm')}
    return dict(stats, before=start, after=_site(mf))


def independent(backend):
    vacuum = json.loads(water.base.DATA.read_text())
    initial = water.guess('fe2cl4', water.deck('fe2cl4', 'cp', vacuum))
    results = {}
    for m, b in CASES:
        mf = water.converge('fe2cl4', b, water.deck('fe2cl4', b, vacuum), initial,
                            backend == 'gpu', m)
        results[f'{m}-{b}'] = stabilize(mf)
    return results


def initial(root, basis, sign, amplitude=1.):
    """Seed one branch at the measured displacement from mirror symmetry.

    Amplitudes 0, 1 and -1 denote the symmetric, SI and reflected SI
    structures. Use ORCA B3LYP5 orbitals only to choose the branch.
    """
    if sign not in (-1, 1):
        raise ValueError('select sign -1 or 1')
    key = 'fe2cl4.'+basis
    dms = []
    for name in ('orca', 'stable'):
        folder = root/name/key
        row = water.base.extract(folder)
        seed, dm, _ = water.base._read(folder, row)
        dms.append(dm)
    _, path = water.base._path(seed.intor_symmetric('int1e_ovlp'), *dms)
    mol = water.base.molecule(row['input'], mb.romelt_basis(fe_basis=water.IRON[basis]))
    # Fe, Cl1 and Cl2 lie close to z = 0. Cl3 and Cl4 nearly exchange.
    xyz = mol.atom_coords()
    center = (xyz + xyz[[0, 1, 2, 4, 3]]*[1., 1., -1.])/2
    direction = xyz-center
    if amplitude != 1.:
        mol.set_geom_(center+amplitude*direction, unit='Bohr')
    dm = scf.addons.project_dm_nr2nr(seed, path(sign), mol)
    return mol, dm, direction


def branch(root, basis, method, sign, symmetric=False, gpu=False):
    """Reoptimize a native basis SCF with one of the two initial densities."""
    mol, dm, _ = initial(root, basis, sign, 0. if symmetric else 1.)
    mf = dft.UKS(mol, xc=method)
    if gpu:
        mf = mf.to_gpu()
    mf = mb.configure_grid(mb.romelt_water(mf))
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-7
    mf.diis_space = 14
    mf.max_cycle = 100
    if gpu:
        # The smallest Gram eigenvalues approach GPU4PySCF's absolute
        # DIIS cutoff. A common error-vector scale preserves the constrained
        # minimizer in exact arithmetic. Keep the SCF convergence tests.
        class TightDIIS(mf.DIIS):
            def push_err_vec(self, xerr):
                super().push_err_vec(1.e5*xerr)

        mf.DIIS = TightDIIS
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'chloride branch did not converge ({basis}, seed {sign})')
    return _site(mf)


def branches(root, backend):
    """Compare both seeds at the SI geometry and its mirror-symmetrized version."""
    use_gpu = backend == 'gpu'
    return {f'{m}-{b}': {
        geom: [branch(root, b, m, sign, geom == 'symmetric', use_gpu) for sign in (-1, 1)]
        for geom in ('original', 'symmetric')}
        for m, b in CASES if not use_gpu or m == 'B3LYP5'}


def nearest(pair, record):
    """Index of the closest EFG in the molecular frame and its maximum component error."""
    delta = np.array([a['V'] for a in pair])-record['V']
    i = int(np.argmin(np.linalg.norm(delta, axis=(1, 2))))
    return i, float(abs(delta[i]).max())


def mirror_gap(pair):
    """Difference in energy (microhartree) and departure from reflected EFGs (a.u.)."""
    a, b = pair
    mirror = np.diag([1., 1., -1.])
    return (1.e6*(b['energy_Eh']-a['energy_Eh']),
            float(abs(mirror @ a['V'] @ mirror-b['V']).max()))


def oriented(pair):
    """Lower-velocity intensity for a zero-field doublet and a tilted unpolarized beam."""
    n = np.array([1., 0., 1.])/np.sqrt(2.)
    return [float(mb.lines(r['V'], direction=n)['strength'][0]) for r in pair]


def combine(orca, paths, cpu, gpu, cpu_branches, gpu_branches, *, archive=water.DATA):
    base = json.loads(archive.read_text())
    all_keys = {f'{m}-{b}' for m, b in CASES}
    extra = {k for k in all_keys if not k.startswith('B3LYP5')}
    if any(set(a) != extra for a in (orca, paths)) or any(set(a) != all_keys for a in (cpu, gpu)):
        raise ValueError('incomplete chloride set')
    if set(cpu_branches) != all_keys or set(gpu_branches) != all_keys - extra:
        raise ValueError('incomplete chloride mirror set')
    data = {}
    for m, b in CASES:
        k = f'{m}-{b}'
        if m == 'B3LYP5':
            ref = base['cases']['fe2cl4.'+b]
            stable = ref['stable']
            path = base['paths'][b]
        else:
            ref = base['controls'][f'fe2cl4.{m}.{b}.water']
            stable, path = orca[k], paths[k]
        # The reference pair may be on different electronic states.  A
        # functional/basis swap changes total energies on a much larger scale.
        if not abs(stable['energy_Eh']-ref['energy_Eh']) < .001:
            raise ValueError(f'check ORCA stability input in {k}')
        if not abs(path['optimized'][0]['energy_Eh']-ref['cpu']['energy_Eh']) < .001:
            raise ValueError(f'check occupied-space path in {k}')
        for name, rows in (('cpu', cpu), ('gpu', gpu)):
            if not rows[k]['stable'] or rows[k]['status'] != 'converged':
                raise ValueError(f'unresolved {name} stability in {k}')
            before = rows[k]['before']
            if not (abs(before['rho0']-ref[name]['rho0']) <= .0001 and
                    abs(before['dEQ_mm_s']-ref[name]['dEQ_mm_s']) <= .001):
                raise ValueError(f'check {name} starting state in {k}')
        paired = {'cpu': cpu_branches[k]}
        if k in gpu_branches:
            paired['gpu'] = gpu_branches[k]
        for name, records in paired.items():
            if (set(records) != {'original', 'symmetric'} or
                    any(len(pair) != 2 for pair in records.values())):
                raise ValueError(f'missing {name} mirror pair in {k}')
            for pair in records.values():
                if any(not abs(site['energy_Eh']-cpu[k]['after']['energy_Eh']) < .001
                       for site in pair):
                    raise ValueError(f'check {name} mirror input in {k}')
        data[k] = dict(orca=stable, path=path, cpu=cpu[k], gpu=gpu[k], branches=paired)
    return data


def report(data):
    print('ΔE in microhartree, ΔQ in mm/s and contact differences in bohr^-3')
    for name, row in data.items():
        ref = row['orca']
        print(name, 'ORCA curvatures', ref['stability_min'])
        for backend in ('cpu', 'gpu'):
            r = row[backend]
            a, b = r['before'], r['after']
            print(backend, 'TRAH', r['saddles'], r['status'],
                  'ΔE', (b['energy_Eh']-a['energy_Eh'])*1.e6, 'ΔQ', a['dEQ_mm_s'], b['dEQ_mm_s'],
                  'ρ after − ORCA stable', b['rho0']-ref['rho0'])
            i, diff = nearest(row['branches']['cpu']['original'], b)
            print('  closest CPU seed', (-1, 1)[i], 'max |ΔV|', diff)
        for geom, pair in row['branches']['cpu'].items():
            print(geom, 'ΔE and |ΔV| after reflection', *mirror_gap(pair))
            if geom == 'original':
                print('low-velocity fractions', *oriented(pair))
            if 'gpu' in row['branches']:
                gpu = row['branches']['gpu'][geom]
                for label in ('energy_Eh', 'rho0', 'V', 'dEQ_mm_s'):
                    error = max(np.max(abs(np.subtract(u[label], v[label])))
                                for u, v in zip(pair, gpu))
                    print('  same seed max CPU/GPU', label, error)
        e = np.array(row['path']['path'])[:, 1]
        print('endpoint perturbations', 1.e6*(e[[0, 2, 4, 6]]-e[[1, 1, 5, 5]]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--run-orca', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--paths', type=Path)
    group.add_argument('--trah', choices=['cpu', 'gpu'])
    group.add_argument('--branches', choices=['cpu', 'gpu'])
    group.add_argument('--combine', nargs=6, type=Path,
                       metavar=('ORCA', 'PATHS', 'CPU', 'GPU', 'BRANCH_CPU', 'BRANCH_GPU'))
    p.add_argument('--seeds', type=Path, help='original B3LYP5 ORCA directory for --branches')
    p.add_argument('--water', type=Path, help='custom mossbauer_water archive for --combine')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if bool(args.seeds) != bool(args.branches):
        p.error('supply --branches and --seeds together')
    if args.water and not args.combine:
        p.error('--water requires --combine')
    if args.run_orca:
        for folder, inp in orca_inputs(args.run_orca):
            water.run_orca(folder, inp)
    if args.run_orca or args.collect:
        data = collect(args.run_orca or args.collect)
    elif args.paths:
        data = {f'{m}-{b}': water.chloride_paths(args.paths, b, m)
                for m, b in CASES if m != 'B3LYP5'}
    elif args.trah:
        data = independent(args.trah)
    elif args.branches:
        data = branches(args.seeds, args.branches)
    elif args.combine:
        data = combine(*(json.loads(f.read_text()) for f in args.combine),
                       archive=args.water or water.DATA)
    else:
        data = json.loads(DATA.read_text())
        report(data)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    elif args.run_orca or args.collect or args.paths or args.trah or args.branches or args.combine:
        print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
