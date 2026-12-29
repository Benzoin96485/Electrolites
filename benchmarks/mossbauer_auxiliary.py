"""Sensitivity of the TPSS and BP86 aqueous CP(PPP) contacts to RI-J.

Use --run-orca with the scratch directory of mossbauer_water --controls
and mossbauer_chloride --run-orca. Reuse only the converged direct
orbitals. The fitted calculations go in a new subdirectory.
Use --native DIR with the same inputs to repeat three settings in
PySCF or GPU4PySCF. With no arguments, summarize the three archives.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from benchmarks import mossbauer as base, mossbauer_water as water
from electrolites import mossbauer as mb

DATA = water.DATA.with_name('mossbauer_auxiliary.json')
CPU = DATA.with_name('mossbauer_auxiliary_cpu.json')
GPU = DATA.with_name('mossbauer_auxiliary_gpu.json')
METHODS = ('BP86', 'TPSS')
STANDARD = ('def2/J', 'SARC/J', 'AutoAux')
SELECTIVE = ('Fe', 'ligands', 'Fe-s', 'Fe-f', 'Fe-control')
AUX = STANDARD + SELECTIVE


def reference(root, site, method):
    if site == 'fe2cl4':
        return root/'chloride-controls'/f'{method}-cp'
    return root/'controls'/f'{site}.{method}.cp.water'


def iron_shells(aux):
    """Keep the same Fe primitives, releasing only s or only f contractions."""
    from pyscf.gto.basis import load

    shells = load('def2-universal-jfit', 'Fe')
    free = {'Fe-control': None, 'Fe-s': 0, 'Fe-f': 3}[aux]
    result = []
    for angular, *rows in shells:
        if angular == free:
            result.extend([angular, [exp, 1.]] for exp, _ in rows)
        else:
            result.append([angular, *rows])
    return result


def iron_auxiliary(aux):
    lines = ['NewAuxJGTO Fe']
    for angular, *rows in iron_shells(aux):
        kind = 'SPDFG'[angular]
        lines.append(f'{kind} {len(rows)}')
        lines.extend(f'  {i} {exp:.14g} {c}' for i, (exp, c) in enumerate(rows, 1))
    return '\n'.join([*lines, 'end'])


def deck(inp, aux):
    if inp.count('NoRI') != 1 or 'CPCMC(water)' not in inp or '"CP(PPP)"' not in inp:
        raise ValueError('expected the direct aqueous CP(PPP) inputs')
    if aux in SELECTIVE:
        if aux in ('Fe', 'ligands'):
            name = 'SARC/J' if aux == 'Fe' else 'def2/J'
            override = f'NewAuxJGTO Fe "{name}" end'
        else:
            override = iron_auxiliary(aux)
        aux = 'SARC/J' if aux == 'ligands' else 'def2/J'
        marker = '%basis NewGTO Fe "CP(PPP)" end end'
        if inp.count(marker) != 1:
            raise ValueError('check the primary Fe basis block')
        inp = inp.replace(marker, marker[:-4]+'\n'+override+'\nend')
    first, rest = inp.replace('SCFStability ', '').replace('NoRI', 'RI '+aux).split('\n', 1)
    return first+' Moread\n%moinp "start.gbw"\n'+rest


def path(root, site, method, aux):
    return root/'auxiliary'/f'{site}.{method}.{aux.replace("/", "-")}'


def run(root, site, method, aux):
    source = reference(root, site, method)
    dest = path(root, site, method, aux)
    inp = deck(base.extract(source)['input'], aux)
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source/'scf.gbw', dest/'start.gbw')
    (dest/'scf.inp').write_text(inp)
    for exe, name, log in [('orca', 'scf.inp', 'scf.out'),
                           ('orca_2json', 'scf.gbw', 'conversion.log')]:
        with (dest/log).open('w') as f:
            subprocess.run([Path(os.environ['ORCA_PATH']).resolve()/exe, name],
                           cwd=dest, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(dest.name, base.extract(dest)['rho0'], flush=True)


def occupied(mol, dm):
    return dm if mol.spin else dm[None]/2


def contact_blocks(mol, s, dm, other):
    """Exact change in contact from off-diagonal and diagonal subspace blocks."""
    fe, = (k for k in range(mol.natm) if mol.atom_pure_symbol(k) == 'Fe')
    v, = mol.eval_gto('GTOval_sph', mol.atom_coords()[fe:fe+1])
    cross, diagonal = 0., 0.
    for p, q in zip(occupied(mol, dm), occupied(mol, other)):
        # P = Co Co.T is the direct occupied projector in the AO metric.
        a = s @ (p @ v)
        b = v-a
        delta = q-p
        cross += 2*a @ delta @ b
        diagonal += a @ delta @ a + b @ delta @ b
    factor = 1 if mol.spin else 2
    return factor*cross, factor*diagonal


def collect(root):
    """Check identical AO bases and track the occupied subspaces per spin."""
    data = {}
    for site, method in product(base.SITES, METHODS):
        source = reference(root, site, method)
        raw = base.extract(source)
        mol, dm, _ = base._read(source, raw)
        s = mol.intor_symmetric('int1e_ovlp')
        cache = data[f'{site}.{method}'] = dict(direct=raw['rho0'])
        for aux in AUX:
            folder = path(root, site, method, aux)
            row = base.extract(folder)
            text = (folder/'scf.out').read_text()
            if (row['input'] != deck(raw['input'], aux) or row['version'] != raw['version']
                    or 'Guess MOs are being read from file: start.gbw' not in text
                    or not re.search(r'Epsilon function type\s+\.\.\.\s+COSMO', text)):
                raise ValueError(f'check inputs or initial orbitals in {folder}')
            m, d, _ = base._read(folder, row)
            # JSON coefficients of normalized primitives can differ by one ulp.
            if (not np.array_equal(mol._atm, m._atm) or not np.array_equal(mol._bas, m._bas)
                    or not np.allclose(mol._env, m._env, rtol=1.e-14, atol=1.e-15)):
                raise ValueError(f'changed basis or geometry in {folder}')
            overlap, _ = base._path(s, occupied(mol, dm), occupied(m, d))
            op = base._operators(base._model(m, row['input']), d, False)
            naux = int(re.search(r'Number of AuxJ basis functions\s+\.+\s+(\d+)', text)[1])
            cross, diag = contact_blocks(mol, s, dm, d)
            cache[aux] = dict(naux=naux, rho0=row['rho0'], shared=op['rho0'], sigma_min=overlap,
                              contact_ov=cross, contact_diag=diag,
                              delta_E=row['energy_Eh']-raw['energy_Eh'],
                              delta_V=np.max(abs(np.subtract(row['V'], raw['V']))))
    return data


def native(root, site, method, gpu=False):
    """Reconverge in PySCF's cavity with the direct ORCA density as the initial guess."""
    from pyscf import dft
    from electrolites._population import host

    source = reference(root, site, method)
    mol, dm, _ = base._read(source, base.extract(source))
    mol.max_memory = 4000
    out = {}
    seed = dm
    for mode in ('direct', 'def2/J', 'Fe-s'):
        mf = dft.KS(mol, xc=method)
        if gpu:
            mf = mf.to_gpu()
        if mode != 'direct':
            aux = mb.contact_auxbasis(mol) if mode == 'Fe-s' else 'def2-universal-jfit'
            mf = mf.density_fit(auxbasis=aux)
        mf = mb.configure_grid(mb.romelt_water(mf))
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-11, 2.e-7, 180
        mf.diis_space = 14
        mf.kernel(dm0=seed)
        if not mf.converged:
            raise RuntimeError(f'check {site} {method} {mode} SCF')
        d = host(mf.make_rdm1())
        if mode == 'direct':
            seed = d
        row, = mb.analyze(mf)
        overlap, _ = base._path(mol.intor_symmetric('int1e_ovlp'), occupied(mol, seed),
                                occupied(mol, d))
        naux = 0
        if mode != 'direct':
            naux = mf.with_df.auxmol.nao if gpu else mf.with_df.get_naoaux()
        out[mode] = dict(energy_Eh=float(mf.e_tot), cycles=mf.cycles, rho0=row['rho0'],
                         sigma_min=overlap, naux=naux)
        print(site, method, mode, out[mode], flush=True)
    return out


def deviations(data, method):
    """Densities relative to the rounded SI, in the order of the eight sites."""
    ref = mb.romelt(method).regression
    records = [data[f'{site}.{method}'] for site in base.SITES]
    si = np.array([ref.density[ref.names.index(site)] for site in base.SITES])
    return {key: np.array([r[key] if key == 'direct' else r[key]['rho0']
                           for r in records])-si for key in ('direct', *AUX)}


def local_validation(archive, method, mode):
    """Eight-site diagnostic with separate fits and matching density protocols."""
    from dataclasses import replace

    label = {'direct': 'NONE', 'def2/J': 'DF(DEF2-UNIVERSAL-JFIT)',
             'Fe-s': 'DF(DEF2-UNIVERSAL-JFIT, FE S UNCONTRACTED)'}[mode]
    ref = mb.romelt(method)
    shifts = dict(zip(ref.regression.names, ref.regression.shift))
    x = [archive[f'{k}.{method}'][mode]['rho0'] for k in base.SITES]
    y = [shifts[k] for k in base.SITES]
    fit = mb.fit(x, y, protocol=replace(ref.protocol, density_fitting=label),
                 names=base.SITES, reference=ref.reference,
                 source='Eight current aqueous calculations for leave-one-out validation')
    return fit.regression


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--run-orca', type=Path)
    modes.add_argument('--collect', type=Path)
    modes.add_argument('--native', type=Path)
    p.add_argument('--gpu', action='store_true', help='use one GPU for --native')
    p.add_argument('--site', choices=base.SITES, help='repeat --native for one compound')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.jobs < 1 or (args.gpu and (not args.native or args.jobs != 1)):
        p.error('use a positive job count and reserve --gpu for --native with one job')
    if args.site and not args.native:
        p.error('--site requires --native')
    if args.native:
        cases = list(product([args.site] if args.site else base.SITES, METHODS))
        if args.jobs == 1:
            data = {f'{s}.{m}': native(args.native, s, m, args.gpu) for s, m in cases}
        else:
            context = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
                tasks = {f'{s}.{m}': pool.submit(native, args.native, s, m) for s, m in cases}
                data = {k: task.result() for k, task in tasks.items()}
        if args.output:
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        return
    if args.run_orca:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            work = [pool.submit(run, args.run_orca, *k) for k in product(base.SITES, METHODS, AUX)]
            for f in work:
                f.result()
    root = args.run_orca or args.collect
    data = collect(root) if root else json.loads(DATA.read_text())
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for method in METHODS:
        for key, d in deviations(data, method).items():
            print(f'{method} {key:8s}  MAE {np.mean(abs(d)):.6f}   errors', d.round(5))
    for key in AUX:
        print(key, 'minimum occupied overlap', min(min(r[key]['sigma_min']) for r in data.values()),
              'maximum contact change', max(abs(r[key]['rho0']-r['direct']) for r in data.values()),
              'maximum operator error', max(abs(r[key]['rho0']-r[key]['shared']) for r in data.values()))
    if root is None:
        cpu, gpu = (json.loads(p.read_text()) for p in (CPU, GPU))
        def contacts(archive, mode):
            return np.array([archive[site][mode]['rho0'] for site in data])

        for k in ('direct', 'def2/J', 'Fe-s'):
            a, b = contacts(cpu, k), contacts(gpu, k)
            reference = np.array([r['direct'] if k == 'direct' else r[k]['rho0'] for r in data.values()])
            print(k, 'maximum CPU / GPU difference', max(abs(a-b)),
                  'CPU / ORCA', max(abs(a-reference)), 'GPU / ORCA', max(abs(b-reference)))
        for backend, trial in (('CPU', cpu), ('GPU', gpu)):
            for method in METHODS:
                direct = local_validation(trial, method, 'direct')
                for mode in ('direct', 'def2/J', 'Fe-s'):
                    r = local_validation(trial, method, mode)
                    print(backend, method, mode, 'LOO RMSE', r.loo_rmse, 'maximum LOO change',
                          max(abs(r.loo_prediction-direct.loo_prediction)))


if __name__ == '__main__':
    main()
