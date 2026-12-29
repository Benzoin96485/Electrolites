"""Aqueous 57Fe benchmark using the archived SI geometries and ORCA 7.

From the repository root run python -m benchmarks.mossbauer_water --help.
Write new ORCA files and intermediate results in scratch. See docs/M3_MOSSBAUER_WATER.md.
"""
import argparse
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import dft, scf

from benchmarks import mossbauer as base
from electrolites import mossbauer as mb


DATA = base.DATA.with_name('mossbauer_water.json')
IRON = {'cp': 'CP(PPP)', 'tz': 'TZVP'}


def deck(site, basis, vacuum, *, stable=False):
    source = site+('.stability' if stable else '.nr')
    inp = vacuum[source]['input'].replace('! B3LYP', '! CPCMC(water) B3LYP')
    if basis == 'tz':
        inp = inp.replace('%basis NewGTO Fe "CP(PPP)" end end\n', '')
    return inp


def run_orca(folder, inp):
    root = Path(os.environ['ORCA_PATH']).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'scf.inp').write_text(inp)
    for exe, name, log in [('orca', 'scf.inp', 'scf.out'),
                           ('orca_2json', 'scf.gbw', 'conversion.log')]:
        with (folder/log).open('w') as f:
            subprocess.run([root/exe, name], cwd=folder, stdout=f, stderr=subprocess.STDOUT,
                           check=True)


def collect(folder, inp):
    row = base.collect(folder)
    out = (folder/'scf.out').read_text()
    if (row.pop('input') != inp
            or not re.search(r'Epsilon function type\s+\.\.\.\s+COSMO', out)
            or not re.search(r'Solvent:\s+\.\.\.\s+WATER', out)):
        raise ValueError(f'check the aqueous ORCA inputs in {folder}')
    row['eps'] = float(re.search(r'Epsilon\s+\.\.\.\s+(\S+)', out)[1])
    row['points'] = int(re.search(r'Cavity surface points\s+\.\.\.\s+(\d+)', out)[1])
    return row


def guess(site, inp):
    """Start from the same independent gas-phase coarse density for both bases."""
    cp = base.molecule(inp, mb.romelt_basis())
    project = site in ('fe2cl4', 'fe2cn6', 'fe2f6', 'fe3cl4', 'feco5')
    return cp, base._guess(inp, cp, project)


def independent(site, basis, inp, initial, gpu=False, method='B3LYP5'):
    """Reoptimize in COSMO without ORCA basis data, densities or orbitals."""
    cp, dm = initial
    if basis == 'tz':
        mol = base.molecule(inp, mb.romelt_basis(fe_basis=IRON[basis]))
        dm = scf.addons.project_dm_nr2nr(cp, dm, mol)
    else:
        mol = cp
    mf = dft.KS(mol, xc=method)
    if gpu:
        mf = mf.to_gpu()
    mf = mb.configure_grid(mb.romelt_water(mf))
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-10, 1.e-6, 100
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'failed aqueous {site} {basis} SCF')
    p, = mb.analyze(mf, geometry='TPSS', calibration=mb.romelt(method, fe_basis=IRON[basis]),
                    extrapolate='allow')
    return dict(energy_Eh=float(mf.e_tot), rho0=p['rho0'], V=p['V'].tolist(),
                dEQ_mm_s=p['dEQ_mm_s'], protocol=vars(p['protocol']))


def chloride_paths(root, basis):
    """Test the two solvated chloride branches on one common grid by energy differences."""
    key = 'fe2cl4.'+basis
    records, dms = [], []
    for name in ('orca', 'stable'):
        folder = root/name/key
        row = base.extract(folder)
        mol, dm, _ = base._read(folder, row)
        mf = mb.configure_grid(mb.romelt_water(dft.UKS(mol, xc='B3LYP5')))
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-10, 1.e-6, 100
        mf.diis_space = 14
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError(f'failed solvated chloride reoptimization in {folder}')
        records.append(base._root_properties(mf))
        dms.append(mf.make_rdm1())
    sigma, path = base._path(mf.get_ovlp(), *dms)
    profile = []
    for t in (-.05, 0., .05, .5, .95, 1., 1.05):
        dm = path(t)
        # Rebuild the reaction field for each trial density.
        v = mf.get_veff(dm=dm)
        profile.append([t, mf.energy_tot(dm=dm, vhf=v), mb.analyze(mf, dm=dm)[0]['dEQ_mm_s']])
    return dict(optimized=records, sigma_min=sigma, path=profile)


CONTROL_METHODS = ('BP86', 'TPSS', 'TPSSh')


def control_deck(site, method, basis, medium, vacuum):
    """Keep spin, geometry, basis, integrals and grid fixed for each paired comparison."""
    inp = deck(site, basis, vacuum).replace('B3LYP', method)
    return inp if medium == 'water' else inp.replace('CPCMC(water) ', '')


def orca_inputs(root, sites, controls):
    vacuum = json.loads(base.DATA.read_text())
    for site, b in product(sites, IRON):
        key = site+'.'+b
        if controls:
            for method, medium in product(CONTROL_METHODS, ('gas', 'water')):
                yield (root/'controls'/f'{site}.{method}.{b}.{medium}',
                       control_deck(site, method, b, medium, vacuum))
            continue
        yield root/'orca'/key, deck(site, b, vacuum)
        if b == 'tz':
            yield root/'dry'/key, control_deck(site, 'B3LYP', b, 'gas', vacuum)
        if site in ('fe2cl4', 'fe2f6'):
            yield root/'stable'/key, deck(site, b, vacuum, stable=True)


def basis_effect(folder, inp):
    """Change only Fe's radial functions on the same AO density matrix."""
    mol, dm, _ = base._read(folder, {'input': inp})
    if mb.basis_labels(mol, [0]) != ('TZVP', 'TZVP'):
        raise ValueError('check the imported TZVP basis')
    full = dict(mol._basis)
    full['Fe'] = base.gto.basis.load('tzv', 'Fe')+[[1, [.134915, 1.]]]
    other = base.molecule(inp, full)
    spin_sum = dm.sum(axis=0) if dm.ndim == 3 else dm

    def at_fe(m):
        ao = m.eval_gto('GTOval_sph', m.atom_coords()[:1])
        return (ao @ spin_sum @ ao.T).item()
    return at_fe(other)-at_fe(mol)


def read_orca(root, sites):
    records = {}
    for folder, inp in orca_inputs(root, sites, False):
        key, section = folder.name, folder.parent.name
        if section == 'orca':
            row = records[key] = collect(folder, inp)
            if key.endswith('.tz'):
                row['fixed_dm_basis_change'] = basis_effect(folder, inp)
        elif section == 'stable':
            records[key]['stable'] = collect(folder, inp)
        else:
            row = base.collect(folder)
            if row.pop('input') != inp:
                raise ValueError(f'check {folder} vacuum input')
            records[key]['gas'] = row
    return records


def read_controls(root, sites):
    records = {}
    for folder, inp in orca_inputs(root, sites, True):
        a = base.extract(folder)
        out = (folder/'scf.out').read_text()
        wet = folder.name.endswith('.water')
        cosmo = re.search(r'Epsilon function type\s+\.\.\.\s+COSMO', out)
        if (a['input'] != inp or a['version'] != '7.0.0' or bool(cosmo) != wet
                or (wet and not re.search(r'Epsilon\s+\.\.\.\s+80\.1510*\b', out))):
            raise ValueError(f'check ORCA 7 input, version and environment in {folder}')
        records[folder.name] = {k: a[k] for k in ('energy_Eh', 'rho0', 'dEQ_MHz', 's2') if k in a}
    return records


def combine(orca, cpu, gpu, paths):
    """Join freshly generated output and check the independent SCF protocols."""
    expect = {s+'.'+b for s, b in product(base.SITES, IRON)}
    cases = orca['cases']
    if any(set(d) != expect for d in (cases, cpu, gpu)) or set(paths) != set(IRON):
        raise ValueError('expected the complete set of sites and bases')
    if len(orca['controls']) != len(expect)*len(CONTROL_METHODS)*2:
        raise ValueError('missing paired controls')
    for key, row in cases.items():
        p = mb.romelt(fe_basis=IRON[key.split('.')[-1]]).protocol
        for name, data in [('cpu', cpu), ('gpu', gpu)]:
            if mb.Protocol(**data[key]['protocol']) != p:
                raise ValueError(f'check {name} {key} SCF protocol')
            row[name] = data[key]
    return {**orca, 'paths': paths}


def density_errors(data, method, basis):
    """Paired deviations from nonrelativistic TPSS-geometry SI densities."""
    ref = mb.romelt(method, fe_basis=IRON[basis]).regression
    table = dict(zip(ref.names, ref.density))
    vacuum = json.loads(base.DATA.read_text())
    rows = {}
    for site in base.SITES:
        if site not in table:
            continue
        key = f'{site}.{basis}'
        if method == 'B3LYP5':
            wet = data['cases'][key]
            dry = vacuum[site+'.nr'] if basis == 'cp' else wet['gas']
        else:
            prefix = f'{site}.{method}.{basis}.'
            dry, wet = [data['controls'][prefix+m] for m in ('gas', 'water')]
        rows[site] = [dry['rho0']-table[site], wet['rho0']-table[site]]
    return rows


def report(data):
    print('Protocol       N  MAE(vacuum)   MAE(water)  closer in water (bohr^-3)')
    for method, basis in product(('B3LYP5', *CONTROL_METHODS), IRON):
        pairs = np.abs(list(density_errors(data, method, basis).values()))
        print(f'{method:8} {basis:3} {len(pairs):3} {pairs[:, 0].mean():12.6f} '
              f'{pairs[:, 1].mean():12.6f} {np.sum(pairs[:, 0]>pairs[:, 1]):6}')
    cases = data['cases']
    for backend in ('shared', 'cpu', 'gpu'):
        for observable in ('rho0', 'V'):
            diff, name = max((np.max(abs(np.asarray(v[backend][observable])-v[observable])), k)
                             for k, v in cases.items())
            print(f'largest {backend:6} {observable:4} difference {diff:.6g} for {name}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--run-orca', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--chloride-paths', type=Path)
    group.add_argument('--scf', choices=['cpu', 'gpu'])
    group.add_argument('--combine', nargs=4, type=Path, metavar=('ORCA', 'CPU', 'GPU', 'PATHS'))
    p.add_argument('--sites', nargs='+', choices=base.SITES, default=base.SITES)
    p.add_argument('--controls', action='store_true', help='include BP86, TPSS and TPSSh (with --scf, only those methods)')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.run_orca:
        for controls in range(1+args.controls):
            for folder, inp in orca_inputs(args.run_orca, args.sites, controls):
                run_orca(folder, inp)
        return
    if args.collect:
        result = {'cases': read_orca(args.collect, args.sites)}
        if args.controls:
            result['controls'] = read_controls(args.collect, args.sites)
    elif args.combine:
        result = combine(*(json.loads(f.read_text()) for f in args.combine))
    elif args.chloride_paths:
        result = {b: chloride_paths(args.chloride_paths, b) for b in IRON}
    elif args.scf:
        vacuum, result = json.loads(base.DATA.read_text()), {}
        for site in args.sites:
            initial = guess(site, deck(site, 'cp', vacuum))
            methods = CONTROL_METHODS if args.controls else ('B3LYP5',)
            for b, method in product(IRON, methods):
                key = f'{site}.{method}.{b}.water' if args.controls else site+'.'+b
                result[key] = independent(site, b, deck(site, b, vacuum), initial,
                                          args.scf == 'gpu', method)
    else:
        report(json.loads(DATA.read_text()))
        return
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n')
    else:
        print(text)


if __name__ == '__main__':
    main()
