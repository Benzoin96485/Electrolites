"""Independent molecular controls for the heavy-atom Hirshfeld profiles.

Generate ORCA 7 single points in fresh scratch, replay the partition on
their exported orbitals, or use independently converged PySCF densities.
See docs/M3_HIRSHFELD_HEAVY.md.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks.cas_xray import orbitals
from benchmarks.population_analysis import converge
from electrolites import stockholder

DATA = Path(__file__).with_name('data') / 'hirshfeld_heavy_orca7.json'
# Charge, multiplicity, coordinates (bohr). These densities are held out
# from the radial probes. There is no molecular parameter fit.
CASES = {
    'rbcl': (0, 1, 'Rb 0 0 0; Cl 0 0 5.25'),
    'srf': (0, 2, 'Sr 0 0 0; F 0 0 3.93'),
    'agoh': (0, 1, 'Ag 0 0 0; O 0 0 3.70; H 0 1.80 3.98'),
    'cdh2': (0, 1, 'H 0 0 -3.20; Cd 0 0 0; H 0 0 3.2'),
    'hi': (0, 1, 'H 0 0 3.04; I 0 0 0'),
    'i2m': (-1, 2, 'I 0 0 0; I 0 0 6.1'),
    'xef2': (0, 1, 'F 0 0 -3.75; Xe 0 0 0; F 0 0 3.75'),
    'csi': (0, 1, 'Cs 0 0 0; I 0 0 6.25'),
    'baf': (0, 2, 'Ba 0 0 0; F 0 0 4.10'),
    'lao': (0, 2, 'La 0 0 0; O 0 0 3.46'),
    'hfo': (0, 1, 'Hf 0 0 0; O 0 0 3.25'),
    'auh': (0, 1, 'Au 0 0 0; H 0 0 2.90'),
    'hgcl2': (0, 1, 'Cl 0 0 -4.25; Hg 0 0 0; Cl 0 0 4.25'),
    'pbop': (1, 2, 'Pb 0 0 0; O 0 0 3.66'),
    'pbop-stab': (1, 2, 'Pb 0 0 0; O 0 0 3.66'),
    'bih3': (0, 1, 'Bi 0 0 0; H 3.4 0 0; H 0 3.4 0; H 0 0 3.4'),
    'ath': (0, 1, 'At 0 0 0; H 0 0 3.20'),
    'rnhp': (1, 1, 'Rn 0 0 0; H 0 0 3.22'),
    'hi-ae': (0, 1, 'H 0 0 3.04; I 0 0 0'),
    'rbh-ae': (0, 1, 'Rb 0 0 0; H 0 0 4.47'),
    'auh-ae': (0, 1, 'Au 0 0 0; H 0 0 2.90'),
}
CASES.update({k+'-tight': CASES[k] for k in ('srf', 'baf', 'lao')})

# Additional all-electron symmetry controls for benchmarks.mbis_ecp.
SYSTEMS = {**CASES, 'n2': (0, 1, 'N 0 0 0; N 0 0 2.08'),
           'cl2': (0, 1, 'Cl 0 0 0; Cl 0 0 3.76')}


def molecule(name):
    q, mult, xyz = SYSTEMS[name]
    ae = name.endswith('-ae')
    basis = 'dzp-dkh' if ae else 'def2-svp'
    ecp = {} if ae else {a.split()[0]: basis for a in xyz.split(';')
                         if gto.charge(a.split()[0]) > 36}
    return gto.M(atom=xyz, charge=q, spin=mult-1, unit='Bohr', basis=basis,
                 ecp=ecp, verbose=0)


def deck(name, accuracy=7.5):
    mol = molecule(name)
    q, mult, xyz = SYSTEMS[name]
    method = 'UHF' if mol.spin else 'RHF'
    lines = [f'! {method} def2-SVP NoRI NoCOSX VeryTightSCF Hirshfeld NoAutoStart NoSym Bohrs',
             f'%method AngularGrid 7 IntAcc {accuracy} end',
             '%scf MaxIter 250 Thresh 1e-14 TCut 1e-15 end']
    if name == 'pbop-stab':
        lines[0] += ' Stab'
    if name.endswith('-tight'):
        lines[0] = lines[0].replace('VeryTightSCF', 'VeryTightSCF NoSOSCF NoTRAH')
        lines[2] = lines[2].replace('MaxIter 250', 'MaxIter 350 ConvCheckMode 0 TolE 1e-13 '
                                    'TolErr 1e-10 TolMaxP 1e-10 TolRMSP 1e-11 TolG 1e-10 TolX 1e-10')
    # The ORCA def2-SVP preset adds an f shell to Ba. Specify the actual
    # PySCF basis to compare the same 37-dimensional orbital space.
    if name.endswith('-ae') or name.removesuffix('-tight') == 'baf':
        lines.append('%basis')
        for sym in sorted(mol._basis, key=gto.charge, reverse=True):
            basis = mol._basis[sym]
            if name.removesuffix('-tight') == 'baf' and sym != 'Ba':
                continue
            lines.append(f'NewGTO {sym}')
            for shell in basis:
                table = np.array(shell[1:])
                for k in range(1, table.shape[1]):
                    rows = table[table[:, k] != 0]
                    lines.append(f' {"SPDFG"[shell[0]]} {len(rows)}')
                    lines.extend(f'  {i+1} {x[0]:.16g} {x[k]:.16g}' for i, x in enumerate(rows))
            lines.append('end')
            if gto.charge(sym) > 36 and name.endswith('-ae'):
                lines.append(f'DelECP {sym}')
        lines.append('end')
    return '\n'.join([*lines, f'* xyz {q} {mult}', *xyz.split('; '), '*', ''])


def run(folder, exe, name, accuracy=7.5, *, inp=None):
    path = folder/name
    path.mkdir(parents=True, exist_ok=True)
    if inp is None:
        inp = deck(name, accuracy)
    fn = path/'calc.inp'
    if fn.exists() and fn.read_text() != inp:
        raise ValueError(f'input mismatch for {name}, use a fresh folder')
    fn.write_text(inp)
    if not (path/'calc.out').is_file() or 'ORCA TERMINATED NORMALLY' not in (path/'calc.out').read_text():
        with (path/'calc.out').open('w') as out:
            subprocess.run([exe, 'calc.inp'], stdout=out, stderr=subprocess.STDOUT, cwd=path, check=True)
    text = (path/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'incomplete ORCA 7.0.0 job in {path}')
    with (path/'json.out').open('w') as out:
        subprocess.run([exe.with_name('orca_2json'), 'calc.gbw'], stdout=out, stderr=subprocess.STDOUT,
                       cwd=path, check=True)
    print(f'finished {name}', flush=True)


def read(folder, name):
    path = folder/name
    text = (path/'calc.out').read_text()
    if ('ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text
            or 'SCF CONVERGED AFTER' not in text or 'SCF NOT CONVERGED' in text):
        raise ValueError(f'incomplete single point in {path}')
    prop = (path/'calc.property.txt').read_text()
    block = prop.rsplit('$SCF_Hirshfeld_Population_Analysis', 1)[1].split('$End')[0]
    mol = molecule(name)

    def array(block, key, n):
        lines = block.split('&'+key+' ')[1].splitlines()[3:3+n]
        if len(lines) != n or [int(x.split()[0]) for x in lines] != list(range(n)):
            raise ValueError(f'invalid {key} in {name}')
        return [float(x.split()[1]) for x in lines]

    charge = array(block, 'AtomicCharges', mol.natm)
    spin = array(block, 'AtomicSpin', mol.natm)
    energy = array(prop.rsplit('$SCF_Energy', 1)[1], 'totalEnergy', 1)[0]
    return dict(energy=energy, charges=charge, spin=spin,
                electron_error=mol.charge-sum(charge), spin_error=sum(spin)-mol.spin)


def same_density(folder, name):
    """Import occupied ORCA MOs before the grid comparisons."""
    mol = molecule(name)
    with (folder/name/'calc.json').open() as fp:
        data = json.load(fp)['Molecule']['MolecularOrbitals']
    n = mol.nao
    if len(data['MOs']) != (2 if mol.spin else 1)*n:
        raise ValueError(f'different basis dimensions in {name}')
    dms = []
    for j in range(0, len(data['MOs']), n):
        mo = data['MOs'][j:j+n]
        block = dict(OrbitalLabels=data['OrbitalLabels'][:n], MOs=mo)
        c = orbitals(mol, dict(Molecule=dict(MolecularOrbitals=block)))
        occ = np.array([x['Occupancy'] for x in mo])
        dms.append((c*occ) @ c.T)
    return np.array(dms) if mol.spin else dms[0]


def compare(name, ref, level, *, fixed=None, gpu=False):
    mol = molecule(name)
    if fixed is None:
        if name.endswith('-tight'):
            mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, direct_scf=False,
                                  max_cycle=160, diis_space=14)
            if not mf.converged:
                raise RuntimeError(f'tight SCF failed for {name}')
        else:
            mf = converge(mol)
        dm = mf.make_rdm1()
    else:
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        dm = same_density(fixed, name)
    if gpu:
        import cupy
        dm = cupy.asarray(dm)
    x = stockholder.hirshfeld(mf, dm=dm, level=level, moments=False, proatoms='orca7',
                              tail_bounds=True)
    return dict(name=name, level=level, backend=x['backend'], density='ORCA' if fixed else 'PySCF',
                charges=x['charges'].tolist(), spin=x['spin'].tolist(),
                charge_bounds=x['charge_bounds'].tolist(), spin_bounds=x['spin_bounds'].tolist(),
                energy_error=None if fixed else float(mf.e_tot)-ref['energy'],
                charge_error=float(np.abs(x['charges']-ref['charges']).max()),
                spin_error=float(np.abs(x['spin']-ref['spin']).max()),
                count_error=float(x['electron_error']), total_spin_error=float(x['spin_error']),
                ref_count_error=ref['electron_error'], ref_spin_error=ref['spin_error'])


def grids():
    for name in ('srf', 'baf', 'lao'):
        yield from ((name, a) for a in (4.5, 6., 9.5, 12.))
    for name in ('hgcl2', 'auh-ae', 'auh', 'csi', 'xef2', 'hfo', 'hi-ae'):
        yield from ((name, a) for a in (5., 9., 12.))


def collect(folder, exe=None, workers=1):
    """Verify inputs and the AO metric before recording any final numbers."""
    tasks = [(folder, k, 7.5) for k in CASES]
    tasks += [(folder/'acc'/str(a), name, a) for name, a in grids()]

    def one(task):
        path, key, a = task
        if exe:
            run(path, exe, key, a)
        if (path/key/'calc.inp').read_text() != deck(key, a):
            raise ValueError(f'input mismatch at {path}/{key}')
        ref = read(path, key)
        dm = same_density(path, key)
        mol = molecule(key)
        n = np.einsum('...ij,ij->...', dm, mol.intor_symmetric('int1e_ovlp'))
        np.testing.assert_allclose(n, mol.nelec if mol.spin else mol.nelectron, atol=2e-6, rtol=0)
        return ref

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, tasks))
    cases = dict(zip(CASES, rows))
    checks = {}
    for (name, a), row in zip(grids(), rows[len(cases):]):
        checks.setdefault(name, {})[str(a)] = row
    return dict(version='ORCA 7.0.0', units='hartree and electrons', cases=cases, grid=checks)


def stability(folder):
    """Reoptimize the exported PbO+ state and follow a negative-curvature direction."""
    from pyscf.scf import stability

    mol = molecule('pbop')
    dm = same_density(folder, 'pbop')
    mf = scf.UHF(mol).set(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=180)
    states = []
    for iteration in range(2):
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError('PbO+ failed to converge')
        c, _, stable, _ = stability.uhf_stability(mf, external=False, return_status=True)
        h = stockholder.hirshfeld(mf, level=6, moments=False)
        states.append(dict(energy=mf.e_tot, stable=bool(stable), s2=mf.spin_square()[0],
                           charges=h['charges'].tolist(), spin=h['spin'].tolist()))
        if stable:
            break
        dm = mf.make_rdm1(c, mf.mo_occ)
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--collect', type=Path, help='folder with completed inputs, logs and MO exports')
    parser.add_argument('--orca', type=Path, help='also run missing jobs and export MOs when collecting')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--fixed', type=Path, help='reuse exported MOs from this folder')
    parser.add_argument('--grid', action='store_true', help='compare the extra integration grids')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    args = parser.parse_args()
    if args.collect:
        output = collect(args.collect, args.orca.resolve() if args.orca else None, args.workers)
        args.data.write_text(json.dumps(output, indent=1, allow_nan=False)+'\n')
        return
    if args.orca:
        parser.error('--orca requires --collect')
    if set(args.cases)-CASES.keys():
        parser.error('select cases from '+', '.join(CASES))
    data = json.loads(args.data.read_text())
    for name in args.cases or CASES:
        row = compare(name, data['cases'][name], args.level, fixed=args.fixed, gpu=args.gpu)
        print(json.dumps(row, allow_nan=False), flush=True)
        if args.fixed and name == 'pbop':
            print('PbO+ internal stability', json.dumps(stability(args.fixed), allow_nan=False))
        if args.grid:
            for label, ref in data['grid'].get(name, {}).items():
                fixed = args.fixed/'acc'/label if args.fixed else None
                row = compare(name, ref, args.level, fixed=fixed, gpu=args.gpu)
                print(json.dumps(dict(row, intacc=float(label)), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
