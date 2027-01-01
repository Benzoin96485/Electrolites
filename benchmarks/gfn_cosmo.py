"""External xTB 6.8.0 and ORCA 7.0.0 DDCOSMO controls for GFN1/2.

Use --run /path/to/otool_xtb or --orca /path/to/orca with an empty
--work directory. Use --extract --work DIRECTORY to read back xTB
outputs. Without these flags, compare the archive to the native model.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import re
import subprocess

import numpy as np
from pyscf.data.elements import charge

from benchmarks import gfn0 as gas, gfn0_alpb, xtb_orca
from electrolites.gfn0_data import xtb_cosmo_parameters
from electrolites.gfn_data import SOLVENTS

ARCHIVE = gas.ARCHIVE.with_name('gfn_cosmo.json')
ORCA = gas.ARCHIVE.with_name('gfn_cosmo_orca.json')
DIELECTRICS = (1.001, 2., 4.5, 80.2, 10000., 'infinity')
STEPS = (.004, .002, .001)
GEOMETRIES = {
    **gas.cases(),
    'formate': (-1, 1, 'C .1 0 0;O 1.13 .55 .05;O -1.05 .72 0;H -.02 -1.12 .1'),
    'nacl': (0, 1, 'Na -.1 .2 0;Cl 2.22 .06 -.1'),
    'water_dimer': (0, 1, 'O 0 0 0;H .961 0 .015;H -.251 .927 -.06;O 2.839 .01 0;'
                    'H 3.447 .498 .574;H 3.032 -.928 .18'),
}


def driver_cases():
    for gfn in (1, 2):
        for name in xtb_orca.MOLECULES:
            solvent = 'acetonitrile' if name == 'formaldehyde' else 'water'
            yield name, gfn, 'cosmo', solvent, False, False


def cases():
    out = {}
    for gfn in (1, 2):
        for name in GEOMETRIES:
            solvents = ('water',)
            if name == 'water':
                solvents = (*SOLVENTS, *DIELECTRICS)
            elif name in ('ammonium', 'formate', 'amidogen', 'formaldehyde', 'water_dimer'):
                solvents += ('acetonitrile', 4.5, 'infinity')
            for s in solvents:
                out[f'{gfn}_{name}_{s}'] = gfn, name, s
    return out


def _terms(text, gfn, solvent):
    parameter = (f'GFN{gfn}-xTB/ALPB+COSMO' if solvent in SOLVENTS else 'GFN-xTB/COSMO')
    if (not re.search(r'Solvation model:\s+COSMO\b', text)
            or not re.search(rf'Hamiltonian\s+GFN{gfn}-xTB', text)
            or not re.search(r'convergence criteria satisfied after\s+\d+ iterations?', text)
            or re.findall(r'Parameter file\s+internal (\S+)', text) != [parameter]):
        raise ValueError('wrong method, solvent parameters or SCC termination')
    terms = {k: float(v) for k, v in re.findall(r'::\s+-> (G\w+)\s+([-0-9.]+) Eh\s+::', text)}
    if abs(terms['Gelec']+terms['Gsasa']-terms['Gsolv']) > 2.e-12:
        raise ValueError('inconsistent COSMO decomposition')
    return dict(electrostatic_solvation=terms['Gelec'], cavity=terms['Gsasa'])


def _gradient(path, xyz, atoms, energy):
    fields = path.read_text().split('#')
    grad = np.fromstring(fields[9], sep=' ').reshape(-1, 3)
    pos = np.fromstring(fields[12], sep=' ').reshape(-1, 4)
    if (int(fields[3]) != len(atoms) or grad.shape != xyz.shape or not np.isfinite(grad).all()
            or not np.array_equal(pos[:, 0], [charge(a) for a in atoms])
            or not np.allclose(pos[:, 1:], xyz, atol=8.e-8, rtol=0)
            or abs(float(fields[6])-energy) > 1.e-9):
        raise ValueError(f'inconsistent engrad at {path}')
    return grad


def _driver(case, work, orca):
    name, gfn, _, solvent, _, _ = case
    key, result = xtb_orca.evaluate(case, work, orca, stencil=True)
    atoms, xyz, _, _ = gas.geom(GEOMETRIES[name])
    for delta in (0., *(sign*h for h in STEPS for sign in (-1, 1))):
        folder = work/(key+(f'{delta:+.5f}' if delta else ''))
        text = (folder/'run.log').read_text()
        command, = re.findall(r'program call\s+: (.+)', text)
        if ('--grad' not in command or '--tblite' in command
                or '--cosmo '+solvent.upper() not in command or gas.VERSION not in text):
            raise ValueError(f'wrong xTB invocation in {folder}')
        terms = _terms(text, gfn, solvent)
        coords = xyz.copy()
        coords[1, 0] += delta
        energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', text)
        _gradient(folder/'job.engrad', coords, atoms, float(energy))
        if not delta:
            result['terms'] = terms
    return key, result


def _deck(case, delta=0., analytic=True):
    gfn, name, s = case
    atoms, xyz, q, spin = gas.geom(GEOMETRIES[name])
    lines = ''.join(f'{x:.16g} {y:.16g} {z:.16g} {a.lower()}\n'
                    for a, (x, y, z) in zip(atoms, xyz+delta))
    args = ['coord', '--gfn', str(gfn), '--chrg', str(q), '--uhf', str(spin),
            '--iterations', '350', '--acc', '0.001', '--norestart', '--parallel', '1',
            '--json', '--cosmo', str(s)]
    if analytic:
        args.append('--grad')
    return '$coord\n'+lines+'$end\n', args


def digest(case):
    text, args = _deck(case)
    return sha256((text+' '.join(args)).encode()).hexdigest()


def _point(folder, exe, case, delta=0., analytic=False):
    coord, args = _deck(case, delta, analytic)
    if exe:
        folder.mkdir()
        (folder/'coord').write_text(coord)
        with (folder/'run.out').open('w') as out:
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1')
            subprocess.run([exe, *args], cwd=folder, stdout=out, stderr=subprocess.STDOUT,
                           check=True, timeout=120, env=env)
    gfn, name, solvent = case
    atoms, xyz, q, spin = gas.geom(GEOMETRIES[name])
    text = (folder/'run.out').read_text()
    info = json.loads((folder/'xtbout.json').read_text())
    energy, = re.findall(r'\|\s+TOTAL ENERGY\s+([-\d.Ee+]+)\s+Eh\s*\|', text)
    energy = float(energy)
    if ((folder/'coord').read_text() != coord
            or not re.search(r'(?m)^\s*normal termination of xtb\s*$', text)
            or not info['program call'].endswith(' '+' '.join(args))
            or info['xtb version'] != gas.VERSION or info['method'] != f'GFN{gfn}-xTB'
            or info['number of unpaired electrons'] != spin
            or abs(info['total energy']-energy) > 5.1e-9
            or abs(sum(info['partial charges'])-q) > len(atoms)*5.1e-9):
        raise ValueError(f'inconsistent input, version, energy, charges or termination at {folder}')
    terms = _terms(text, gfn, solvent)
    if not analytic:
        return energy
    gradient = _gradient(folder/'coord.engrad', xyz, atoms, energy)
    return dict(sha256=digest(case), energy=energy, gradient=gradient.tolist(),
                charges=info['partial charges'], terms=terms)


def _record(folder, exe, case):
    if exe:
        folder.mkdir()
    ref = _point(folder/'grad', exe, case, analytic=True)
    ref['sp'] = _point(folder/'sp', exe, case)
    xyz = np.array(ref['gradient'])
    if len(xyz) == 1:
        return ref
    directions = [gas.displacement(xyz.shape)]
    if any(case == (g, name, s) for name, g, _, s, _, _ in driver_cases()):
        directions.extend(np.eye(xyz.size).reshape(-1, *xyz.shape))
    # Genuine independent single points. None of the stencil jobs uses --grad.
    ref['stencils'] = [[[_point(folder/f'd{i}_{sign*h:+.3f}', exe, case, sign*h*d)
                         for sign in (-1, 1)] for h in STEPS] for i, d in enumerate(directions)]
    return ref


def record(args):
    if args.orca:
        def driver(case):
            return _driver(case, args.work, args.orca.resolve())
        with ThreadPoolExecutor(args.jobs) as pool:
            records = dict(pool.map(driver, driver_cases()))
        args.out.write_text(json.dumps(records, allow_nan=False, indent=2)+'\n')
    else:
        exe = args.run.resolve() if args.run else None

        def one(item):
            key, case = item
            return key, _record(args.work/key, exe, case)
        with ThreadPoolExecutor(args.jobs) as pool:
            gas.write(args.out, dict(pool.map(one, cases().items())))


def load(path=ARCHIVE):
    archive = json.loads(path.read_text())
    records = archive['cases']
    systems = cases()
    if archive['version'] != gas.VERSION or records.keys() != systems.keys():
        raise ValueError('incomplete archive or wrong xTB version')
    for key, case in systems.items():
        if records[key]['sha256'] != digest(case):
            raise ValueError(f'stale xTB COSMO record for {key}')
    return records


def fd5(record):
    energies = np.asarray(record['stencils'])
    slopes = (energies[:, :, 1]-energies[:, :, 0])/(2*np.asarray(STEPS))
    return (4*slopes[:, 1:]-slopes[:, :-1])/3


def solve(case, device='cpu', delta=None):
    from electrolites.gfn import GFN

    gfn, name, solvent = case
    mol = gas.molecule(GEOMETRIES[name], delta)
    options = dict(model='xtb-cosmo', solvent=solvent, device=device,
                   expansion='shared' if gfn == 1 else 'separate',
                   resolve_degeneracy=name != 'oh')
    mf = GFN(mol, gfn, **options)
    dm0 = None
    if gfn == 1 and name == 'scf3':
        # Reproduce the external calculation's collapsed charge state
        # using a separate, deliberately metal-localised initial guess.
        from scipy.linalg import eigh
        metal = np.asarray(mf.basis.atom)[mf.basis.shell] == 0
        s = mf.get_ovlp()
        h = mf.get_hcore() - s*(metal[:, None].astype(float)+metal[None, :])
        c = eigh(h, s)[1][:, :mf.nelec[0]]
        dm0 = 2*c@c.T
    return mf.run(dm0)


def replay(path, device, fd):
    records = load(path)
    errors, direct, native_fd = {}, {}, {}
    for key, case in cases().items():
        mf = solve(case, device)
        grad = mf.gradient()
        ref = records[key]
        errors[key] = dict(energy=abs(mf.e_tot-ref['energy']),
                           gradient=np.abs(grad-ref['gradient']).max(),
                           charges=np.abs(mf.charges-ref['charges']).max(),
                           **{k: abs(mf.components[k]-v) for k, v in ref['terms'].items()})
        if 'stencils' not in ref:
            continue
        dr = gas.displacement(grad.shape)
        slopes = fd5(ref)
        for source, g in [('native', grad), ('external', np.array(ref['gradient']))]:
            values = np.r_[np.sum(g*dr), g.ravel()][:len(slopes)]
            direct[f'{key}_{source}'] = dict(coarse=abs(slopes[:, 0]-values).max(),
                                            fine=abs(slopes[:, 1]-values).max())
        if fd:
            gfn, name, solvent = case
            p = xtb_cosmo_parameters(solvent, gfn=gfn)
            h = gfn0_alpb.fixed_surface_step(GEOMETRIES[name], solvent, parameters=p)
            e = [solve(case, device, k*h*dr).e_tot for k in (-2, -1, 1, 2)]
            native_fd[key] = dict(fd5=abs((e[0]-8*e[1]+8*e[2]-e[3])/(12*h)-np.sum(grad*dr)))
    for group, rows in [('native vs xTB', errors), ('xTB SP differences', direct),
                        ('native differences', native_fd)]:
        if rows:
            print(device, group, len(rows))
            gas.summarize(rows)
    return errors, direct, native_fd


def main():
    args = gas.parser(__doc__, ARCHIVE, orca_archive=ORCA)
    if args.run or args.extract or args.orca:
        record(args)
    else:
        replay(args.out, args.device, args.fd)


if __name__ == '__main__':
    main()
