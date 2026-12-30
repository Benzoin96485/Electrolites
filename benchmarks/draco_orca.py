"""Regenerate the molecular DRACO controls with a local ORCA 7 executable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np

MOLECULES = {
    'water': (0, 1, 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'),
    'formate': (-1, 1, 'C .1 0 0; O 1.13 .55 .05; O -1.05 .72 0; H -.02 -1.12 .1'),
    'ammonium': (1, 1, 'N .04 0 .015; H .59 .59 .59; H .59 -.59 -.59; '
                  'H -.6 .59 -.59; H -.59 -.59 .60'),
    'hcn': (0, 1, 'H 0 0 -1.07; C 0 0 0; N 0 0 1.16'),
    'methanol': (0, 1, 'C 0 0 0; O 1.417 .05 0; H -.47 -.8 .53; H -.4 .94 .48; '
                 'H -.24 -.04 -1.01; H 1.8 -.77 .2'),
    'amino': (0, 2, 'N .02 0 .1; H 0 .80 -.5; H .05 -.79 -.47'),
    'fcl': (0, 1, 'F 0 .03 -.85; Cl .01 0 .8'),
    'h2s': (0, 1, 'S 0 0 .12; H 0 1 -.83; H .08 -1 -.74'),
    'hbr': (0, 1, 'H 0 .03 0; Br 0 0 1.41'),
    'sih4': (0, 1, 'Si .02 0 0; H .85 .85 .85; H .86 -.85 -.85; '
             'H -.85 .85 -.86; H -.85 -.85 .85'),
}
SOLVENTS = ('water', 'methanol', 'acetonitrile', 'dmso')


def cases(charges, controls=False):
    for solvent in SOLVENTS:
        for model in ('cpcm', 'smd'):
            for name, (q, mult, geom) in MOLECULES.items():
                if charges == 'ceh' and name not in ('water', 'formate', 'ammonium'):
                    continue
                if solvent in ('methanol', 'dmso') and name not in ('water', 'formate'):
                    continue
                case = dict(name=name, charge=q, mult=mult, atoms=geom, model=model,
                            solvent=solvent, charges=charges)
                tag = '-'.join([charges, model, solvent, name])
                if controls:
                    case['tight'] = True
                yield tag, case
                if controls and solvent == 'dmso' and model == 'smd':
                    yield tag+'-soln', dict(case, override=True)


def iodine_cases():
    for solvent in SOLVENTS:
        for model in ('cpcm', 'smd'):
            case = dict(name='ch3i', charge=0, mult=1, model=model, solvent=solvent,
                        charges='eeq', tight=True, ecp={'I': 'def2-svp'},
                        atoms='C 0 0 0; I 0 0 2.14; H 1.03 0 -.35; H -.51 .89 -.35; H -.51 -.89 -.35')
            tag = '-'.join(['eeq', model, solvent, 'ch3i'])
            yield tag, case
            if solvent == 'dmso' and model == 'smd':
                yield tag+'-soln', dict(case, override=True)


def deck(case, geom=None, gradient=None):
    if gradient is None:
        gradient = case['charges'] == 'eeq'
    model = case['model'].upper()
    task = 'EnGrad' if gradient else 'SP'
    geom = (geom or case['atoms']).replace('; ', '\n')
    scf = ("%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 "
           "TolG 1e-9 TolX 1e-9 TolErr 1e-10 MaxIter 250 end\n"
           if case.get('tight') else '')
    soln = ' soln 1.4783' if case.get('override') else ''
    return (f"! HF def2-SVP {model}({case['solvent']}) DRACO VeryTightSCF {task}\n"
            "%maxcore 1800\n"
            f"{scf}%cpcm draco_charges {case['charges']}{soln} end\n"
            f"* xyz {case['charge']} {case['mult']}\n{geom}\n*\n")


def run(exe, folder, inp):
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'case.inp').write_text(inp)
    with (folder/'case.out').open('w') as f:
        subprocess.run([str(exe), 'case.inp'], cwd=folder, stdin=subprocess.DEVNULL,
                       stdout=f, stderr=subprocess.STDOUT, timeout=300, check=True)


def parse(folder, case):
    out = (folder/'case.out').read_text()
    if ('ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out
            or 'SCF CONVERGED' not in out
            or not re.search(r'Charge model DRACO radii\s+\.\.\.\s+'+case['charges'].upper(), out)):
        raise ValueError(f'unexpected calculation at {folder}')

    def number(pattern):
        return float(re.findall(pattern+r'\s*([+-]?[\d.]+)', out)[-1])

    n = 1+case['atoms'].count(';')
    cavity = (folder/'case.cpcm').read_text()
    points = int(cavity.splitlines()[1].split()[0])
    data = cavity.split('ATOMIC NUMBER')[1].splitlines()[2:2+n]
    r = [float(v.split()[3]) for v in data]
    result = dict(eps=number(r'\bEpsilon\s+\.\.\.'), radii=r,
                  energy=number('FINAL SINGLE POINT ENERGY'),
                  dielectric=number(r'CPCM Dielectric\s*:'),
                  cds=number(r'SMD CDS \(Gcds\)\s*:') if case['model'] == 'smd' else 0.)
    result['points'] = points
    if case['model'] == 'smd':
        result['soln'] = number(r'\bSoln\s+\.\.\.')
        result['soln25'] = number(r'\bSoln25\s+\.\.\.')
    if case['charges'] == 'ceh':
        q = np.loadtxt(folder/'case.ceh.charges', ndmin=1)
        if q.shape != (n,) or abs(q.sum()-case['charge']) > n*1.e-8:
            raise ValueError(f'unexpected CEH charges in {folder}')
        result['ceh'] = q.tolist()
    if case['charges'] == 'eeq':
        raw = [t for t in (folder/'case.engrad').read_text().splitlines()
               if t.strip() and not t.lstrip().startswith('#')]
        if int(raw[0]) != n or abs(float(raw[1])-result['energy']) > 1e-7:
            raise ValueError(f'energy/gradient mismatch in {folder}')
        result['gradient'] = np.array(raw[2:2+3*n], dtype=float).reshape(n, 3).tolist()
    return result


def collect(folder, name, case, executable):
    here = folder/name
    inp = deck(case)
    if executable:
        run(executable, here, inp)
    if (here/'case.inp').read_text() != inp:
        raise ValueError(f'changed input {here}')
    return dict(case, **parse(here, case))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path, help='fresh scratch folder or output tree for replay')
    cli.add_argument('--orca', type=Path, help='run this local orca binary before reading')
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--charges', choices=['eeq', 'ceh'], default='eeq')
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--controls', action='store_true',
                     help='tighten orbital convergence and add a DMSO descriptor control')
    cli.add_argument('--iodine', action='store_true', help='generate CH3I ECP controls')
    args = cli.parse_args()
    if args.iodine and (args.charges != 'eeq' or args.controls):
        cli.error('--iodine is a separate EEQ control set')
    jobspec = iodine_cases() if args.iodine else cases(args.charges, args.controls)
    ref, errors = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {name: pool.submit(collect, args.folder, name, case,
                                  args.orca.resolve() if args.orca else None)
                for name, case in jobspec}
        for name, job in jobs.items():
            try:
                ref[name] = job.result()
                print(name, ref[name]['energy'])
            except (OSError, ValueError, IndexError, subprocess.SubprocessError) as ex:
                errors.append((name, str(ex)))
                print('FAILED', name, ex)
    if errors:
        raise RuntimeError(f'{len(errors)} failures, first was {errors[0]}')
    archive = dict(program='ORCA 7.0.0', theory='HF/def2-SVP, DRACO',
                   units='atoms Angstrom, radii bohr, energies Eh, gradients Eh/bohr',
                   cases=ref)
    args.output.write_text(json.dumps(archive, indent=2)+'\n')


if __name__ == '__main__':
    main()
