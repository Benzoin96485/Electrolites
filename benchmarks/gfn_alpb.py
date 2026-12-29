"""Collect ORCA 7.0.0 ALPB energies, derivatives and startup controls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import subprocess

from benchmarks import gfn_parameters as gf
from electrolites.gfn_data import SOLVENTS

ARCHIVE = Path(__file__).with_name('data')/'gfn_alpb.json'
SMALL = {k: gf.MOLECULES[k] for k in
         ('cuhp', 'cuh', 'oh', 'auf', 'agcl', 'fecl2', 'scf3', 'znh2')}
SMALL.update(
    hcu=(1, 2, 'H .04 .01 1.45;Cu 0 0 0'),
    h2=(0, 1, 'H 0 0 0;H 0 0 .74'), h2p=(1, 2, 'H 0 0 0;H 0 0 .74'),
    ho=(0, 2, 'H .21 -.03 .96;O 0 0 0'),
    hcl=(0, 1, 'H 0 0 0;Cl .02 .01 1.23'), hbr=(0, 1, 'H 0 0 0;Br .02 .01 1.41'),
    zn=(0, 1, 'Zn 0 0 0'), nah=(0, 1, 'Na 0 0 0;H 0 0 1.9'),
    mgh=(0, 2, 'Mg 0 0 0;H 0 0 1.7'),
    cuh2=(0, 2, 'Cu 0 0 0;H .04 .01 1.45;H .02 .15 -1.45'),
    cuhn=(0, 1, 'Cu 0 0 0;H .04 .01 1.45;Ne 0 1.2 5.1'),
    sc=(0, 2, 'Sc 0 0 0'), cu=(0, 2, 'Cu 0 0 0'),
    co2=(0, 1, 'C 0 0 0;O 0 0 1.15;O 0 0 -1.15'),
    h3p=(1, 1, 'H 0 .78 0;H .45 0 0;H -.45 0 0'),
    hhhe=(0, 1, 'H 0 0 0;H 0 0 .74;He .05 .11 8.00'),
    h=(0, 2, 'H 0 0 0'), he=(0, 1, 'He 0 0 0'), mg2p=(2, 1, 'Mg 0 0 0'),
    clm=(-1, 1, 'Cl 0 0 0'), na1=(1, 1, 'Na 0 0 0'), ne=(0, 1, 'Ne 0 0 0'),
    o=(0, 3, 'O 0 0 0'), xe=(0, 1, 'Xe 0 0 0'))
METHODS = ('GFN1', 'spGFN1', 'GFN2', 'spGFN2')


def molecule(group, name):
    """Use the length conversion reported by the reference executable."""
    import numpy as np
    from pyscf import gto
    charge, mult, atoms = (SMALL if group == 'startup' else gf.MOLECULES)[name]
    rows = [row.split() for row in atoms.split(';')]
    xyz = np.asarray([r[1:] for r in rows], float)/gf.BOHR
    return gto.M(atom=list(zip([r[0] for r in rows], xyz)), charge=charge,
                 spin=mult-1, unit='Bohr', basis=[[0, [1., 1.]]], verbose=0)


def cases():
    for meth, name, solv in product(METHODS, SMALL, (0, 1)):
        yield 'startup', meth, name, solv
    for meth, name in [('GFN1', 'water'), ('GFN2', 'water'),
                       ('spGFN1', 'cuhp'), ('spGFN2', 'cuhp'), ('spGFN1', 'fecl2')]:
        for key in SOLVENTS:
            if key == 'ether':
                if name != 'fecl2':
                    yield 'solv', meth, name, 'ether'
                key = 'diethylether'
            yield 'solv', meth, name, key


def deck(group, method, name, solvent):
    if group == 'solv':
        return gf.deck(method, name, 'builtin').replace(
            'VeryTightSCF', f'ALPB({solvent}) VeryTightSCF')
    q, mu, atoms = SMALL[name]
    option = ' ALPB(water)' if solvent else ''
    return (f'! Native-{method}-xTB{option}\n* xyz {q} {mu}\n'
            + atoms.replace(';', '\n')+'\n*\n')


def extract(folder, case, executable=None):
    group, method, name, solvent = case
    spec = deck(*case)
    if executable:
        folder.mkdir(parents=True)
        try:
            gf._invoke(folder, executable, spec)
        except subprocess.CalledProcessError:
            # Only identified failure signatures below may be archived.
            pass
    t = (folder/'calc.out').read_text()
    if 'Program Version 7.0.0 ' not in t or (folder/'calc.inp').read_text() != spec:
        raise ValueError(f'{folder}: check input and program version')
    success = 'ORCA TERMINATED NORMALLY' in t and 'SCF CONVERGED AFTER' in t
    final = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', t)
    if (solvent == 'ether' and 'INPUT ERROR' in t and 'ALPB(ETHER)' in t
            and not final and not success):
        return {'status': 'unrecognized'}
    echo = re.findall(r'^\|\s*\d+> (.*)$', t.split('****END OF INPUT****')[0], re.M)
    if '\n'.join(echo).rstrip() != spec.rstrip():
        raise ValueError(f'{folder}: input echo mismatch')
    if 'number of electrons (NEL) is zero' in t and not success and not final:
        return {'status': 'zero valence'}
    if ('error termination in LEANSCF' in t and 'SCF CONVERGED AFTER' in t
            and not success and not final):
        return {'status': 'post-SCF failure'}
    if ('error termination in Startup' in t and not success and not final
            and 'SCF CONVERGED AFTER' not in t and not (folder/'calc.engrad').exists()):
        return {'status': 'startup failure'}
    if not success or len(final) != 1 or not math.isfinite(float(final[0])):
        raise ValueError(f'{folder}: unknown failure or incomplete SCF')
    if group == 'solv':
        if 'ALPB gradient' not in t:
            raise ValueError(f'{folder}: missing ALPB response')
        record = gf._parse(folder, t, name)
        del record['orbitals']
        return dict(status='ok', **record)
    return {'status': 'ok', 'energy': float(final[0])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument('--run', type=Path)
    choice.add_argument('--extract', type=Path)
    ap.add_argument('--orca', default=os.environ.get('ORCA_PATH'))
    ap.add_argument('--output', type=Path, default=ARCHIVE)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    executable = None
    if args.run:
        executable = Path(args.orca or '.').resolve()
        if executable.is_dir():
            executable /= 'orca'
        if not executable.is_file():
            ap.error('provide a valid ORCA executable')
        args.run.mkdir(parents=True, exist_ok=False)

    def task(case):
        group, method, name, key = case
        path = Path(group)/f'{method}_{name}_{key}'
        return str(path), extract((args.run or args.extract)/path, case, executable)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = dict(pool.map(task, cases()))
    rows = [json.dumps(k)+': '+json.dumps(v, allow_nan=False) for k, v in results.items()]
    args.output.write_text('{\n'+',\n'.join(rows)+'\n}\n')
    for group in ('startup', 'solv'):
        print(group, Counter(v['status'] for k, v in results.items() if k.startswith(group+'/')))


if __name__ == '__main__':
    main()
