"""Regenerate GFN-xTB numerical controls with ORCA 7.0.0 and its xtb program.

python benchmarks/xtb_orca.py --orca /path/to/orca --work /scratch/fresh --out result.json
Use an empty work directory. Each calculation has its own directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

BOHR = .529177210903
MOLECULES = {
    'water': (0, 0, [['O', 0, 0, 0], ['H', .961, 0, .015], ['H', -.251, .927, -.06]]),
    'amidogen': (0, 1, [['N', 0, 0, 0], ['H', 1.021, .03, 0], ['H', -.285, .996, .055]]),
    'ammonium': (1, 0, [['N', 0, 0, 0], ['H', .604, .598, .602], ['H', .6, -.601, -.6],
                        ['H', -.597, .61, -.603], ['H', -.62, -.61, .61]]),
    'formaldehyde': (0, 0, [['C', 0, 0, 0], ['O', .019, 0, 1.212], ['H', .948, .01, -.589],
                            ['H', -.935, -.006, -.594]])}
KEYS = ('GFN0-xTB', 'GFN-xTB', 'GFN2-xTB')
STEPS = (.004, .002, .001)


def cases():
    for name in MOLECULES:
        for gfn in (0, 1, 2):
            for model in (None, 'alpb'):
                solvent = ('acetonitrile' if name == 'formaldehyde' else 'water') if model else None
                yield name, gfn, model, solvent, False, False
                if gfn:
                    yield name, gfn, model, solvent, True, False
                    if name == 'amidogen':
                        yield name, gfn, model, solvent, True, True
            if name == 'water':
                yield name, gfn, 'cosmo', 'water', False, False
            if gfn == 2 and name in ('water', 'formaldehyde'):
                yield name, gfn, 'cpcmx', 'water', False, False


def run_job(folder, cmd):
    with (folder/'run.log').open('w') as f:
        ret = subprocess.run(cmd, cwd=folder, stdout=f, stderr=subprocess.STDOUT,
                             env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                      OPENBLAS_NUM_THREADS='1'))
    text = (folder/'run.log').read_text(errors='replace')
    if ret.returncode:
        raise RuntimeError(f'failed: {folder}')
    return text


def evaluate(case, work, orca, *, stencil=False):
    name, gfn, model, solvent, native, polarized = case
    family = ('sp' if polarized else 'native' if native else 'external')
    title = f'{name}-{family}-{gfn}-{model or "gas"}'
    charge, spin, geom = MOLECULES[name]
    method = f'Native-spGFN{gfn}-xTB' if polarized else ('Native-' if native else '') + KEYS[gfn]
    label = 'DDCOSMO' if model == 'cosmo' else str(model).upper()
    keywords = method + (f' {label}({solvent})' if model else '')
    settings = ('%scf ConvCheckMode 0 TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9 MaxIter 300 end\n'
                if native else '%xtb Accuracy 0.01 end\n')
    calculation = 'VeryTightSCF EnGrad' if native else 'SP' if model == 'cpcmx' else 'EnGrad'

    def point(delta):
        folder = work/(title + (f'{delta:+.5f}' if delta else ''))
        folder.mkdir()
        xyz = np.array([row[1:] for row in geom], dtype=float)
        xyz[1, 0] += delta * BOHR
        geom_text = ''.join(f'{a[0]} {x:.15f} {y:.15f} {z:.15f}\n'
                            for a, (x, y, z) in zip(geom, xyz))
        inp = f'! {keywords} {calculation}\n{settings}* xyz {charge} {spin+1}\n{geom_text}*\n'
        (folder/'job.inp').write_text(inp)
        text = run_job(folder, [orca, 'job.inp'])
        if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0 ' not in text:
            raise RuntimeError(f'check version or termination at {folder}')
        energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', text)
        res = dict(energy=float(energy))
        if calculation != 'SP' and not delta:
            lines = [s.strip() for s in (folder/'job.engrad').read_text().splitlines()
                     if s.strip() and not s.strip().startswith('#')]
            assert int(lines[0]) == len(geom) and abs(float(lines[1])-float(energy)) < 1.e-9
            res['gradient'] = np.array(lines[2:2+3*len(geom)], dtype=float).reshape(-1, 3).tolist()
        if not native:
            version, = re.findall(r'\* xtb version (\d+\.\d+\.\d+)', text)
            res['xtb'] = version
        return res

    ref = dict(name=name, gfn=gfn, model=model, solvent=solvent, family=family,
               keywords=keywords, **point(0.))
    water = name == 'water' and not native and gfn in (0, 2) and model != 'cpcmx'
    if water or stencil:
        ref['fd_h1_x'] = [[h, point(-h)['energy'], point(h)['energy']] for h in STEPS]
    if water:
        # Independent call, no ORCA input or output processing.
        folder = work/(title+'-standalone')
        folder.mkdir()
        (folder/'water.xyz').write_text('3\nwater\n'+''.join(
            f'{a} {x} {y} {z}\n' for a, x, y, z in geom))
        cmd = [orca.with_name('otool_xtb'), 'water.xyz', '--gfn', str(gfn), '--grad',
               '--acc', '.01', '--norestart', '--parallel', '1']
        if model:
            cmd += ['--'+model, solvent]
        out = run_job(folder, cmd)
        if not re.search(r'(?m)^\s*normal termination of xtb\s*$', out):
            raise RuntimeError(f'xtb failed at {folder}')
        data = [s.strip() for s in (folder/'water.engrad').read_text().splitlines()
                if s.strip() and not s.strip().startswith('#')]
        ref['xtb_h1_x'] = float(data[5])
    return title, ref


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if any(args.work.iterdir()):
        parser.error('work directory must be empty')
    with ThreadPoolExecutor(args.jobs) as pool:
        results = dict(pool.map(lambda x: evaluate(x, args.work, args.orca.resolve()), cases()))
    payload = dict(orca='7.0.0', geometries_angstrom=MOLECULES, cases=results)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
