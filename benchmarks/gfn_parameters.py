"""Compare ORCA 7.0.0 native xTB with and without parameter I/O.

Choose an empty scratch folder for --run. Re-extract with --extract
to reject changed inputs, stale gradients and altered parameter files.
No ORCA binary or parameter file is included in the archive.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data.elements import charge

from electrolites.gfn_parameters import parameters, write_parameters

ARCHIVE = Path(__file__).with_name('data')/'gfn_parameters.json'
MOLECULES = {
    'water': (0, 1, 'O 0 0 0;H .961 0 .015;H -.251 .927 -.06'),
    'cuh': (0, 1, 'Cu 0 0 0;H .1 .03 1.46'),
    'scf3': (0, 1, 'Sc 0 0 0;F 1.91 .011 .051;F -.95 1.650 0;F -.95 -1.65 .04'),
    'ticl4': (0, 1, 'Ti 0 0 0;Cl 1.25 1.25 1.25;Cl -1.25 -1.25 1.25;Cl 1.25 -1.25 -1.25;Cl -1.25 1.25 -1.25'),
    'fecl2': (0, 5, 'Fe 0 0 0;Cl .15 0 2.19;Cl .01 0 -2.2'),
    'agcl': (0, 1, 'Ag 0 0 0;Cl 0 0 2.31'),
    'znh2': (0, 1, 'Zn 0 0 0;H 0 .11 1.51;H 0 0 -1.51'),
    'auf': (0, 1, 'Au 0 0 0;F .07 0 1.981'),
    'oh': (0, 2, 'O 0 0 0;H .21 -.03 .96'),
    'cuhp': (1, 2, 'Cu 0 0 0;H .04 .01 1.45'),
}
MODES = ('builtin', 'export', 'raw', 'fixed', 'std')
BOHR = .5291772083


def systems():
    yield from product(('GFN1', 'GFN2'), list(MOLECULES)[:8])
    yield from product(('spGFN1', 'spGFN2'), ('oh', 'cuhp', 'fecl2'))


def deck(method, name, mode):
    q, mult, atoms = MOLECULES[name]
    extra = ''
    if mode == 'export':
        extra = '%method WriteXTBParam true end\n'
    if mode in ('raw', 'fixed', 'std'):
        extra = '%method ReadXTBParam true XTBParamFile "read.json" end\n'
    return (f'! Native-{method}-xTB VeryTightSCF EnGrad PrintBasis PrintMOs NoSym\n'
            f'{extra}%scf ConvCheckMode 0 TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9 MaxIter 300 end\n'
            '%output\n Print[P_Overlap] 1\n Print[P_Hcore] 1\nend\n'
            f'* xyz {q} {mult}\n'+atoms.replace(';', '\n')+'\n*\n')


def _parse(folder, text, name, *, fod=None, geometry=None, stem='calc'):
    q, mult, geom = MOLECULES[name] if geometry is None else geometry
    atoms = [s.split() for s in geom.split(';')]
    z = [charge(row[0]) for row in atoms]
    xyz = np.asarray([row[1:] for row in atoms], float)/BOHR
    parts = (folder/f'{stem}.engrad').read_text().split('#')
    en = float(parts[6])
    grad = np.fromstring(parts[9], sep=' ').reshape(-1, 3)
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    coords = np.fromstring(parts[12], sep=' ').reshape(-1, 4)
    if (len(grad) != len(z) or len(grad) != int(parts[3])
            or not np.isfinite(grad).all() or not np.isfinite([en, final]).all()
            or abs(en-final) > 1.e-9 or not np.array_equal(coords[:, 0], z)
            or not np.allclose(coords[:, 1:], xyz, atol=6.e-8, rtol=0.)):
        raise ValueError(f'{folder}: inconsistent gradient or geometry')
    section = text.split('MULLIKEN ATOMIC CHARGES')[-1].split('Sum of atomic charges')[0]
    rows = np.asarray([line.split(':')[1].split() for line in section.splitlines() if ':' in line], float)
    # With XTBFOD the printed "charges" subtract FOD populations from
    # valence reference occupations. They are not SCF Mulliken charges.
    expected = q if fod is None else {'water': 8, 'fecl2': 22, 'oh': 7}[name]-fod
    if (len(rows) != len(z) or not np.isfinite(rows).all() or abs(sum(rows[:, 0])-expected) > 1.e-5
            or (rows.shape[1] == 2 and abs(sum(rows[:, 1])-mult+1) > 1.e-5)):
        raise ValueError(f'{folder}: inconsistent Mulliken populations')
    block = text.split('ORBITAL ENERGIES')[-1].split('MOLECULAR ORBITALS')[0]
    orbitals = []
    for spin in block.split('SPIN DOWN ORBITALS'):
        values = [x.split()[:3] for x in spin.splitlines()
                  if re.match(r'^\s*\d+\s+[-.\d]+\s+[-.\d]+', x)]
        if not values or [int(x[0]) for x in values] != list(range(len(values))):
            raise ValueError(f'{folder}: missing or reordered orbitals')
        orbitals.append([[float(y), float(e)] for _, y, e in values])
    return dict(energy=en, gradient=grad.tolist(), populations=rows.tolist(), orbitals=orbitals)


def _invoke(folder, executable, spec, *, dry=False):
    (folder/'calc.inp').write_text(spec)
    with (folder/'calc.out').open('w') as stream:
        result = subprocess.run([executable, 'calc.inp'], cwd=folder, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=300,
                                env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                         OPENBLAS_NUM_THREADS='1'))
    if result.returncode and not dry:
        result.check_returncode()


def _minimal(work, executable, method, name, source):
    q, mult, atoms = MOLECULES[name]
    controls = {}
    for mode, option in (('b', ''), ('w', 'WriteXTBParam true'),
                         ('r', 'WriteXTBParam true ReadXTBParam false'),
                         ('d', 'WriteXTBParamDry true')):
        folder = work/'minimal'/f'{method}_{name}_{mode}'
        block = f'%method {option} end\n' if option else ''
        spec = (f'! Native-{method}-xTB\n{block}* xyz {q} {mult}\n'
                + atoms.replace(';', '\n')+'\n*\n')
        if executable:
            folder.mkdir(parents=True)
            _invoke(folder, executable, spec, dry=mode == 'd')
        text = (folder/'calc.out').read_text()
        if 'Program Version 7.0.0 ' not in text or (folder/'calc.inp').read_text() != spec:
            raise ValueError(f'{folder}: check version and minimal input')
        if option and (folder/'calc.xtb.json').read_bytes() != source.read_bytes():
            raise ValueError(f'{folder}: parameter export mismatch')
        if mode == 'd':
            if 'Finished XTB dry run. Exiting' not in text or 'FINAL SINGLE POINT ENERGY' in text:
                raise ValueError(f'{folder}: unexpected dry run')
            controls[mode] = 'dry'
            continue
        if 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text:
            raise ValueError(f'{folder}: minimal SCF failed')
        controls[mode] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    return controls


def audit(source, gfn):
    raw = json.loads(source.read_text())
    std = parameters(gfn)
    new = parameters(gfn, source, layout='orca7-export')
    changes = Counter()
    worst = 0.
    if set(std['element']) != set(new['element']):
        raise ValueError('incomplete parameter table')
    for symbol, el in std['element'].items():
        for key, ref in el.items():
            old = raw['element'][symbol][key]
            fixed = new['element'][symbol][key]
            if key == 'shells':
                if old != ref or fixed != ref:
                    raise ValueError('undeclared change of valence basis')
                continue
            if not np.allclose(old, ref, rtol=0., atol=1.e-12):
                changes[key] += 1
            worst = max(worst, abs(np.subtract(ref, fixed)).max())
    return dict(affected=dict(changes), max_corrected=float(worst), elements=len(new['element']))


def experiment(work, executable, method, name):
    gfn = int(method[-1])
    paths = {mode: work/f'{method}_{name}_{mode}' for mode in MODES}
    source = paths['export']/'calc.xtb.json'
    results = {}
    for mode, folder in paths.items():
        inp, out = folder/'calc.inp', folder/'calc.out'
        read = folder/'read.json'
        spec = deck(method, name, mode)
        if executable:
            folder.mkdir()
            if mode == 'raw':
                read.write_bytes(source.read_bytes())
            elif mode == 'fixed':
                write_parameters(read, gfn, source, layout='orca7-export')
            elif mode == 'std':
                write_parameters(read, gfn)
            _invoke(folder, executable, spec)
        text = out.read_text()
        echo = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
        if ('Program Version 7.0.0 ' not in text or 'ORCA TERMINATED NORMALLY' not in text
                or 'SCF CONVERGED AFTER' not in text or inp.read_text() != spec
                or '\n'.join(echo).rstrip() != spec.rstrip()
                or ('Writing XTB parameter file' in text) != (mode == 'export')
                or ('Reading XTB parameter file' in text) != (mode in ('raw', 'fixed', 'std'))):
            raise ValueError(f'{folder}: check version, input, convergence and output')
        if mode == 'raw' and source.read_bytes() != read.read_bytes():
            raise ValueError('raw export changed during transfer')
        if mode in ('fixed', 'std'):
            target = parameters(gfn, source, layout='orca7-export') if mode == 'fixed' else parameters(gfn)
            if json.loads(read.read_text()) != target:
                raise ValueError(f'{folder}: parameter mismatch')
        results[mode] = _parse(folder, text, name)
    record = dict(sha256=sha256(source.read_bytes()).hexdigest(), modes=results)
    if name in ('water', 'cuh', 'auf'):
        record['minimal'] = _minimal(work, executable, method, name, source)
    if name == 'water':
        record['audit'] = audit(source, gfn)
    return record


def collect(work, executable=None, jobs=1):
    if executable:
        work.mkdir(parents=True, exist_ok=True)
        if next(work.iterdir(), None) is not None:
            raise ValueError('use an empty directory without restart files')
    def one(item):
        method, name = item
        return method+'_'+name, experiment(work, executable, method, name)
    with ThreadPoolExecutor(jobs) as pool:
        return dict(pool.map(one, systems()))


def replay(data):
    for key, sample in data.items():
        result = sample['modes']
        en = result['export']['energy']-result['builtin']['energy']
        grad = max(abs(np.subtract(result['export']['gradient'], result['builtin']['gradient'])).ravel())
        print(f'{key:16s}  write - default  {en:14.9f} Eh  max |dG| {grad:.8g} Eh/bohr')
        for mode, control in [('raw', 'export'), ('std', 'builtin'), ('fixed', 'builtin')]:
            for k in ('energy', 'gradient', 'populations', 'orbitals'):
                if not np.allclose(result[mode][k], result[control][k], rtol=0, atol=1.e-7):
                    raise ValueError(f'{key} {mode}/{control} {k}: inspect changed behavior')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--run', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run or args.extract:
        if not args.output or args.run and not args.orca:
            parser.error('choose --output and for a new run also --orca')
        exe = args.orca.resolve() if args.run else None
        data = collect(args.run or args.extract, exe, args.jobs)
        rows = [f'{json.dumps(key)}: {json.dumps(val, allow_nan=False)}' for key, val in data.items()]
        args.output.write_text('{\n'+',\n'.join(rows)+'\n}\n')
    else:
        data = json.loads(ARCHIVE.read_text())
    replay(data)


if __name__ == '__main__':
    main()
