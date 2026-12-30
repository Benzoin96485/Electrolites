"""ORCA 7.0.0 RI-MP2 and DCorr 4 energies for nuclear and electric derivatives."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .cis_d import DATA
from .tda_hessian_orca import _probe_input
from .td_window_grad import solve
from electrolites import cis_d_grad

ARCHIVE = Path(__file__).with_name('data')/'cis_d_grad_orca7.json'
MOLECULES = ('water', 'h2co')
METHODS = ('full', 'scs', 'mp2', 'smp2', 'full-tight', 'scs-tight')
GEOM_STEP, FIELD_STEP = .001, .0001
STEPS = (-1., -.5, .5, 1.)


def molecule(name):
    from pyscf import gto
    atoms = DATA['cases'][name]['input'].split('* xyz 0 1\n')[1].split('\n*')[0]
    return gto.M(atom=atoms, basis='def2-svp', verbose=0)


def base(name, method):
    if method.endswith('-tight'):
        raw = base(name, method.split('-')[0])
        return raw.replace('RTol 1.e-10', 'RTol 1.e-16').replace('ETol 1.e-12', 'ETol 1.e-15')
    text = DATA['cases'][name]['input']
    text = text.replace('  RTol 1.e-9', '  RTol 1.e-10')
    text = text.replace('  TolG 1.e-9', '  Thresh 1e-14\n  TCut 1e-16\n  TolG 1.e-10')
    text = text.replace('  TolErr 1.e-9', '  TolErr 1.e-11')
    text = text.replace('  TolRMSP 1.e-9', '  TolRMSP 1.e-11').replace('  TolMaxP 1.e-8', '  TolMaxP 1.e-10')
    if method == 'full':
        return text
    if method == 'scs':
        return text.replace('  DCorr 4', '  DCorr 4\n  DoSCS true\n  SCSPar .333,1.2,.43,1.24')
    text = text.split('%cis')[0].replace('! RHF ', '! RHF RI-MP2 ') + '* xyz 0 1\n'+text.split('* xyz 0 1\n')[1]
    if method == 'smp2':
        text = text.replace(' RI-MP2 ', ' RI-SCS-MP2 ')
        text = text.replace('%scf\n', '%mp2\n  Ps 1.2\n  Pt .333\nend\n%scf\n')
    return text


def inputs():
    for name in MOLECULES:
        n = molecule(name).natm
        for method in METHODS:
            deck = base(name, method)
            yield name, method, 'center', deck
            for axis in range(n*3):
                for j, r in enumerate(STEPS):
                    text = _probe_input(dict(input=deck, axis=axis), r*GEOM_STEP)
                    yield name, method, f'g{axis}-{j}', text
            for axis in range(3):
                for j, r in enumerate(STEPS):
                    field = ','.join(f'{r*FIELD_STEP if i == axis else 0.:.8f}' for i in range(3))
                    text = deck.replace('%scf\n', f'%scf\n  EField {field}\n  EFieldOrigin 0,0,0\n')
                    yield name, method, f'f{axis}-{j}', text


def write(path):
    for name, method, label, deck in inputs():
        folder = path/name/method/label
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(deck)


def _scalar(text, key):
    return re.search('&'+key+r' \[.*?\]\s+(\S+)', text)[1].strip('"')


def _array(text, key):
    block = text.split('&'+key+' [')[1].split('&Dim (')[1]
    count = int(block.split(',')[0])
    return np.array([float(line.split()[1]) for line in block.splitlines()[3:3+count]])


def _header(folder, deck, label):
    text = (folder/'calc.out').read_text()
    prop = (folder/'calc.property.txt').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
    if ((folder/'calc.inp').read_text() != deck or not echo or echo[:-1] != deck.splitlines()
            or '****END OF INPUT****' != echo[-1].strip()
            or 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text
            or 'SCF CONVERGED AFTER' not in text or _scalar(prop, 'Converged') != 'true'):
        raise ValueError(f'{folder}: input, version or convergence mismatch')
    if label.startswith('f'):
        field = [float(x) for x in deck.split(' EField ')[1].splitlines()[0].split(',')]
        v, origin = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', text)[0]
        if list(map(float, v.split())) != field or list(map(float, origin.split())) != [0.]*3:
            raise ValueError(f'{folder}: unexpected electric field')
    ground = float(re.search(r'^Total Energy\s*:\s*([-\d.]+) Eh', text, re.M)[1])
    return text, prop, ground


def _ground(folder, text, prop, ground):
    block = prop.split('$MP2_Energies\n')[1].split('$End')[0]
    ref, corr, total = [_array(block, k).item() for k in ('refEnergy', 'corrEnergy', 'totalEnergy')]
    if ('RI-MP2 CORRELATION ENERGY' not in text or abs(ref-ground) > 1.e-10
            or abs(total-ref-corr) > 1.e-11 or abs(float(_scalar(prop, 'FinalEnergy'))-total) > 1.e-11):
        raise ValueError(f'{folder}: inconsistent ground-state energy')
    return dict(reference=ref, ground=total)


def _read(folder, deck, method, label, mol):
    text, prop, ground = _header(folder, deck, label)
    if method in ('mp2', 'smp2'):
        return _ground(folder, text, prop, ground)
    tight = method.endswith('-tight')
    method = method.split('-')[0]
    blocks = text.split('*** DAVIDSON DONE ***')[:-1]
    stop = re.findall(r'CONVERGENCE OF (RESIDUAL NORM|ENERGIES) REACHED', text)
    rt, et = (1.e-16, 1.e-15) if tight else (1.e-10, 1.e-12)
    limits = re.findall(r'Convergence tolerance for the (?:residual|energies) +[.]+ +(\S+)', text)
    if (len(blocks) != 2 or len(stop) != 2 or list(map(float, limits)) != [rt, et]*2
            or any(f'CONVERGENCE OF {s} REACHED' not in b for s, b in zip(stop, blocks))):
        raise ValueError(f'{folder}: incomplete Davidson solve')
    norm = [re.findall(r'Maximum residual norm\s*:\s+(\S+)', b) for b in blocks]
    residual = max(float(q[-1]) for q in norm)
    cycles = [len(q) for q in norm]
    block = prop.split('$CIS_Energies\n')[1].split('$End')[0]
    ref = float(_scalar(block, 'e0'))
    exc = _array(block, 'totalEnergy')-ref
    mult, roots = _array(block, 'Mult'), _array(block, 'Root')
    no = mol.nelectron//2
    windows = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', text)
    if (abs(ref-ground) > 1.e-10 or residual > rt+5.1e-13
            or [tuple(map(int, v)) for v in windows] != [(0, no-1, no, mol.nao-1)]
            or _scalar(block, 'mode') != 'CIS' or _scalar(block, 'dCorr') != '4'
            or not np.array_equal(mult, [1]*3+[3]*3) or not np.array_equal(roots, [0, 1, 2]*2)
            or text.count('DOUBLES CORRECTION') != 2
            or text.count('SCS DOUBLES CORRECTION') != (2 if method == 'scs' else 0)):
        raise ValueError(f'{folder}: incorrect CIS(D) block or window')
    scales = re.findall(r'CTss\s+CTos\s+CUss\s+CUos\s*\n\s*([\d. ]+)', text)
    if method == 'scs' and [list(map(float, x.split())) for x in scales] != [DATA['scaling']['scs']]*2:
        raise ValueError(f'{folder}: incorrect scaling parameters')
    pattern = (r'^STATE\s+\d+:\s+E=\s+([\d.]+) au.*Mult (\d+)'
               r'\s*\n((?:[ \t]*\d+a ->[ \t]*\d+a[ \t]*:[ \t]*[\d.]+.*\n)+)')
    states = re.findall(pattern, text, re.M)
    if len(states) != 6:
        raise ValueError(f'{folder}: missing state coefficients')
    weights, pairs = [], []
    for i, (energy, spin, lines) in enumerate(states):
        if mult[i] != int(spin) or abs(exc[i]-float(energy)) > 5.1e-7:
            raise ValueError(f'{folder}: inconsistent state assignment')
        coeff = re.findall(r'(\d+a) ->\s*(\d+a)\s*:\s*([\d.]+)', lines)
        occ, vir, weight = max(coeff, key=lambda row: float(row[2]))
        weights.append(float(weight))
        pairs.append([occ, vir])
    return dict(reference=ref, excitation=exc.tolist(), residual=residual, pairs=pairs, cycles=cycles, stop=stop,
                weight=min(weights), gap=float(np.min(np.diff(np.sort(exc.reshape(2, 3)), axis=1))))


def collect(path):
    mols = {name: molecule(name) for name in MOLECULES}
    rows = {}
    for name, method, key, deck in inputs():
        rows.setdefault((name, method), {})[key] = _read(path/name/method/key, deck, method, key, mols[name])
    data = {}
    for name in MOLECULES:
        for scaling, mp in (('full', 'mp2'), ('scs', 'smp2')):
            pairs = rows[name, scaling]['center']['pairs']
            for method in (scaling, scaling+'-tight'):
                cis = rows[name, method]
                points, cycles = {}, {}
                for key, row in cis.items():
                    ref = rows[name, mp][key]
                    if row['pairs'] != pairs or abs(ref['reference']-row['reference']) > 1.e-10:
                        raise ValueError(f'{name}/{method}/{key}: root or reference changed')
                    points[key] = [ref['ground'], *row['excitation']]
                    cycles[key] = row['cycles']
                data[name+'/'+method] = dict(energies=points, pairs=pairs, cycles=cycles,
                                             stops=sorted({s for x in cis.values() for s in x['stop']}),
                                             min_gap=min(x['gap'] for x in cis.values()),
                                             min_weight=min(x['weight'] for x in cis.values()),
                                             max_printed_residual=max(x['residual'] for x in cis.values()))
    return dict(version='ORCA 7.0.0', units='Eh', steps=STEPS, geometry_step_bohr=GEOM_STEP,
                field_step_au=FIELD_STEP, columns=['ground', 'S1', 'S2', 'S3', 'T1', 'T2', 'T3'],
                cases=data)


def _slopes(row, label, h):
    e1, e2, e3, e4 = np.asarray([row['energies'][f'{label}-{j}'] for j in range(4)])
    outer, inner = (e4-e1)/(2*h), (e3-e2)/h
    return (4*inner-outer)/3


def compare(data=None, gpu=False, subset=()):
    """Compare total and excitation derivatives to independent ORCA energies."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    for name in MOLECULES:
        mol = molecule(name)
        for singlet in (True, False):
            prefix = name+('/s' if singlet else '/t')
            if subset and not any(k.startswith(prefix) for k in subset):
                continue
            roots = solve(mol, 'hf', singlet, True, gpu=gpu, window=(0, -1, -1, -1))
            for i in range(3):
                for scaling in ('full', 'scs'):
                    key = f'{name}/{"s" if singlet else "t"}{i+1}/{scaling}'
                    if subset and key not in subset:
                        continue
                    r = cis_d_grad.analyze(roots, state=i+1, scaling=DATA['scaling'][scaling],
                                           auxbasis='def2-svp-ri')
                    col = i+(1 if singlet else 4)
                    for suffix in ('', '-tight'):
                        row = data['cases'][name+'/'+scaling+suffix]
                        errors = {}
                        for prop, values in (
                                ('energy', np.asarray(row['energies']['center'])),
                                ('gradient', np.array([_slopes(row, f'g{j}', data['geometry_step_bohr'])
                                                       for j in range(3*mol.natm)])),
                                ('dipole', -np.array([_slopes(row, f'f{j}', data['field_step_au'])
                                                      for j in range(3)]))):
                            g, ex = values[..., 0], values[..., col]
                            ekey = 'excitation' if prop == 'energy' else 'excitation_'+prop
                            for label, expected in (('ground_'+prop, g), (ekey, ex), (prop, g+ex)):
                                errors[label] = float(np.max(abs(np.ravel(r[label])-np.ravel(expected))))
                        yield dict(name=key+suffix, **errors, min_abs_denominator=r['min_abs_denominator'],
                                   root_residual=r['root_residual'], orbital_residual=r['orbital_residual'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--collect', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    if args.write is not None:
        write(args.write)
    elif args.collect is not None:
        print(json.dumps(collect(args.collect), indent=2, allow_nan=False))
    else:
        for item in compare(gpu=args.gpu):
            print(json.dumps(item, allow_nan=False), flush=True)
