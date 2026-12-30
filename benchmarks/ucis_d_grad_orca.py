"""ORCA 7.0.0 UHF RI-MP2 and DCorr 4 energies for gradient and dipole checks."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .cis_d_grad_orca import FIELD_STEP, GEOM_STEP, STEPS, _array, _scalar, _slopes
from .ucis_d import SCALING, deck, molecule
from .ucis_d_grad import AUXBASIS, solve
from electrolites import ucis_d_grad

ARCHIVE = Path(__file__).with_name('data')/'ucis_d_grad_orca7.json'
ENERGY_ARCHIVE = ARCHIVE.with_name('ucis_d_grad_energy_orca7.json')
MOLECULES = ('nh2', 'ch2')
METHODS = ('full', 'scs', 'mp2', 'smp2', 'bare', 'loose')
CHANNELS = ('ctss', 'ctos', 'cuss', 'cuos')
MP2 = {'mp2': 'full', 'smp2': 'scs', 'pss': 'ctss', 'pos': 'ctos'}


def base(name, method, *, energy_check=False):
    text = deck(name, method if method in SCALING else 'full')
    text = text.replace('  TolG 1.e-9', '  Thresh 1e-14\n  TCut 1e-16\n  TolG 1.e-10')
    text = text.replace('  TolErr 1.e-9', '  TolErr 1.e-11\n  TolRMSP 1.e-11\n  TolMaxP 1.e-10')
    if not energy_check:
        text = text.replace('! UHF ', '! UHF TRAH ')
        text = text.replace('%scf\n', '%scf\n  ConvCheckMode 0\n')
    if method == 'bare':
        text = text.replace('DCorr 4', 'DCorr 0')
    if method == 'loose':
        return text.replace('RTol 1.e-9', 'RTol 1.e-10')
    if method not in MP2:
        return text.replace('RTol 1.e-9', 'RTol 1.e-16').replace('ETol 1.e-12', 'ETol 1.e-15')
    text = text.split('%cis')[0].replace('! UHF ', '! UHF RI-MP2 ') + '* xyz '+text.split('* xyz ')[1]
    if method != 'mp2':
        pt, ps = SCALING[MP2[method]][:2]
        text = text.replace(' RI-MP2 ', ' RI-SCS-MP2 ')
        text = text.replace('%scf\n', f'%mp2\n  Ps {ps:g}\n  Pt {pt:g}\nend\n%scf\n')
        text = text.replace('  Pt 0.333', '  Pt .333')
    return text


def inputs(energy_check=False):
    methods = METHODS if energy_check else METHODS+CHANNELS+('pss', 'pos')
    for name in MOLECULES:
        mol = molecule(name)
        for method in methods:
            text = base(name, method, energy_check=energy_check)
            yield name, method, 'center', text
            header = f'* xyz 0 {mol.spin+1}\n'
            head, coords = text.split(header)
            for axis in range(3*mol.natm):
                i, k = divmod(axis, 3)
                for j, r in enumerate(STEPS):
                    lines = coords.splitlines()
                    row = lines[i].split()
                    row[1+k] = f'{float(row[1+k])+r*GEOM_STEP*.529177210903:.14f}'
                    lines[i] = ' '.join(row)
                    yield name, method, f'g{axis}-{j}', head+header+'\n'.join(lines)+'\n'
            for axis in range(3):
                for j, r in enumerate(STEPS):
                    field = ','.join(f'{r*FIELD_STEP if i == axis else 0.:.8f}' for i in range(3))
                    probe = text.replace('%scf\n', f'%scf\n  EField {field}\n  EFieldOrigin 0,0,0\n')
                    yield name, method, f'f{axis}-{j}', probe


def write(path, energy_check=False):
    for name, method, label, text in inputs(energy_check):
        folder = path/name/method/label
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(text)


def _read(folder, inp, method, label, mol):
    from .cis_d_grad_orca import _ground, _header
    text, prop, ground = _header(folder, inp, label)
    if not re.search(r'Hartree-Fock type\s+HFTyp\s+[.]+\s+UHF', text):
        raise ValueError(f'{folder}: expected a UHF reference')
    expected = [(0, n-1, n, mol.nao-1) for n in mol.nelec]
    trah = ' TRAH ' in inp
    criterion = 'All-Criteria' if 'ConvCheckMode 0' in inp else 'Total+1el-Energy'
    if (not re.search(r'ConvCheckMode\s+[.]+\s+'+re.escape(criterion), text)
            or bool(re.search(r'CNVTRAH\s+[.]+\s+on', text)) != trah):
        raise ValueError(f'{folder}: incorrect SCF solver or convergence test')
    orbital = float(re.search(r'Last Orbital Gradient\s+[.]+\s+(\S+)', text)[1])
    if not np.isfinite(orbital):
        raise ValueError(f'{folder}: nonfinite UHF orbital gradient')
    if method in MP2:
        win = re.findall(r'Operator \d+\s+- window\s+[.]+\s+\(\s*(\d+)-\s*(\d+)\)x'
                         r'\(\s*(\d+)-\s*(\d+)\)', text)
        scale = re.findall(r'Scaling for (?:aa/bb|ab) pairs\s+[.]+\s+(\S+)', text)
        if ([tuple(map(int, x)) for x in win] != expected
                or list(map(float, scale)) != (SCALING[MP2[method]][:2] if method != 'mp2' else [])):
            raise ValueError(f'{folder}: inconsistent MP2 window or scaling')
        return dict(orbital=orbital, **_ground(folder, text, prop, ground))

    win = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', text)
    rt, et = (1.e-10, 1.e-12) if method == 'loose' else (1.e-16, 1.e-15)
    limits = re.findall(r'Convergence tolerance for the (?:residual|energies) +[.]+ +(\S+)', text)
    norms = re.findall(r'Maximum residual norm\s*:\s+(\S+)', text)
    stop = re.findall(r'CONVERGENCE OF (RESIDUAL NORM|ENERGIES) REACHED', text)
    if (text.count('*** DAVIDSON DONE ***') != 1 or len(stop) != 1 or not norms
            or list(map(float, limits)) != [rt, et] or float(norms[-1]) > rt+5.1e-13):
        raise ValueError(f'{folder}: incomplete Davidson solve')
    block = prop.split('$CIS_Energies\n')[1].split('$End')[0]
    ref = float(_scalar(block, 'e0'))
    exc = _array(block, 'totalEnergy')-ref
    # The property-file block uses the reference multiplicity. Printed
    # state labels reflect the separate <S^2> diagnostics of the CIS vectors.
    mult, roots = _array(block, 'Mult'), _array(block, 'Root')
    scaled = method in ('scs', *CHANNELS)
    if (abs(ref-ground) > 1.e-10 or [tuple(map(int, x)) for x in win] != expected
            or _scalar(block, 'mode') != 'CIS'
            or _scalar(block, 'dCorr') != ('0' if method == 'bare' else '4')
            or not np.array_equal(mult, [mol.spin+1]*3) or not np.array_equal(roots, [0, 1, 2])
            or text.count('DOUBLES CORRECTION') != int(method != 'bare')
            or text.count('SCS DOUBLES CORRECTION') != int(scaled)):
        raise ValueError(f'{folder}: incorrect CIS(D) block or window')
    scales = re.findall(r'CTss\s+CTos\s+CUss\s+CUos\s*\n\s*([\d. ]+)', text)
    if [list(map(float, x.split())) for x in scales] != ([SCALING[method]] if scaled else []):
        raise ValueError(f'{folder}: incorrect response scaling parameters')
    weights, pairs, s2, labels = _states(folder, text, exc)
    return dict(orbital=orbital, reference=ref, excitation=exc.tolist(), residual=float(norms[-1]), pairs=pairs,
                cycles=len(norms), stop=stop[0], weight=min(weights), s2=s2, labels=labels,
                gap=float(np.min(np.diff(np.sort(exc)))))


def _states(folder, text, exc):
    """Verify state order and read dominant pairs in one UHF or UKS block."""
    pattern = (r'^STATE\s+(\d+):\s+E=\s+([\d.]+) au.*<S\*\*2> =\s+([\d.]+) Mult (\d+)'
               r'\s*\n((?:[ \t]*\d+[ab] ->[ \t]*\d+[ab][ \t]*:[ \t]*[\d.]+.*\n)+)')
    states = re.findall(pattern, text, re.M)
    if len(states) != 3:
        raise ValueError(f'{folder}: missing state coefficients')
    weights, pairs, s2, labels = [], [], [], []
    for i, (root, energy, spin, mult, lines) in enumerate(states):
        if int(root) != i+1 or abs(exc[i]-float(energy)) > 5.1e-7:
            raise ValueError(f'{folder}: inconsistent state order')
        coeff = re.findall(r'(\d+[ab]) ->\s*(\d+[ab])\s*:\s*([\d.]+)', lines)
        occ, vir, weight = max(coeff, key=lambda row: float(row[2]))
        weights.append(float(weight))
        pairs.append([occ, vir])
        s2.append(float(spin))
        labels.append(int(mult))
    return weights, pairs, s2, labels


def collect(path, energy_check=False):
    mols = {name: molecule(name) for name in MOLECULES}
    rows = {}
    for name, method, key, inp in inputs(energy_check):
        folder = path/name/method/key
        rows.setdefault((name, method), {})[key] = _read(folder, inp, method, key, mols[name])
    cases = {}
    modes = ('bare', 'full', 'scs', 'loose') + (() if energy_check else CHANNELS)
    ground = ('mp2', 'smp2') if energy_check else tuple(MP2)
    for name in MOLECULES:
        center = rows[name, 'bare']['center']
        points, hist = {}, {}
        for label, mp in rows[name, 'mp2'].items():
            energies = [mp['reference']]
            for method in ground:
                row = rows[name, method][label]
                if abs(mp['reference']-row['reference']) > 1.e-10:
                    raise ValueError(f'{name}/{label}: inconsistent UHF references')
                energies.append(row['ground'])
            for method in modes:
                row = rows[name, method][label]
                if (abs(row['reference']-mp['reference']) > 1.e-10 or row['pairs'] != center['pairs']
                        or row['labels'] != center['labels']
                        or np.max(abs(np.subtract(row['s2'], center['s2']))) > .01):
                    raise ValueError(f'{name}/{method}/{label}: root or reference changed')
                energies.extend(row['excitation'])
            points[label] = energies
        for method in modes:
            block = rows[name, method]
            hist[method] = dict(cycles={k: x['cycles'] for k, x in block.items()},
                                stops=sorted({x['stop'] for x in block.values()}),
                                min_gap=min(x['gap'] for x in block.values()),
                                min_weight=min(x['weight'] for x in block.values()),
                                max_printed_residual=max(x['residual'] for x in block.values()))
        cases[name] = dict(energies=points, pairs=center['pairs'], printed_mult=center['labels'],
                           s2=center['s2'], diagnostics=hist)
        cases[name]['orbital_gradient'] = {
            k: max(rows[name, m][k]['orbital'] for m in ground+modes) for k in points}
    columns = ['UHF', *ground] + [f'{mode}{i}' for mode in modes for i in (1, 2, 3)]
    return dict(version='ORCA 7.0.0', units='Eh', energy_check=energy_check, steps=STEPS,
                geometry_step_bohr=GEOM_STEP,
                field_step_au=FIELD_STEP, columns=columns, cases=cases)


def scf_controls(path, write_only=False):
    """Vary only the SCF controls on two sensitive directions and the center."""
    mols, cases = {name: molecule(name) for name in MOLECULES}, {}
    for name, method, key, text in inputs(energy_check=True):
        if method != 'full' or key.split('-')[0] not in ('g1', 'f0', 'center'):
            continue
        all_checks = text.replace('%scf\n', '%scf\n  ConvCheckMode 0\n')
        controls = {name: all_checks}
        if name == 'nh2':
            controls.update(tx=all_checks.replace('ConvCheckMode 0', 'ConvCheckMode 0\n  TolX 1.e-11'),
                            diis=all_checks.replace('! UHF', '! UHF NoSOSCF'),
                            trah=all_checks.replace('! UHF', '! UHF TRAH'))
        for label, inp in controls.items():
            folder = path/label/key
            if write_only:
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(inp)
            else:
                row = _read(folder, inp, method, key, mols[name])
                block = cases.setdefault(label, dict(molecule=name, energies={}, orbital_gradient={}))
                block['energies'][key] = row['excitation']
                block['orbital_gradient'][key] = row['orbital']
    return dict(version='ORCA 7.0.0', units='Eh', steps=STEPS, geometry_step_bohr=GEOM_STEP,
                field_step_au=FIELD_STEP, cases=cases)


ORDER = ('total', 'ground', 'excitation', 'uhf', 'mp2', 'cis', 'correction')


def _parts(values, columns, state, mode):
    row = dict(zip(columns, values))
    ref = row['UHF']
    key = dict(full='mp2', loose='mp2', scs='smp2', ctss='pss', ctos='pos')
    ground = row[key.get(mode, 'UHF')]
    bare, exc = row[f'bare{state}'], row[f'{mode}{state}']
    return np.array([ground+exc, ground, exc, ref, ground-ref, bare, exc-bare])


def compare(data=None, gpu=False, *, states=(1, 2, 3)):
    """Compare each total and all six constituents with independent energy slopes."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    for name, row in data['cases'].items():
        mol = molecule(name)
        td = solve(mol, gpu=gpu)
        g = [_slopes(row, f'g{i}', GEOM_STEP) for i in range(mol.natm*3)]
        d = [-_slopes(row, f'f{i}', FIELD_STEP) for i in range(3)]
        center = np.array(row['energies']['center'])
        for state in states:
            for tag in (('full', 'scs') if data['energy_check'] else SCALING):
                r = ucis_d_grad.analyze(td, state, scaling=SCALING[tag], auxbasis=AUXBASIS,
                                        decompose=True)
                if abs(row['s2'][state-1]-r['s2']) > 5.e-6:
                    raise ValueError(f'{name}/{tag}/{state}: inconsistent spin diagnostics')
                values = {}
                for key in ('energy', 'gradient', 'dipole'):
                    diff = r['excitation'] if key == 'energy' else r['excitation_'+key]
                    parts = [r[key], r['ground_'+key], diff]
                    parts.extend(r['parts'][p][key] for p in ORDER[3:])
                    values[key] = np.asarray(parts).reshape(len(ORDER), -1)
                for mode in (('full', 'loose') if tag == 'full' else (tag,)):
                    errors = {}
                    for key, samples in (('energy', [center]), ('gradient', g), ('dipole', d)):
                        slopes = np.array([_parts(v, data['columns'], state, mode) for v in samples])
                        errors[key] = (values[key]-slopes.T).tolist()
                    yield dict(case=f'{name}/{mode}/{state}', backend=r['backend'], s2=r['s2'],
                               order=ORDER, errors=errors, energy=r['energy'],
                               gradient=r['gradient'].tolist(), dipole=r['dipole'].tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--collect', type=Path)
    mode.add_argument('--write-scf', type=Path)
    mode.add_argument('--collect-scf', type=Path)
    parser.add_argument('--energy-check', action='store_true',
                        help='Use the default SCF energy check and omit the single-channel inputs')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    if args.write_scf is not None:
        scf_controls(args.write_scf, write_only=True)
    elif args.collect_scf is not None:
        print(json.dumps(scf_controls(args.collect_scf), indent=2, allow_nan=False))
    elif args.write is not None:
        write(args.write, args.energy_check)
    elif args.collect is not None:
        print(json.dumps(collect(args.collect, args.energy_check), indent=2, allow_nan=False))
    else:
        data = json.loads(ENERGY_ARCHIVE.read_text()) if args.energy_check else None
        for item in compare(data, gpu=args.gpu):
            print(json.dumps(item, allow_nan=False), flush=True)
