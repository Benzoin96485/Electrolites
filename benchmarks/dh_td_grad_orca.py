"""Double-hybrid gradients and permanent moments from ORCA 7 energy probes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .cis_d_grad_orca import STEPS, _array, _scalar, _slopes, molecule
from .dh_td import CONTROLS
from .dh_td_grad import AUXBASIS, solve
from .tda_hessian_orca import _probe_input
from electrolites import dh_td_grad

ARCHIVE = Path(__file__).with_name('data')/'dh_td_grad_orca7.json'
SCAN_ARCHIVE = ARCHIVE.with_name('dh_td_grad_steps_orca7.json')
NUCLEAR_STEP, FIELD_STEP = .001, .0002
SCAN_STEPS = (-4., -2., -.25, .25, 2., 4.)
SCAN_PROBES = {
    'water': (('WB2PLYP', 'td', ('g2', 'f1')), ('WB88PP86', 'td', ('g1', 'f1'))),
    'h2co': (('WB2PLYP', 'tda', ('f1',)),),
}
GRID_PROBES = {name: entries[:1] for name, entries in SCAN_PROBES.items()}
ALL = tuple([f'g{i}' for i in range(9)]+[f'f{i}' for i in range(3)])
PROBES = {
    'water': (
        ('B2PLYP', 'tda', ALL), ('B2PLYP', 'td', ALL),
        ('SCS/SOS-B2PLYP21', 'td', ALL), ('WB2PLYP', 'td', ALL),
        ('PBE-QIDH-ORCA7', 'tda', ('g1', 'f1')), ('SCS-PBE-QIDH', 'td', ('g1', 'f1')),
        ('WB2GP-PLYP', 'tda', ('g1', 'f1')), ('SCS-WPBEPP86', 'td', ('g1', 'f1')),
        ('WB88PP86', 'td', ('g1', 'f1')), ('SCS-RSX-QIDH', 'tda', ('g1', 'f1')),
    ),
    'h2co': (('B2PLYP', 'td', ('g9', 'f1')), ('WB2PLYP', 'tda', ('g9', 'f1'))),
}


def model_data(name, model):
    for family in ('global', 'nori'):
        data = CONTROLS[family]
        for parent, case in data['cases'][name].items():
            if model in case['tda']['excitation']:
                return family, parent, case['input'], data['scaling'][model]
    raise ValueError(model)


def deck(name, model, mode, *, ri=True):
    family, parent, text, _ = model_data(name, model)
    text = text.replace(parent.split('-ORCA7')[0], model.split('-ORCA7')[0])
    text = text.replace('  DCorr 0', '  DCorr 4' if family == 'global' else '  DCorr 1')
    text = text.replace('RTol 1.e-9', 'RTol 1.e-16').replace('ETol 1.e-12', 'ETol 1.e-15')
    text = text.replace('  TolG 1.e-9', '  Thresh 1e-14\n  TCut 1e-16\n  TolG 1.e-10')
    text = text.replace('TolErr 1.e-9', 'TolErr 1.e-10')
    text = text.replace('TolRMSP 1.e-9', 'TolRMSP 1.e-10').replace('TolMaxP 1.e-8', 'TolMaxP 1.e-9')
    if mode == 'td':
        text = text.replace('  TDA true', '  TDA false')
    if mode == 'ground':
        text = text.split('%tddft')[0]+'* xyz'+text.split('* xyz')[1]
    if ri:
        text = text.replace('%scf', '%mp2\n  RI true\nend\n%scf')
    return text


def label(name, model, mode):
    return '/'.join((name, model.replace('/', '_'), mode))


def inputs(scan=False, grid=None):
    probes = GRID_PROBES if grid else (SCAN_PROBES if scan else PROBES)
    for name, controls in probes.items():
        for model, mode, axes in controls:
            original = deck(name, model, mode)
            if grid is not None:
                original = original.replace('IntAcc 7', 'IntAcc '+grid[0])
                original = original.replace('IntAccXC 7', 'IntAccXC '+grid[1])
            yield name, model, mode, 'center', original
            for axis in axes:
                i = int(axis[1:])
                for j, scale in enumerate(SCAN_STEPS if scan else STEPS):
                    if axis[0] == 'g':
                        text = _probe_input(dict(input=original, axis=i), scale*NUCLEAR_STEP)
                    else:
                        field = ','.join(f'{scale*FIELD_STEP if k == i else 0.:.8f}' for k in range(3))
                        text = original.replace('%scf\n', f'%scf\n  EField {field}\n  EFieldOrigin 0,0,0\n')
                    yield name, model, mode, f'{axis}-{j}', text


def _bare(text):
    return re.sub(r'  DCorr [14]\n', '  DCorr 0\n', text)


def write(path, parent=None, *, scan=False, grid=None):
    for name, model, mode, key, text in inputs(scan, grid):
        for root, deck in ((path, text), (parent, _bare(text))):
            if root is not None:
                folder = root/label(name, model, mode)/key
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(deck)


def _reference(folder, text, mode, sc, *, ri=True):
    """Check one restricted or unrestricted hybrid and its MP2 energy."""
    out = (folder/'calc.out').read_text()
    prop = (folder/'calc.property.txt').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', out, re.M)
    if ((folder/'calc.inp').read_text() != text or not echo or echo[:-1] != text.splitlines()
            or '****END OF INPUT****' != echo[-1].strip() or 'Program Version 7.0.0' not in out
            or 'ORCA TERMINATED NORMALLY' not in out or 'SCF CONVERGED AFTER' not in out
            or _scalar(prop, 'Converged') != 'true'):
        raise ValueError(f'{folder}: input, version or SCF mismatch')
    if mode != 'ground':
        acc = re.findall(r'General Integration Accuracy\s+IntAcc\s+\.\.\. (\S+)', out)
        requested = re.findall(r'^  IntAcc(?:XC)? (\S+)', text, re.M)
        if len(acc) != 2 or list(map(float, acc)) != list(map(float, requested)):
            raise ValueError(f'{folder}: incorrect SCF or response grid')
    if ' EField ' in text:
        field = np.fromstring(text.split(' EField ')[1].splitlines()[0], sep=',')
        v, origin = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', out)[0]
        if not np.array_equal(np.fromstring(v, sep=' '), field) or list(map(float, origin.split())) != [0.]*3:
            raise ValueError(f'{folder}: unexpected electric field')
    mp = prop.split('$MP2_Energies\n')[1].split('$End')[0]
    ref, corr, ground = [_array(mp, k).item() for k in ('refEnergy', 'corrEnergy', 'totalEnergy')]
    printed = float(re.search(r'^Total Energy\s*:\s*([-\d.]+) Eh', out, re.M)[1])
    prefactor = float(re.search(r'Overall scaling of the MP2 energy\s+[.]+\s+(\S+)', out)[1])
    factors = re.findall(r'Scaling for (?:aa/bb|ab) pairs\s+[.]+\s+(\S+)', out)
    actual = np.asarray(list(map(float, factors)) if factors else [1., 1.])*prefactor
    if (('RI-MP2 CORRELATION ENERGY' in out) != ri or 'MP2 CORRELATION ENERGY' not in out
            or abs(ground-ref-corr) > 1.e-11 or abs(ref-printed) > 1.e-10
            or not np.allclose(actual, sc[:2], rtol=0., atol=1.e-8)):
        raise ValueError(f'{folder}: incorrect ground-state correlation {actual}')
    if mode == 'ground':
        if '$CIS_Energies' in prop or abs(float(_scalar(prop, 'FinalEnergy'))-ground) > 1.e-10:
            raise ValueError(f'{folder}: inconsistent MP2 ground energy')
    return out, prop, ref, corr, actual


def _read(folder, text, model, mode, family, sc, mol, *, ri=True):
    """Read both MP2 and CIS property blocks. CIS.e0 is the hybrid energy."""
    out, prop, ref, corr, actual = _reference(folder, text, mode, sc, ri=ri)
    if mode == 'ground':
        return dict(energies=[ref, corr], scaling=actual.tolist())
    blocks = out.split('*** DAVIDSON DONE ***')[:-1]
    stops = re.findall(r'CONVERGENCE OF (RESIDUAL NORM|ENERGIES) REACHED', out)
    limits = re.findall(r'Convergence tolerance for the (?:residual|energies) +[.]+ +(\S+)', out)
    if (len(blocks) != 2 or len(stops) != 2 or list(map(float, limits)) != [1.e-16, 1.e-15]*2
            or any(f'CONVERGENCE OF {s} REACHED' not in b for s, b in zip(stops, blocks))):
        raise ValueError(f'{folder}: incomplete Davidson solve')
    cycles = [block.count('Maximum residual norm') for block in blocks]
    td = prop.split('$CIS_Energies\n')[1].split('$End')[0]
    exc = _array(td, 'totalEnergy')-ref
    mult = _array(td, 'Mult')
    no = mol.nelectron//2
    windows = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', out)
    bare = '  DCorr 0\n' in text
    dcorr = '0' if bare else ('4' if family == 'global' else '1')
    if (abs(float(_scalar(td, 'e0'))-ref) > 1.e-11 or not np.isfinite(exc).all()
            or [tuple(map(int, v)) for v in windows] != [(0, no-1, no, mol.nao-1)]
            or _scalar(td, 'mode') != ('TDA' if mode == 'tda' else 'TD-DFT')
            or _scalar(td, 'dCorr') != dcorr
            or not np.array_equal(mult, [1]*3+[3]*3)
            or not np.array_equal(_array(td, 'Root'), [0, 1, 2]*2)
            or out.count('DOUBLES CORRECTION') != (0 if bare else 2)):
        raise ValueError(f'{folder}: incompatible response or selection')
    if model.startswith(('SCS', 'SOS')):
        scales = re.findall(r'CTss\s+CTos\s+CUss\s+CUos\s*\n\s*([\d. ]+)', out)
        values = [list(map(float, x.split())) for x in scales]
    else:
        values = [[float(x)]*4 for x in re.findall(r'The \(D\) correction will be scaled by\s+(\S+)', out)]
    if values != ([] if bare else [sc]*2):
        raise ValueError(f'{folder}: incorrect spin scales {values}')
    pattern = (r'^STATE\s+\d+:\s+E=\s+([\d.]+) au.*Mult (\d+)'
               r'\s*\n((?:[ \t]*\d+a ->[ \t]*\d+a[ \t]*:[ \t]*[\d.]+.*\n)+)')
    states = re.findall(pattern, out, re.M)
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
    points = re.findall(r'Total number of grid points\s+\.\.\.\s+(\d+)', out)
    return dict(energies=[ref, corr, *exc.tolist()], pairs=pairs, cycles=cycles, stops=stops,
                points=list(map(int, points)),
                weight=min(weights), gap=float(np.min(np.diff(np.sort(exc.reshape(2, 3)), axis=1))))


def defaults(path, *, write_only=False):
    """Probe default NoRI keywords with and without both excited-state drivers."""
    cases = {}
    mol = molecule('water')
    for family in ('global', 'nori'):
        for model, scale in CONTROLS[family]['scaling'].items():
            rows = {}
            for mode in ('ground', 'tda', 'td'):
                folder = path/model.replace('/', '_')/mode
                text = deck('water', model, mode, ri=False)
                if write_only:
                    folder.mkdir(parents=True)
                    (folder/'calc.inp').write_text(text)
                else:
                    rows[mode] = _read(folder, text, model, mode, family, scale, mol, ri=False)
            if write_only:
                continue
            data = rows['ground']
            for mode in ('tda', 'td'):
                r = rows[mode]
                if np.max(abs(np.subtract(r['energies'][:2], data['energies']))) > 1.e-10:
                    raise ValueError(f'{model}: ground energy depends on requested response')
                data[mode] = r['energies'][2:]
            cases[model] = data
    return dict(version='ORCA 7.0.0', units='Eh', columns=['rks', 'mp2'], cases=cases)


def collect(path, parent=None, *, scan=False, grid=None):
    mols = {k: molecule(k) for k in PROBES}
    rows = {}
    for name, model, mode, key, text in inputs(scan, grid):
        case = label(name, model, mode)
        family, _, _, sc = model_data(name, model)
        row = _read(path/case/key, text, model, mode, family, sc, mols[name])
        if parent is not None:
            base = _read(parent/case/key, _bare(text), model, mode, family, sc, mols[name])
            if (row['pairs'] != base['pairs']
                    or np.max(abs(np.subtract(row['energies'][:2], base['energies'][:2]))) > 1.e-10):
                raise ValueError(f'{case}/{key}: reference or dominant pair changed with DCorr')
            row['energies'].extend(base['energies'][2:])
            row['bare_gap'] = base['gap']
        rows.setdefault(case, {})[key] = row
    data = {}
    for case, points in rows.items():
        pairs = points['center']['pairs']
        if not all(r['pairs'] == pairs for r in points.values()):
            raise ValueError(f'{case}: dominant orbital pair changed')
        data[case] = dict(energies={k: v['energies'] for k, v in points.items()}, pairs=pairs,
                          cycles={k: v['cycles'] for k, v in points.items()},
                          stops=sorted({s for v in points.values() for s in v['stops']}),
                          min_weight=min(v['weight'] for v in points.values()),
                          min_gap=min(v['gap'] for v in points.values()))
        if grid:
            data[case]['points'] = points['center']['points']
        if parent is not None:
            data[case]['min_parent_gap'] = min(v['bare_gap'] for v in points.values())
    roots = ['S1', 'S2', 'S3', 'T1', 'T2', 'T3']
    columns = ['rks', 'mp2', *roots]
    if parent is not None:
        columns.extend('parent_'+s for s in roots)
    return dict(version='ORCA 7.0.0', units='Eh', steps=SCAN_STEPS if scan else STEPS,
                nuclear_step_bohr=NUCLEAR_STEP, field_step_au=FIELD_STEP, columns=columns, cases=data)


def slopes(cases=(), roots=()):
    """Scan the ORCA-only total slopes at five nuclear or field step sizes."""
    main, extra = (json.loads(f.read_text()) for f in (ARCHIVE, SCAN_ARCHIVE))
    for name, entries in SCAN_PROBES.items():
        for model, mode, axes in entries:
            case = label(name, model, mode)
            if cases and case not in cases:
                continue
            a, b = [p['cases'][case] for p in (main, extra)]
            if (a['pairs'] != b['pairs'] or
                    np.max(abs(np.subtract(a['energies']['center'][:8], b['energies']['center']))) > 1.e-9):
                raise ValueError(f'{case}: scan does not reproduce its reference')
            for axis in axes:
                field = axis.startswith('f')
                h = main['field_step_au' if field else 'nuclear_step_bohr']
                values = {x: np.asarray(row['energies'][f'{axis}-{i}'][:8])
                          for data, row in ((main, a), (extra, b)) for i, x in enumerate(data['steps'])}
                steps = sorted(x for x in values if x > 0)
                d = np.array([(values[x]-values[-x])/(2*x*h) for x in steps])
                d *= -1 if field else 1
                for i, col in enumerate(main['columns'][2:8], 2):
                    if roots and col.lower() not in roots:
                        continue
                    total = d[:, 0]+d[:, 1]+d[:, i]
                    yield dict(case=case, state=col.lower(), axis=axis,
                               steps=[h*x for x in steps], slopes=total.tolist(),
                               extrapolated=((4*total[:-1]-total[1:])/3).tolist())


def compare(data=None, *, gpu=False, level=3, cases=(), roots=(), projection='x+y', conventional=False,
            parts=False):
    """Recalculate analytic derivatives on a chosen independent PySCF grid."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    if parts and 'parent_S1' not in data['columns']:
        raise ValueError('need matched --parent data for component errors')
    for name, controls in PROBES.items():
        for model, mode, axes in controls:
            case = label(name, model, mode)
            if cases and case not in cases:
                continue
            row = data['cases'][case]
            family = model_data(name, model)[0]
            operator = 'orca7-nori' if family == 'nori' and not conventional else 'coulomb'
            for singlet in (True, False):
                spin = 's' if singlet else 't'
                selected = [i for i in (1, 2, 3) if not roots or spin+str(i) in roots]
                if not selected:
                    continue
                td = solve(molecule(name), model, mode == 'tda', singlet, level=level, gpu=gpu)
                ground_parts = None
                for state in selected:
                    r = dh_td_grad.analyze(td, model, state, auxbasis=AUXBASIS, doubles=operator,
                                           projection=projection, decompose=parts or ground_parts is None)
                    if ground_parts is None:
                        ground_parts = {k: r['parts'][k] for k in ('rks', 'mp2')}
                    column = state+(1 if singlet else 4)
                    by_axis = {}
                    for axis in ('center', *axes):
                        if axis == 'center':
                            ref = np.array(row['energies'][axis])
                            k, i = 'energy', 0
                        elif axis[0] == 'g':
                            ref = _slopes(row, axis, data['nuclear_step_bohr'])
                            k, i = 'gradient', int(axis[1:])
                        else:
                            ref = -_slopes(row, axis, data['field_step_au'])
                            k, i = 'dipole', int(axis[1:])
                        rks, mp2, exc = ref[0], ref[1], ref[column]
                        ekey = 'excitation' if k == 'energy' else 'excitation_'+k
                        values = {'rks': (ground_parts['rks'][k], rks), 'mp2': (ground_parts['mp2'][k], mp2),
                                  'ground': (r['ground_'+k], rks+mp2), 'excitation': (r[ekey], exc),
                                  'total': (r[k], rks+mp2+exc)}
                        if parts:
                            base = ref[column+6]
                            values.update(uncorrected=(r['parts']['uncorrected'][k], base),
                                          correction=(r['parts']['correction'][k], exc-base))
                        by_axis[axis] = {key: float(np.ravel(actual)[i]-expected)
                                         for key, (actual, expected) in values.items()}
                    yield dict(case=case, state=spin+str(state), grid_level=level, gpu=gpu,
                               projection=projection, doubles=operator, errors=by_axis,
                               root_gap=r['root_gap'], root_residual=r['root_residual'],
                               response_residual=r['response_residual'], orbital_residual=r['orbital_residual'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument('--write', type=Path)
    command.add_argument('--collect', type=Path)
    command.add_argument('--write-grids', type=Path)
    command.add_argument('--collect-grids', type=Path)
    command.add_argument('--write-defaults', type=Path)
    command.add_argument('--collect-defaults', type=Path)
    parser.add_argument('--parent', type=Path, help='Also write/collect matched DCorr 0 controls here')
    parser.add_argument('--scan', action='store_true', help='Additional step sizes or offline ORCA slopes')
    parser.add_argument('--parts', action='store_true', help='Report parent and correction errors')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--root', action='append', default=[])
    parser.add_argument('--projection', choices=['x', 'x+y'], default='x+y')
    parser.add_argument('--coulomb', action='store_true', help='Compare Coulomb doubles also for LC controls')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.parent is not None and (args.write or args.collect) in (None, args.parent):
        parser.error('use --parent together with --write or --collect and supply separate directories')
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    grid_pairs = ('78', '87', '88')
    if args.write_grids is not None:
        for pair in grid_pairs:
            write(args.write_grids/pair, grid=pair)
    elif args.collect_grids is not None:
        grids = {q: collect(args.collect_grids/q, grid=q) for q in grid_pairs}
        print(json.dumps(grids, indent=2, allow_nan=False))
    elif args.write_defaults is not None:
        defaults(args.write_defaults, write_only=True)
    elif args.collect_defaults is not None:
        print(json.dumps(defaults(args.collect_defaults), indent=2, allow_nan=False))
    elif args.write is not None:
        write(args.write, args.parent, scan=args.scan)
    elif args.collect is not None:
        print(json.dumps(collect(args.collect, args.parent, scan=args.scan), indent=2, allow_nan=False))
    elif args.scan:
        for item in slopes(args.cases, args.root):
            print(json.dumps(item, allow_nan=False))
    else:
        for item in compare(level=args.level, gpu=args.gpu, cases=args.cases, roots=args.root,
                            projection=args.projection, conventional=args.coulomb, parts=args.parts):
            print(json.dumps(item, allow_nan=False), flush=True)
