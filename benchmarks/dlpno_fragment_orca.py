"""Native ORCA 7 controls for the multi-level MP2 gradient.

Use a new work directory. A failed native calculation is part of the
diagnostic and is recorded separately from successful energy-only jobs.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data.nist import BOHR

from benchmarks.dlpno_fragment_gradient import (
    CONVERGENCE, HELIUM, MIX, TAIL, TRIMER, WATER_H2, problem, solve,
)
from electrolites.isc.orca_io import read_engrad


OTHER = '{1 2} {1 3} {2 2} {2 3} {3 3}'
RULES = {'rhf': '', 'single': 'HFFragInter {* *}', 'wildcard': 'HFFragInter {* *}',
         'full': 'HFFragInter '+OTHER+' {1 1}', 'bypass': 'HFFragInter '+OTHER,
         'uniform': 'NormalPNOFragInter {* *}',
         'coeff': 'TCutC 1e-12\n NormalPNOFragInter {* *}',
         'fit': 'TCutMKN 1e-12\n NormalPNOFragInter {* *}',
         'domains': '''CustomFragInter
   FragPairs {* *}
   TCutDO 1e-12
   TCutPNO 1e-8
 end''',
         'mix': '''TightPNOFragInter {1 1} {1 2}
 HFFragInter {3 3}
 CustomFragInter
   FragPairs {1 3}
   TCutDOij 0.5
   TCutPre 0.1
 end'''}
_DENSE = '''TCutC 1e-12
 TCutDO 1e-12
 TCutMKN 1e-12
 TCutPNO 1e-12
 TCutPre 1e-12
 TCutDOij 1e-12
 FCut 1e-12'''
RULES['dense'] = _DENSE+'''
 CustomFragInter
   FragPairs {* *}
   TCutDO 1e-12
   TCutPNO 1e-12
 end'''
RULES['dense_mix'] = _DENSE+'''
 HFFragInter {3 3}
 CustomFragInter
   FragPairs {1 1} {1 2}
   TCutDO 1e-12
   TCutPNO 1e-10
 end
 CustomFragInter
   FragPairs {1 3}
   TCutDOij 0.5
   TCutPre 0.1
 end'''


def deck(geometry, mode):
    if geometry == 'h6':
        atoms, labels = TRIMER, (1, 1, 2, 2, 3, 3)
    elif geometry == 'helium':
        atoms, labels = HELIUM, (1, 2, 2, 3, 3)
    elif geometry == 'water':
        atoms, labels = WATER_H2+'; He .39 .19 5.38', (1, 1, 1, 2, 2, 3)
    else:
        raise ValueError(geometry)
    rule = RULES[mode] if mode != 'rhf' else None
    return _input(atoms, labels, 'RHF', 1, rule, gradient=mode != 'single')


def _input(atoms, labels, reference, multiplicity, rule, *, gradient):
    keywords = f'! {reference} NoFrozenCore VeryTightSCF NoRI NoCOSX NoAutoStart NoSym def2-SVP'
    if rule is not None:
        keywords += ' DLPNO-MP2 NormalPNO def2-SVP/C'
    if gradient:
        keywords += ' EnGrad'
    lines = [keywords, '%maxcore 2800']
    if rule is not None:
        lines.append('%mp2')
        if rule:
            lines.append(' '+rule)
        lines.append('end')
    lines.append(f'* xyz 0 {multiplicity}')
    for atom, f in zip(atoms.split(';'), labels, strict=True):
        symbol, xyz = atom.strip().split(' ', 1)
        lines.append(f'{symbol}({f}) {xyz}')
    return '\n'.join(lines+['*', ''])


def _run(path, executable, text):
    if executable is not None:
        path.mkdir()
        (path/'test.inp').write_text(text)
        with (path/'test.out').open('w') as out:
            p = subprocess.run([str(executable), 'test.inp'], cwd=path,
                               stdout=out, stderr=subprocess.STDOUT)
        (path/'returncode').write_text(str(p.returncode)+'\n')


def open_controls(root, executable):
    """Isolate the open-shell gradient and fragment restrictions."""
    root.mkdir(parents=True, exist_ok=False)
    atoms, labels = TRIMER.rsplit(';', 1)[0], (1, 1, 2, 2, 3)
    for reference in ('ROHF', 'UHF'):
        for mode, rule in (('plain', ''), ('uniform', RULES['uniform']),
                           ('mixed', 'TightPNOFragInter {1 2}')):
            for task in ('energy', 'grad'):
                text = _input(atoms, labels, reference, 2, rule, gradient=task == 'grad')
                _run(root / f'{reference}-{mode}-{task}', executable, text)


def native(root, executable):
    root.mkdir(parents=True, exist_ok=False)
    for geometry in ('h6', 'water'):
        for mode in RULES:
            if geometry == 'water' and mode not in ('rhf', 'single', 'full', 'wildcard', 'bypass'):
                continue
            _run(root / f'{geometry}-{mode}', executable, deck(geometry, mode))


def _match(pattern, output, convert=float):
    result = re.findall(pattern, output)
    return convert(result[-1]) if result else None


def result(path):
    out = (path/'test.out').read_text(errors='replace')
    row = dict(version=_match(r'Program Version\s+(\S+)', out, str),
               normal='ORCA TERMINATED NORMALLY' in out,
               energy=_match(r'FINAL SINGLE POINT ENERGY\s+([-.\d]+)', out),
               correlation=_match(r'DLPNO-MP2 CORRELATION ENERGY:\s+([-.\d]+)', out),
               pairs=_match(r'Number of orbital pairs included:\s+(\d+)', out, int),
               file=_match(r'Filename:\s+(\S+)', out, str))
    row['map_sizes'] = {key: float(value) for key, value in re.findall(
        r'Average number of (\w+)\s+per pair\s+([.\d]+)', out)}
    if (path/'returncode').exists():
        row['returncode'] = int((path/'returncode').read_text())
    if row['normal'] and (path/'test.engrad').exists():
        row['gradient'] = read_engrad(path/'test.engrad')['gradient'].tolist()
    return row


def response_check(root, executable, mode, row, g):
    # Measure the worst component of the default discrepancy. Hold the
    # coordinate fixed when changing the native response tolerance.
    path = root / ('h6-'+mode)
    atom, axis = np.unravel_index(np.argmax(abs(g-row['gradient'])), g.shape)
    text = (path/'test.inp').read_text()
    tight = text.replace('%mp2', '%method Z_Tol 1e-10 end\n%mp2\n ZLoc_Tol 1e-10')
    _run(path/'tight_z', executable, tight)
    refined = result(path/'tight_z')
    gt = np.asarray(refined['gradient'])
    steps = (1e-3, 5e-4)
    fd = []
    for h in steps:
        energies = []
        for sign in (1, -1):
            sub = path / f'fd_{sign*h:+.5f}'
            lines = text.replace(' EnGrad', '').splitlines()
            line = lines.index('* xyz 0 1')+1+atom
            coords = lines[line].split()
            coords[1+axis] = f'{float(coords[1+axis])+sign*h*BOHR:.15f}'
            lines[line] = ' '.join(coords)
            _run(sub, executable, '\n'.join(lines)+'\n')
            displaced = result(sub)
            if not displaced['normal'] or any(displaced[k] != row[k] for k in ('pairs', 'map_sizes')):
                raise RuntimeError(f'Failed native run or changed printed pair statistics at {sub}')
            energies.append(displaced['energy'])
        fd.append((energies[0]-energies[1])/(2*h))
    row['response'] = dict(index=[int(atom), int(axis)], default=row['gradient'][atom][axis],
                           tight=float(gt[atom, axis]), local=float(g[atom, axis]),
                           tight_max_error=float(np.max(abs(g-gt))), steps=steps, differences=fd,
                           richardson=(4*fd[1]-fd[0])/3)


def compare(results, *, response_root=None, executable=None):
    """Use explicit RHF occupation cuts and omit a second crude-energy screen.

    Coefficient supports and numerical integration can still differ.
    """
    mol, opts = problem('trimer')
    all_hf = dict.fromkeys(MIX, 'hf')
    one = dict(all_hf)
    del one[0, 0]
    tight = dict(pno='tight', T_CUT_PNO_MP2=1e-9)
    mixed = {(0, 0): tight, (0, 1): tight, (2, 2): 'hf', (0, 2): TAIL}
    dense = dict(T_CUT_DO=1e-12, T_CUT_MKN=1e-12, T_CUT_PNO_MP2=1e-12,
                 T_CUT_PRE=1e-12, T_CUT_DO_IJ=1e-12, F_CUT=1e-12)
    alt = dict(T_CUT_PNO_MP2=1e-10)
    dense_mix = {(0, 0): alt, (0, 1): alt, (2, 2): 'hf', (0, 2): TAIL}
    for mode, rules in (('rhf', all_hf), ('bypass', one), ('mix', mixed), ('uniform', None),
                        ('coeff', None), ('fit', None), ('domains', None),
                        ('dense', None), ('dense_mix', dense_mix)):
        if 'h6-'+mode not in results:
            continue
        thresholds = dense if mode.startswith('dense') else dict(T_CUT_PNO_MP2=1e-8)
        if mode == 'fit':
            thresholds.update(T_CUT_MKN=1e-12)
        if mode == 'domains':
            thresholds.update(T_CUT_DO=1e-12)
        d = solve(mol, dict(auxbasis='def2-svp-ri', fragments=opts['fragments'], **CONVERGENCE,
                            pair_levels=rules, frozen_core=False, **thresholds,
                            T_CUT_PNO_DIAG_SCALE=1., T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.,
                            T_CUT_PAIRS_MP2=0., MIN_PNOS=1))
        g = d.nuc_grad_method(method='adjoint').kernel()
        row = results['h6-'+mode]
        row['local_energy'] = float(d.e['tot'])
        unique = [p for p, (i, j) in enumerate(d.pl.pairs) if i <= j]
        if unique:
            row['local_map_sizes'] = dict(
                PAOs=float(np.mean([len(d.pao[p]) for p in unique])),
                PNOs=float(np.mean([d.X[p].shape[1] for p in unique])),
                AUX=float(np.mean([len(d.ribfs[p]) for p in unique])))
        if row['energy'] is not None:
            row['energy_difference'] = float(d.e['tot']-row['energy'])
        if 'gradient' in row:
            row['max_gradient_difference'] = float(np.max(abs(g-row['gradient'])))
            if response_root is not None and mode in ('uniform', 'mix', 'dense', 'dense_mix'):
                response_check(response_root, executable, mode, row, g)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='fresh working folder, or saved runs if --orca omitted')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--response', action='store_true', help='also tighten Z solves and difference energies')
    parser.add_argument('--open', action='store_true', help='ROHF/UHF availability checks on H5')
    args = parser.parse_args()
    if args.open and (args.compare or args.response):
        parser.error('Response and accuracy checks require the closed-shell cases')
    executable = args.orca.resolve(strict=True) if args.orca else None
    if executable:
        (open_controls if args.open else native)(args.root, executable)
    rows = {p.name: result(p) for p in sorted(args.root.iterdir()) if (p/'test.out').exists()}
    if args.compare or args.response:
        compare(rows, response_root=args.root if args.response else None, executable=executable)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
