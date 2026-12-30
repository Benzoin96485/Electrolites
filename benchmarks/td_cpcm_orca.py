"""ORCA 7 UPop, relaxed populations, dipoles and gradient checks in LR-C-PCM.

    python -m benchmarks.td_cpcm_orca --write DIR
    # In each new directory run ORCA on calc.inp with stdout in calc.out.
    python -m benchmarks.td_cpcm_orca --collect DIR
    python -m benchmarks.td_cpcm_orca --compare
    python -m benchmarks.td_cpcm_orca --fields
"""
import argparse
import json
from pathlib import Path
import re

from .triplet_cpcm_orca import ARCHIVE as GRADIENTS, read

ARCHIVE = Path(__file__).with_name('data')/'td_cpcm_orca7.json'
FIELDS = (.0002, -.0002, .0001, -.0001)


def inputs():
    """Add UPop to the central geometry of the G02 EnGrad controls."""
    base = json.loads(GRADIENTS.read_text())['cases']
    for method in ('hf', 'pbe0'):
        for root in (('s1', 's2', 't1') if method == 'hf' else ('s1', 't1')):
            for mode in ('eq', 'opt', 'tda'):
                key = f'{method}-{root[0]}1-{"opt" if mode == "opt" else "eq"}'
                deck = base[key]['input'].replace('%tddft\n', '%tddft\n UPop True\n')
                deck = deck.replace(' IRoot 1\n', f' IRoot {root[1]}\n')
                if mode == 'tda':
                    deck = deck.replace(' TDA false\n', ' TDA true\n')
                yield f'{method}-{root}-{mode}', deck


def field_inputs():
    """Isolate the TD and orbital-response quadratures in the PBE0 check."""
    cases = dict(inputs())
    for name in ('hf-s1-opt', 'hf-s2-opt', 'hf-s2-tda', 'hf-t1-opt', 'pbe0-s1-eq'):
        grids = ('', 'td', 'z', 'td-z') if name.startswith('pbe0') else ('',)
        for grid in grids:
            deck = cases[name]
            if 'td' in grid:
                deck = deck.replace('%tddft\n', '%tddft\n GridXC 6\n IntAccXC 4.959\n')
            if 'z' in grid:
                deck = deck.replace('%method\n', '%method\n Z_GridXC 6\n Z_IntAccXC 4.959\n')
            key = name+'-'+grid if grid else name
            if grid:
                yield name, key, 0, deck
            for j, field in enumerate(FIELDS, 1):
                yield name, key, j, deck.replace('%scf\n', f'%scf\n EField 0., 0., {field:.5f}\n')


def _dipole(text, name):
    root = name.split('-')[1]
    dipole = text.split('Level              : Relaxed density\n')[1]
    if (int(re.search(r'State\s*:\s*(\d+)', dipole)[1]) != int(root[1])
            or int(re.search(r'Multiplicity\s*:\s*(\d+)', dipole)[1]) != (1 if root[0] == 's' else 3)):
        raise ValueError(f'{name}: wrong dipole state')
    values = list(map(float, re.search(r'Total Dipole Moment\s*:\s*([^\n]+)', dipole)[1].split()))
    if len(values) != 3:
        raise ValueError(f'{name}: expected three dipole components')
    return values


def _fields(base, cases):
    fields = {}
    for name, key, j, deck in field_inputs():
        path = base/f'{key}-field{j}'
        root = cases[name]
        row = read(path, name, deck)
        if (row['points'] != root['points'] or row['pair'] != root['pair']
                or abs(row['excitation']-root['excitation']) >= .5*root['gap']):
            raise ValueError(f'{path}: inconsistent cavity or root across fields')
        if key not in fields:
            text = ((base/name if key == name else path)/'calc.out').read_text()
            counts = re.findall(r'Total number of grid points\s*\.{3}\s*(\d+)', text)
            fields[key] = dict(dipole_z=_dipole(text, name)[2], energies=[],
                               grids=list(map(int, counts)))
        if j:
            fields[key]['energies'].append(row['energy'])
    return fields


def field_error(row):
    """Printed relaxed dipole minus the extrapolated negative energy slope."""
    a, b, c, d = row['energies']
    coarse, fine = (b-a)/(2*FIELDS[0]), (d-c)/(2*FIELDS[2])
    return row['dipole_z']-(4*fine-coarse)/3


def _charges(text, heading):
    block = text.split(heading+' ATOMIC CHARGES\n')[1]
    matches = re.findall(r'^\s*(\d+)\s+([OH])\s*:\s+([-\d.]+)\s*$', block, re.M)[:3]
    if [(i, a) for i, a, _ in matches] != [('0', 'O'), ('1', 'H'), ('2', 'H')]:
        raise ValueError('unexpected atom labels or order')
    charges = [float(x) for _, _, x in matches]
    if abs(sum(charges)) > 2.e-6:
        raise ValueError('charges do not sum to zero')
    return charges


def collect(base):
    cases = {}
    for name, deck in inputs():
        path = base/name
        reference = read(path, name, deck)
        row = {k: reference[k] for k in ('energy', 'excitation', 'gradient', 'points',
                                        'gap', 'pair', 'weight')}
        text = (path/'calc.out').read_text()
        _, root, mode = name.split('-')
        singlet = root.startswith('s')
        state = int(root[1])
        kind = 'CIS/TDA' if mode == 'tda' else 'RPA/TD-DFT'
        labels = re.findall(r'^\s*(UNRELAXED|RELAXED) '+kind+r' DENSITY POPULATION ANALYSIS\s*'
                            r'((?:TRIPLET )?IROOT \d+)\s*$', text, re.M)
        target = ('' if singlet else 'TRIPLET ')+f'IROOT {state}'
        if labels != [('UNRELAXED', target), ('RELAXED', target)]:
            raise ValueError(f'{name}: unexpected density labels {labels}')
        blocks = text.split('DENSITY POPULATION ANALYSIS')
        if len(blocks) != 3:
            raise ValueError(f'{name}: expected SCF and two excited-state densities')
        for key, block in zip(('ground', 'unrelaxed', 'relaxed'), blocks):
            row[key] = dict(mulliken=_charges(block, 'MULLIKEN'), lowdin=_charges(block, 'LOEWDIN'))
        row['dipole'] = _dipole(text, name)
        cases[name] = row
    return dict(program='ORCA 7.0.0', units='Hartree, bohr and elementary charge', cases=cases,
                field_z=FIELDS, probes=_fields(base, cases))


def compare(name, reference, *, gpu=False, point=False, width_table='jcp2005',
            switch_cutoff=None):
    import numpy as np
    from pyscf import gto
    from electrolites import excited_population, td_cpcm
    from electrolites._population import host
    from .tda_cpcm import ATOMS
    from .triplet_cpcm import solve

    method, root, mode = name.split('-')
    state = int(root[1])
    mol = gto.M(atom=ATOMS['water'], basis='def2-svp', verbose=0)
    td = solve(mol, method=method, tda=mode == 'tda', singlet=root.startswith('s'),
               equilibrium=mode != 'opt', order=17, level=2, gpu=gpu, point=point,
               width_table=width_table, switch_cutoff=switch_cutoff)
    result = td_cpcm.analyze(td, state)
    # These isolated water states have a single dominant configuration in
    # canonical orbital order. Reject a root interchange before comparing.
    x, y = td.xy[state-1]
    contribution = host(x)**2-host(y)**2
    i, a = np.unravel_index(contribution.argmax(), contribution.shape)
    pair = [f'{i}a', f'{a+mol.nelectron//2}a']
    excitation = result['excitation']-reference['excitation']
    if pair != reference['pair'] or abs(excitation) >= .5*reference['gap']:
        raise ValueError(f'{name}: inconsistent excitation or dominant orbital pair')
    unrelaxed = excited_population.analyze(td, state)
    relaxed = excited_population.analyze(td, state, relaxed=True)
    dipole = mol.atom_charges() @ mol.atom_coords()
    dipole -= np.einsum('ij,xij->x', host(result['density']), mol.intor('int1e_r'))

    def delta(a, b):
        return float(abs(a-np.asarray(b)).max())

    grad = result['gradient'].ravel()
    row = dict(case=name, backend=result['backend'], points=result['cpcm']['points'], excitation=excitation,
               energy=result['energy']-reference['energy'], dipole=delta(dipole, reference['dipole']),
               gradient=delta(grad, reference['gradient']))
    for key in ('mulliken', 'lowdin'):
        for kind, source, item in (('ground', relaxed, 'ground_charges'),
                                   ('relaxed', relaxed, 'charges'),
                                   ('unrelaxed', unrelaxed, 'charges')):
            row[kind+'_'+key] = delta(source[key][item], reference[kind][key])
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', type=Path)
    mode.add_argument('--collect', type=Path)
    mode.add_argument('--compare', action='store_true')
    mode.add_argument('--fields', action='store_true', help='check archived dipoles against ORCA energy slopes')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--point', action='store_true')
    args = parser.parse_args()
    if args.point and not args.compare:
        parser.error('--point requires --compare')
    if args.write:
        args.write.mkdir(parents=True)
        decks = dict(inputs())
        decks.update((f'{key}-field{j}', deck) for _, key, j, deck in field_inputs())
        for case, deck in decks.items():
            folder = args.write/case
            folder.mkdir()
            (folder/'calc.inp').write_text(deck)
    elif args.collect:
        data = collect(args.collect)
        with (args.collect/ARCHIVE.name).open('x') as output:
            output.write(json.dumps(data, indent=1, allow_nan=False)+'\n')
    elif args.compare:
        for case, ref in json.loads(ARCHIVE.read_text())['cases'].items():
            result = compare(case, ref, gpu=args.gpu, point=args.point)
            if args.point:
                result['point'] = True
            print(json.dumps(result, allow_nan=False), flush=True)
    elif args.fields:
        for case, ref in json.loads(ARCHIVE.read_text())['probes'].items():
            print(json.dumps(dict(case=case, error=field_error(ref), **ref), allow_nan=False))
