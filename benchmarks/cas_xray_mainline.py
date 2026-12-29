"""Fe(III) K-beta RASCI mainline control, see docs/M4_CAS_XRAY_VALIDATION.md.

    python -m benchmarks.cas_xray_mainline
    python -m benchmarks.cas_xray_mainline --run /scratch/new --orca /path/to/orca
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf
from pyscf.data.nist import HARTREE2WAVENUMBER

from benchmarks import cas_xray as bench, cas_xray_e2 as e2
from electrolites import cas_xray as cx


DATA = Path(__file__).with_name('data')/'cas_xray_mainline_orca7.json'


def collect(directory, decks):
    """Collect unweighted strengths from a single ORCA calculation.

    For this atomic control the d4, 3p-hole and 1s-hole multiplets form
    three well-separated bands. Their sizes follow from spin counting.
    """
    d = directory/'fe'
    for name in ('scf', 'xes'):
        text = (d/(name+'.out')).read_text()
        if ((d/(name+'.inp')).read_text() != decks[name] or
                'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text):
            raise ValueError(f'expected completed Fe ORCA 7.0.0 run in {name}')
    mol = bench.molecule(decks['scf'], 'def2-svp')
    mo = bench.orbitals(mol, json.loads((d/'scf.json').read_text()))
    roots = bench.root_energies(text)
    levels = np.array([float(x) for x in re.findall(
        r'^\s*\d+:\s+(\S+)\s+\S+\s+\S+\s*$',
        text[text.rindex('Eigenvalues:     cm-1'):], re.M)])
    if ([m for m, _ in roots] != [7]*4+[5]*105 or levels.shape != (553,) or
            levels[25]-levels[24] < 1.e5 or levels[421]-levels[420] < 1.e7 or
            levels[427]-levels[421] > .02 or levels[428]-levels[427] < 1.):
        raise ValueError('unexpected Fe multiplet structure')
    rows = bench.table(text, 'SOC CORRECTED   EMISSION SPECTRUM VIA TRANSITION ELECTRIC')
    if (len(rows) != 132*421 or len({(i, j) for i, j, _, _ in rows}) != len(rows)
            or any(not 421 <= i < 553 or not 0 <= j < 421 or
                   not 0. < energy < np.inf or not 0. <= f < np.inf
                   for i, j, energy, f in rows)):
        raise ValueError('incomplete or invalid Fe emission table')
    donor = [(i, j, e, f) for i, j, e, f in rows if j >= 25]
    selected = [line for line in donor if line[0] < 428]
    # Collapse magnetic partners before comparing or storing any strengths.
    label = bench.level_index(levels/HARTREE2WAVENUMBER)
    sums = np.bincount([label[j] for _, j, _, _ in selected], weights=[x[3] for x in selected],
                       minlength=label.max()+1)

    def centroid(lines):
        return float(np.average([x[2] for x in lines], weights=[x[3] for x in lines]))

    return dict(input=decks, mo=mo[:, :14].round(13).tolist(), roots=roots,
                levels_cm=levels.tolist(), full_lines=len(rows), lines=len(selected),
                strengths=sums.tolist(), lowest_ev=centroid(selected), all_ev=centroid(donor))


def compare(data, backend='cpu'):
    mol = bench.molecule(data['input']['scf'], 'def2-svp')
    m = cx.states(scf.ROHF(mol), 0, range(9, 14), 5, {2: None, 3: None},
                  donor=(6, 7, 8), space='ras', ionized=True, backend=backend,
                  mo_coeff=np.array(data['mo']))
    r = cx.couple(m, density='all', somf_device=backend)
    x = cx.emission(r, 'lowest', final='donor')
    all_x = cx.emission(r, final='donor')
    if (not np.array_equal(x['levels'], np.arange(421, 428)) or
            not np.array_equal(np.unique(x['final']), np.arange(25, 421)) or
            len(x['energy']) != data['lines']):
        raise ValueError('unexpected Fe mainline selection')
    roots = np.concatenate([np.sort(m.sectors[s]['energy']) for s in (3, 2)])
    levels = np.array(data['levels_cm'])
    label = bench.level_index(levels/HARTREE2WAVENUMBER)
    values = np.bincount(label[x['final']], weights=x['f_unweighted'], minlength=label.max()+1)
    delta = (np.average(x['energy_ev'], weights=x['f_length'])
             - np.average(all_x['energy_ev'], weights=all_x['f_length']))
    return dict(lines=data['lines'], root_Eh=float(abs(roots-np.array(data['roots'])[:, 1]).max()),
                level_cm=float(abs(r['levels_cm']-levels).max()),
                strength_error=float(abs(values-data['strengths']).max()),
                strength_peak=float(values.max()), weighted_sum=float(x['f_length'].sum()),
                centroid_change_ev=float(delta),
                centroid_change_error_ev=float(abs(delta-(data['lowest_ev']-data['all_ev']))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--run', type=Path, help='fresh scratch directory for ORCA')
    actions.add_argument('--collect', type=Path, help='read completed jobs under fe/')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    if bool(args.run) != bool(args.orca):
        parser.error('provide --run and --orca together')
    data = json.loads(DATA.read_text())
    decks = data['input']
    if args.run:
        e2._run(dict(fe=dict(scf=decks['scf'], runs=dict(xes=dict(input=decks['xes'])))),
                args.run, args.orca)
    if args.run or args.collect:
        data = collect(args.run or args.collect, decks)
    if args.output:
        args.output.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')
    print(json.dumps(compare(data, args.backend), allow_nan=False))


if __name__ == '__main__':
    main()
