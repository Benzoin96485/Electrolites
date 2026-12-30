"""Audit ORCA 7.0.0 SGS-DFT tables and proper rotations, offline by default.

Generate one directory per input with --write-inputs DIR. Run the corresponding
ORCA calc.inp from each directory, then use --read-outputs DIR. Read-back
verifies the decks and leaves the checked-in records untouched.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .sgsdft import DATA, parse, record

DECKS = DATA.with_name('sgsdft_decks.json')
FRAMES = DATA.with_name('sgsdft_frames.json')


def variants(decks):
    """Use exact decimal translations and proper rotations of the input coordinates."""
    for name in ('shd', 'h2s_bp86'):
        deck = decks[name]
        prefix, xyz = deck.split('* xyz ')
        charge, *rows, _ = xyz.strip().splitlines()
        atoms = [r.split()[0] for r in rows]
        coords = np.array([r.split()[1:] for r in rows], float)
        for r in range(3):
            for shift in (0, 1):
                if r == shift == 0:
                    continue
                moved = np.roll(coords, r, axis=1)+shift*np.array([.6, -.5, .2])
                body = ''.join(f'{a} {x:.1f} {y:.1f} {z:.1f}\n'
                               for a, (x, y, z) in zip(atoms, moved))
                yield f'{name}_r{r}t{shift}', prefix+'* xyz '+charge+'\n'+body+'*\n'


def witness(path):
    """2 -> 0 is dominated by the printed alpha 2s and 1s spinor components."""
    text = path.read_text()
    block = text.split('SOC CORRECTED OCCUPIED ORBITALS')[1].split('\n\n')[0]
    pair = []
    for mo in (0, 2):
        m = re.search(rf'^ E\[\s*{mo}\] =.*?eV: \( *([-\d.]+) \+ *([-\d.]+) \*i\)\| +{mo//2}a>',
                      block, re.M)
        if not m:
            raise ValueError(f'missing leading alpha component of orbital {mo} at {path}')
        pair.append([float(m[1]), float(m[2])])
    ref = parse(path)
    s = ref['soc_xes']
    selection = [i for i, p in enumerate(zip(s['partner'], s['core'])) if p == (2, 0)]
    i, = selection
    c = s['combined_velocity']
    return dict(scf=ref['energy'], ev=s['energy_ev'][i], coeff=pair,
                length=s['f_length']['f'][i], velocity=s['f_velocity']['f'][i],
                combined=c['f'][i], magnetic=c['f_magnetic'][i], quadrupole=c['f_quadrupole'][i])


def fractions(row):
    x, y = (complex(*p) for p in row['coeff'])
    z = x.conjugate()*y
    relative = (row['combined']-row['magnetic']-row['quadrupole'])/row['velocity']
    return relative, (z.real/abs(z))**2


def inputs(directory, decks):
    for sub, items in [('native', decks.items()), ('frames', variants(decks))]:
        for name, deck in items:
            path = directory/sub/name/'calc.inp'
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as f:
                f.write(deck)


def read(directory, decks):
    frames = {}
    for sub, items in [('native', decks.items()), ('frames', variants(decks))]:
        for name, deck in items:
            path = directory/sub/name/'calc.out'
            text = path.read_text()
            if (path.with_suffix('.inp').read_text() != deck or
                    'Program Version 7.0.0' not in text or
                    text.count('ORCA TERMINATED NORMALLY') != 1):
                raise ValueError(f'check input, version and termination at {path}')
            # Ensure the archived inputs match the actual calculations.
            echoed = re.findall(r'^\| *\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
            if ' '.join('\n'.join(echoed).split()) != ' '.join(deck.split()):
                raise ValueError(f'unexpected echoed input at {path}')
            if name.startswith(('shd', 'h2s_bp86')):
                frames[name] = witness(path)
    data = record(directory/'native')
    data['cases'].pop('shd')
    return data, frames


def closure(data):
    """Recover the dipole from the total to avoid five-decimal D2 rounding."""
    for spin in ('', 'soc_'):
        for gauge in ('length', 'velocity'):
            delta = []
            for case in data['cases'].values():
                for kind in ('xes', 'xas'):
                    line = case['orca'][spin+kind]
                    c = line.get('combined_'+gauge)
                    if c is not None:
                        delta.extend(np.asarray(c['f'])-c['f_magnetic']-c['f_quadrupole']
                                     - line['f_'+gauge]['f'])
            d = np.asarray(delta)
            if not np.isfinite(d).all() or not d.size:
                raise ValueError('missing or nonfinite lines')
            print(f"{spin or 'no_soc_'}{gauge} n={len(d)} below={sum(d < -1.e-6)} "
                  f"above={sum(d > 1.e-6)} range=[{d.min():.7g},{d.max():.7g}]")


def compare(frames):
    for name, row in sorted(frames.items()):
        ratio, estimate = fractions(row)
        print(f"{name:18s} E={row['scf']:.12f} gap={row['ev']:.6f} "
              f"f={row['velocity']:.6g} ratio={ratio:.6f} phase estimate={estimate:.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write-inputs', type=Path)
    group.add_argument('--read-outputs', type=Path)
    args = parser.parse_args()
    decks = json.loads(DECKS.read_text())
    if args.write_inputs:
        inputs(args.write_inputs, decks)
    else:
        data, frames = json.loads(DATA.read_text()), json.loads(FRAMES.read_text())
        if args.read_outputs:
            rerun, results = read(args.read_outputs, decks)
            print('equal archives', data == rerun, 'equal frame controls', frames == results)
            data, frames = rerun, results
        closure(data)
        compare(frames)
