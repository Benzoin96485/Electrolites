"""Round-trip ORCA 7.0.0 ROCIS state interaction inputs and reference tables."""
import argparse
import json
from pathlib import Path
import re

from .rocis_orca import _extract as _spin_free

DATA = Path(__file__).with_name('data') / 'rocis_soc_orca7.json'
GROUPS = dict(pilot=20, valence=42, core=42, single=16, window=44, metals=24, follow=32)


def _extract(directory):
    row = _spin_free(directory)
    if 'failure' in row:
        return row
    deck = row['input']
    text = (directory / 'calc.out').read_text()
    flags = [int(i) for i in re.search(r'SOCFlags +([\d,]+)', deck)[1].split(',')]
    for name, flag in zip(('1-El-Flag', 'Coulomb-Flag', 'Exchange-Flag', 'DFT-Correlation Flag',
                          'Max-Center'), flags+[4]):
        if int(re.search(name+r' +\.\.\. +(\d+)', text)[1]) != flag:
            raise ValueError(f'{name} differs from request in {directory}')
    temp = float(re.search(r'Boltzmann populations for T = +([\d.]+)', text)[1])
    if temp != float(re.search(r'Temperature +([\d.]+)', deck)[1]):
        raise ValueError('unexpected SOC temperature')
    table = text.split('Excitation energies (after SOC)')[1]
    levels = re.findall(r'^ +(\d+) +([-\d.]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', table, re.M)
    size = sum(m for m, _ in row['roots'])
    if [int(i) for i, _ in levels] != list(range(size)):
        raise ValueError(f'incomplete SOC levels in {directory}')
    row['levels'] = [float(e) for _, e in levels]
    spec = table.split('SOC CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')[1]
    lines = re.findall(r'^ +(\d+)-[\d.]+A +-> +(\d+)-[\d.]+A +[-\d.]+ +[-\d.]+ +[\d.]+ +([\d.]+)',
                       spec, re.M)
    initial = int(re.search(r'ReferenceMult +(\d+)', deck)[1])
    pairs = {(int(i), int(j)): float(f) for i, j, f in lines if int(j) >= initial}
    if set(pairs) != {(i, j) for i in range(initial) for j in range(initial, size)}:
        raise ValueError(f'incomplete SOC spectrum in {directory}')
    # Each printed strength already includes the initial-state population.
    row['strengths'] = [sum(pairs[i, j] for i in range(initial)) for j in range(initial, size)]
    return row


def collect(root):
    rows = {}
    for group, count in GROUPS.items():
        paths = sorted((root / group).glob('*/calc.inp'))
        if len(paths) != count:
            raise ValueError(f'expected {count} inputs in {group}')
        for path in paths:
            rows[group+'/'+path.parent.name] = _extract(path.parent)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--read', type=Path, help='extract observations from ORCA directories')
    mode.add_argument('--write', type=Path, help='write decks in new case directories')
    args = parser.parse_args()
    if args.write:
        for name, row in json.loads(DATA.read_text()).items():
            path = args.write / name
            path.mkdir(parents=True, exist_ok=False)
            (path / 'calc.inp').write_text(row['input'])
    else:
        items = [json.dumps(name)+': '+json.dumps(row) for name, row in collect(args.read).items()]
        print('{\n  '+',\n  '.join(items)+'\n}')
