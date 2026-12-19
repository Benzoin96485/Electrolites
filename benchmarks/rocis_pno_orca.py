"""Read ORCA 7.0.0 core-PNO controls or regenerate the corresponding inputs."""
import argparse
import json
from pathlib import Path
import re

from .rocis_orca import _extract as _spin_free
from .rocis_soc_orca import _extract as _spin_orbit


DATA = Path(__file__).with_name('data') / 'rocis_pno_orca7.json'
GROUPS = dict(pilot=38, survey=84, series=96, edgeset=90, sweep1=112, basis1=72, edge1=48)


def extract(directory):
    deck = (directory/'calc.inp').read_text()
    row = (_spin_orbit if 'DoSOC true' in deck else _spin_free)(directory)
    text = (directory/'calc.out').read_text()
    if 'failure' in row or ('DoPNO true' in deck) != ('Core PNO/ROCIS truncation' in text):
        raise ValueError(f'incomplete or unexpected calculation in {directory}')
    if 'DoPNO true' not in deck:
        return row
    match = re.search(r'PNO +Occupancy +\(\* ([\d.e+-]+)\)(.*?)\nDone', text, re.S)
    pairs = re.findall(r'^ *(\d+) +([\d.e+-]+) *$', match[2], re.M)
    counts = re.findall(r'Virtual orbitals (?:before|after) selection: +(\d+) \.\.\. +(\d+)'
                        r" \( *(\d+) MO's\)", text)
    (first, _, before), (start, end, after) = [tuple(map(int, x)) for x in counts]
    if (first != start or after != len(pairs) or not 0 < after <= before or
            [int(i) for i, _ in pairs] != list(range(start, end+1))):
        raise ValueError(f'incomplete PNO spectrum in {directory}')
    core = re.findall(r'^MO= *\d+, +E= +([-\d.]+) Eh', text, re.M)
    if not core:
        raise ValueError(f'no detected core in {directory}')
    row.update(core_energies=list(map(float, core)), before=before, after=after,
               cutoff=float(re.search(r'TCutPNO: +([\d.e+-]+)', text)[1]),
               occupations=[float(x)*float(match[1]) for _, x in pairs])
    return row


def collect(root):
    cases = {}
    for group, count in GROUPS.items():
        paths = sorted((root/group).glob('*/calc.inp'))
        if len(paths) != count:
            raise ValueError(f'expected {count} controls in {group}')
        for path in paths:
            cases[group+'/'+path.parent.name] = extract(path.parent)
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--read', type=Path, help='extract observations from ORCA directories')
    mode.add_argument('--write', type=Path, help='create new input directories')
    args = parser.parse_args()
    if args.write:
        for name, row in json.loads(DATA.read_text()).items():
            path = args.write / name
            path.mkdir(parents=True, exist_ok=False)
            (path/'calc.inp').write_text(row['input'])
    else:
        items = [json.dumps(k)+': '+json.dumps(v) for k, v in collect(args.read).items()]
        print('{\n  '+',\n  '.join(items)+'\n}')
