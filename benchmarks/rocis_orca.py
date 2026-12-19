"""Extract ORCA 7.0.0 ROCIS controls or regenerate their input decks."""
import argparse
import json
from pathlib import Path
import re


DATA = Path(__file__).with_name('data') / 'rocis_orca7.json'
GROUPS = dict(mainset=28, pilot=16, classes1=22, windows=40, limitsset=40,
              sweep1=30, minimalset=20, scalarset=14)


def _extract(directory):
    deck = (directory / 'calc.inp').read_text()
    text = (directory / 'calc.out').read_text()
    if not re.search(r'Program Version +7\.0\.0 ', text):
        raise ValueError('expected ORCA 7.0.0')
    row = dict(input=deck)
    if 'ORCA TERMINATED NORMALLY' not in text:
        err = (directory / 'calc.err').read_text()
        for message in ('INCOMPATIBLE MATRICES OR VECTORS FOUND', 'Wrong DimNDensIncrease'):
            if message in err and 'error termination in ROCIS' in text:
                return dict(row, failure=message)
        if ('HIGHER MULTIPLICITY CI' in text and 'error termination in ROCIS' in text
                and 'Done Creating all Excitations' in text):
            return dict(row, failure='aborted during higher multiplicity setup')
        raise ValueError(f'unrecognized failure in {directory}')
    row['scf'] = float(re.search(r'^Total Energy +: +([-\d.]+) Eh', text, re.M)[1])
    row['corrected'] = float(re.search(r'ROCIS corrected E0: +([-\d.]+)', text)[1])
    row['final'] = float(re.search(r'FINAL SINGLE POINT ENERGY +([-\d.]+)', text)[1])
    blocks = text.split('Dimension of the eigenvalue problem')[1:]
    row['dimensions'] = []
    row['last_residual'] = []
    for block in blocks:
        row['dimensions'].append(int(re.match(r' +\.\.\. +(\d+)', block)[1]))
        residuals = re.findall(r'Maximum residual norm +: +([\d.]+)', block)
        row['last_residual'].append(float(residuals[-1]) if residuals else None)
    roots = re.findall(r'^ +(\d+) +(\d+) +([-\d]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', text, re.M)
    if not roots or [int(i) for i, _, _ in roots] != list(range(len(roots))):
        raise ValueError(f'incomplete root table in {directory}')
    row['roots'] = [[int(m), float(e)] for _, m, e in roots]
    mult = int(re.search(r'ReferenceMult +(\d+)', deck)[1])
    expected = sum(m == mult for m, _ in row['roots'])-1
    for gauge, name in [('ELECTRIC', 'f_length'), ('VELOCITY', 'f_velocity')]:
        header = 'ABSORPTION SPECTRUM VIA TRANSITION '+gauge+' DIPOLE MOMENTS'
        if header not in text:
            if expected and (name == 'f_length' or 'DoDipoleVelocity true' in deck):
                raise ValueError(f'missing {gauge} spectrum in {directory}')
            continue
        block = text.split(header)[1].split('SPECTRUM')[0]
        lines = re.findall(r'^ +0-\d+A +-> +(\d+)-\d+A +[-\d.]+ +[-\d.]+ +[-\d.]+ +([-\d.]+)',
                           block, re.M)
        # Degenerate lines can appear in reverse root order.
        lines.sort(key=lambda line: int(line[0]))
        if [int(i) for i, _ in lines] != list(range(1, expected+1)):
            raise ValueError(f'incomplete {gauge} spectrum in {directory}')
        row[name] = [float(f) for _, f in lines]
    return row


def collect(root):
    result = {}
    for group, count in GROUPS.items():
        paths = sorted((root / group).glob('*/calc.inp'))
        if len(paths) != count:
            raise ValueError(f'expected {count} calculations in {group}')
        for path in paths:
            result[group+'/'+path.parent.name] = _extract(path.parent)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--read', type=Path, help='extract decks, outputs and failures as JSON')
    mode.add_argument('--write', type=Path, help='write input decks to new subdirectories')
    args = parser.parse_args()
    if args.write:
        for name, row in json.loads(DATA.read_text()).items():
            directory = args.write / name
            directory.mkdir(parents=True, exist_ok=False)
            (directory / 'calc.inp').write_text(row['input'])
    else:
        items = [json.dumps(name)+': '+json.dumps(row) for name, row in collect(args.read).items()]
        print('{\n  '+',\n  '.join(items)+'\n}')
