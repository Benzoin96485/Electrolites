"""Extract ROCIS RIXS decks, one-photon moments and ORCA 7.0.0 file diagnostics."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'rocis_rixs_orca7.json'


def _file(path, levels, m, nv, nf):
    """Check the actual state pairs and count nonzero scattering records."""
    soc = path.suffix == '.rixssoc'
    lines = iter(path.read_text().splitlines())
    if next(lines).strip() != ('$rocis_socrixs' if soc else '$rocis_rixs'):
        raise ValueError(f'unexpected RIXS header in {path}')
    if int(next(lines)) != 1 or list(map(int, next(lines).split())) != [nv, m*nf]:
        raise ValueError(f'unexpected pair count in {path}')
    poles = np.array([float(next(lines)) for _ in range(nv)])
    ground = None
    seen = set()
    nonzero = 0
    for _ in range(m*nf):
        a, b, i, f, ei, ef = next(lines).split()
        i, f = int(i), int(f)
        if (int(a), int(b)) != (m, nv) or not (0 <= i < m <= f < m+nf) or (i, f) in seen:
            raise ValueError(f'invalid pair {i}, {f} in {path}')
        seen.add((i, f))
        if ground is None:
            ground = float(ei)-levels[i]
            if np.max(abs(poles-ground-levels[m+nf:])) > 2.e-8:
                raise ValueError(f'inconsistent intermediate energies in {path}')
        if max(abs(float(ei)-ground-levels[i]), abs(float(ef)-ground-levels[f])) > 2.e-8:
            raise ValueError(f'inconsistent initial or final energies in {path}')
        for v in range(m+nf, m+nf+nv):
            row = next(lines).split()
            values = np.array(row[1:], dtype=float)
            if int(row[0]) != v or len(row) != (20 if soc else 11) or not np.isfinite(values).all():
                raise ValueError(f'invalid intermediate row in {path}')
            nonzero += int(values.any())
    if next(lines).strip() != '-1' or any(line.strip() for line in lines):
        raise ValueError(f'unexpected RIXS tail in {path}')
    return nonzero


def _extract(directory):
    text = (directory / 'calc.out').read_text(errors='replace')
    deck = (directory / 'calc.inp').read_text()
    if not re.search(r'Program Version +7\.0\.0 ', text):
        raise ValueError('expected ORCA 7.0.0')
    row = dict(input=deck)
    success = 'ORCA TERMINATED NORMALLY' in text
    if 'zero number of intermediate and/or final states' in text:
        if not success and 'error termination in ROCIS' not in text:
            raise ValueError('unexpected termination')
        return dict(row, excluded='empty window' if success else 'abort after empty window')
    if not success:
        raise ValueError(f'failed calculation in {directory}')
    nv = int(re.search(r'Intermediate States: +(\d+)', text)[1])
    nf = int(re.search(r'Final States: +(\d+)', text)[1])
    m = int(re.search(r'ReferenceMult +(\d+)', deck)[1])
    roots = re.findall(r'^ +(\d+) +\d+ +([-\d.]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', text, re.M)
    if [int(i) for i, _ in roots] != list(range(1+nf+nv)):
        raise ValueError(f'incomplete roots in {directory}')
    row.update(scf=float(re.search(r'^Total Energy +: +([-\d.]+) Eh', text, re.M)[1]),
               roots=[float(e) for _, e in roots], intermediate=nv, final=nf)
    # Real, signed transition moments before SOC, in atomic units.
    pairs = {}
    for line in text.split('Excitation energies (after SOC)')[0].splitlines():
        match = re.match(r'^ +(\d+)-\d+A +-> +(\d+)-\d+A +', line)
        if match:
            pair = tuple(map(int, match.groups()))
            if pair in pairs:
                raise ValueError(f'duplicate dipole {pair} in {directory}')
            pairs[pair] = list(map(float, line.split()[-3:]))
    vs = range(nf+1, nf+nv+1)
    row['absorb'] = [pairs[0, v] for v in vs]
    row['emit'] = [[pairs[v, f] for v in vs] for f in range(1, nf+1)]
    row['nonzero'] = _file(directory/'calc.inel.rocis.rixs', np.array(row['roots']), 1, nv, nf)
    if 'DoRIXSSOC true' in deck:
        block = text.split('Excitation energies (after SOC)')[1]
        levels = re.findall(r'^ +(\d+) +([-\d.]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', block, re.M)
        if [int(i) for i, _ in levels] != list(range(m*(1+nf+nv))):
            raise ValueError(f'incomplete SOC levels in {directory}')
        row['levels'] = [float(e) for _, e in levels]
        # The selected SOC poles can differ from the spin-free selection.
        path = directory/'calc.inel.rocis.rixssoc'
        with path.open() as stream:
            next(stream)
            next(stream)
            count = int(next(stream).split()[0])
        row['soc_intermediate'] = count
        row['soc_nonzero'] = _file(path, np.array(row['levels']), m, count, len(levels)-m-count)
    return row


def collect(root):
    rows = {}
    for group, expected in [('pilot', 24), ('batch', 96)]:
        inputs = sorted((root / group).glob('*/calc.inp'))
        if len(inputs) != expected:
            raise ValueError(f'expected {expected} calculations in {group}')
        for path in inputs:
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
