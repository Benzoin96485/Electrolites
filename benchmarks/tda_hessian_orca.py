"""Replay ORCA-only energy, gradient and frequency checks without PySCF."""
import argparse
import json
from pathlib import Path

DATA = json.loads(Path(__file__).with_name('data').joinpath('tda_hessian_orca7.json').read_text())


def _probe_input(probe, step):
    head, coords = probe['input'].replace(' Freq ', ' EnGrad ').split('* xyz 0 1\n')
    lines = coords.splitlines()
    atom, axis = divmod(probe['axis'], 3)
    row = lines[atom].split()
    row[1+axis] = f'{float(row[1+axis])+step*.529177210903:.14f}'
    lines[atom] = ' '.join(row)
    return head+'* xyz 0 1\n'+'\n'.join(lines)+'\n'


def inputs():
    """Return each original input with a unique name, including the two NumFreq steps."""
    for name, row in DATA['cases'].items():
        yield 'freq/'+name, row['input']
        if 'numerical' in row:
            for tag, step in (('num', .002), ('num2', .001)):
                text = row['input'].replace(' Freq ', ' NumFreq ')
                yield tag+'/'+name, text.replace('%method', f'%freq\n Increment {step}\nend\n%method')
        if 'probe' in row:
            probe = row['probe']
            yield 'probe/'+name+'-freq', probe['input']
            for j, step in enumerate(DATA['probe_displacements_bohr']):
                yield f'probe/{name}-{j}', _probe_input(probe, step)
            for tag, control in probe.get('variants', {}).items():
                yield 'variants/'+name+'-'+tag, control['input']
    for tag, row in DATA['stationary'].items():
        yield 'stationary/'+tag, row['input']


def probes():
    """Compare a single signed Cartesian curvature by three ORCA routes."""
    steps = DATA['probe_displacements_bohr']
    for name, row in DATA['cases'].items():
        if 'probe' not in row:
            continue
        p = row['probe']
        i = p['axis']
        energies = dict(zip(steps, p['energies']))
        gradients = dict(zip(steps, p['gradients']))
        for h in steps:
            if h <= 0:
                continue
            e = ((energies[h]-energies[0])+(energies[-h]-energies[0]))/h**2
            g = (gradients[h]-gradients[-h])/(2*h)
            yield dict(case=name, axis=i, step=h, energy_fd=e, gradient_fd=g,
                       analytic=p['analytic'], standard=row['hessian'][i][i])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path, help='create an input tree in a new directory')
    path = parser.parse_args().write
    if path is not None:
        path.mkdir(parents=True, exist_ok=False)
        for key, value in inputs():
            folder = path/key
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(value)
    for record in probes():
        print(json.dumps(record, allow_nan=False))
