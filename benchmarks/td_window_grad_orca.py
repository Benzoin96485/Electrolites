"""ORCA-only checks of projected TDA and full TD gradients against total energies."""
import argparse
import json
from pathlib import Path
import re

from .tda_cpcm_orca import DATA
from .tda_hessian_orca import _probe_input
from .triplet_cpcm_orca import read

ARCHIVE = Path(__file__).with_name('data')/'td_window_grad_orca7.json'
CONFIG = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S'], 'Densities': ['all']}
HCN = 'H -.11 0. 0.\nC .05 .1 1.07\nN -.08 -.19 2.23'
# Water and bent HCN, def2-SVP, zero-based and inclusive bounds.
WINDOWS = {'all': (0, 4, 5, 23), 'frozen': (1, 4, 5, 23),
           'core': (0, 0, 5, 23), 'virtual': (0, 4, 5, 9), 'both': (2, 3, 7, 13),
           'core6': (0, 0, 5, 23), 'olow': (2, 4, 5, 23), 'ohigh': (0, 3, 5, 23),
           'vlow': (0, 4, 7, 23), 'vhigh': (0, 4, 5, 13), 'hcn10': (2, 5, 8, 12)}
STEPS = (0., -.001, -.0005, .0005, .001)
FIELDS = (-.0001, -.00005, .00005, .0001)
VECTORS = (('vlow', 'hf-t1-vac'), ('hcn10', 'hf-t1-vac'))


def molecule(window):
    from pyscf import gto
    from .tda_cpcm import ATOMS
    return gto.M(atom=HCN if window == 'hcn10' else ATOMS['water'], basis='def2-svp', verbose=0)


def inputs():
    """Displace atom 2 along y, then all coordinates and fields for two controls."""
    for window, bounds in WINDOWS.items():
        for method in ('hf', 'pbe0') if window == 'both' else ('hf',):
            for spin in ('s', 't'):
                for tda in (True, False):
                    name = f'{method}-{spin}1-vac'+('tda' if tda else '')
                    deck = DATA['cases']['fixed'][f'hf-{spin}1-True']['input']
                    deck = deck.replace('! HF ', f'! {method.upper()} ')
                    deck = deck.replace(' CPCM(Water)', '').replace('%cpcm\n num_leb 110\nend\n', '')
                    deck = deck.replace(' LRCPCM 1\n CPCMEq True\n', '')
                    deck = deck.replace('0,-1,-1,-1', ','.join(map(str, bounds)))
                    if window == 'core6':
                        if spin == 's' or tda:
                            continue
                        deck = deck.replace(' NRoots 4', ' NRoots 6')
                    if window == 'hcn10':
                        deck = deck.split('* xyz 0 1')[0] + f'* xyz 0 1\n{HCN}\n*\n'
                        deck = deck.replace(' NRoots 4', ' NRoots 10')
                    if not tda:
                        deck = deck.replace('TDA true', 'TDA false')
                    for j, step in enumerate(STEPS):
                        yield window, name, j, _probe_input(dict(input=deck, axis=4), step)
                    if (window, name) in VECTORS:
                        for axis in range(9):
                            if axis != 4:
                                for j, step in enumerate(STEPS[1:]):
                                    text = _probe_input(dict(input=deck, axis=axis), step)
                                    yield window, name, f'g{axis}-{j}', text
                        for axis in range(3):
                            for j, step in enumerate(FIELDS):
                                field = ','.join(f'{step if i == axis else 0.:.8f}' for i in range(3))
                                add = f'%scf\n EField {field}\n EFieldOrigin 0,0,0\n'
                                yield window, name, f'f{axis}-{j}', deck.replace('%scf\n', add)


def collect(path):
    """Verify active space and state labels in addition to the printed gradients."""
    records = {}
    for window, name, j, deck in inputs():
        directory = path/window/name/str(j)
        text = (directory/'calc.out').read_text()
        echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
        ranges = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', text)
        if (not echo or '****END OF INPUT****' != echo[-1].strip()
                or echo[:-1] != deck.splitlines()
                or [tuple(map(int, row)) for row in ranges] != [WINDOWS[window]]):
            raise ValueError(f'{directory}: wrong input or orbital window')
        row = read(directory, name, deck)
        if j == 0:
            prop = (directory/'calc.property.txt').read_text()
            label = 'CIS' if name.endswith('tda') else 'RPA'
            dip = prop.split('$'+label+'_Dipole_Moment\n')[1].split('$End')[0]
            block = dip.split('&dipoleTotal [')[1].splitlines()[3:6]
            row['dipole'] = [float(line.split()[1]) for line in block]
        if str(j).startswith('f'):
            applied = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', text)
            components, origin = applied[0]
            expected = [float(v) for v in deck.split(' EField ')[1].splitlines()[0].split(',')]
            if list(map(float, components.split())) != expected or list(map(float, origin.split())) != [0.]*3:
                raise ValueError(f'{directory}: wrong electric field or origin')
        # The tested executable can print DAVIDSON DONE, write a gradient
        # and exit normally after exhausting its iteration limit.
        blocks = text.split('*** DAVIDSON DONE ***')[:-1]
        if len(blocks) != (2 if '-t' in name else 1) or 'SCF CONVERGED AFTER' not in text:
            raise ValueError(f'{directory}: missing SCF or response calculation')
        values = [re.findall(r'Maximum residual norm\s*:\s+(\S+)', b) for b in blocks]
        row['residual'] = max(float(v[-1]) for v in values)
        row['cycles'] = max(map(len, values))
        row['converged'] = all('CONVERGENCE OF RESIDUAL NORM REACHED' in b for b in blocks)
        records.setdefault((window, name), {})[j] = row
    cases, rejected = {}, {}
    for (window, name), points in records.items():
        center = points[0]
        rows = list(points.values())
        if any(r['pair'] != center['pair'] for r in rows):
            raise ValueError(f'{window}/{name}: dominant configuration changed')
        if not all(r['converged'] and r['residual'] <= 1.01e-10 for r in rows):
            rejected[window+'/'+name] = dict(cycles=[r['cycles'] for r in rows],
                                             residuals=[r['residual'] for r in rows],
                                             energies=[r['energy'] for r in rows])
            continue
        probes = {}
        if (window, name) in VECTORS:
            for tag in ('g0', 'g1', 'g2', 'g3', 'g5', 'g6', 'g7', 'g8', 'f0', 'f1', 'f2'):
                probes[tag] = [points[f'{tag}-{j}']['energy'] for j in range(4)]
        cases[window+'/'+name] = dict(orbwin=WINDOWS[window], pair=center['pair'],
                                      max_residual=max(r['residual'] for r in rows),
                                      min_gap=min(r['gap'] for r in rows),
                                      min_weight=min(r['weight'] for r in rows),
                                      gradient=center['gradient'], excitation=center['excitation'],
                                      energies=[points[j]['energy'] for j in range(5)],
                                      dipole=center['dipole'], probes=probes)
    return dict(version='ORCA 7.0.0', steps_bohr=STEPS, field_steps_au=FIELDS, axis=4,
                units='Eh, Eh/bohr, e bohr', cases=cases, rejected=rejected)


def _slopes(energies, h):
    a, b, c, d = energies
    slopes = [(d-a)/(2*h), (c-b)/h]
    return slopes, (4*slopes[1]-slopes[0])/3


def replay(data):
    for name, row in data['cases'].items():
        h = data['steps_bohr'][-1]
        slopes, fd = _slopes(row['energies'][1:], h)
        analytic = row['gradient'][data['axis']]
        result = dict(name=name, slopes=slopes, fd=fd, analytic=analytic, error=analytic-fd)
        if row['probes']:
            p = row['probes']
            result['fd_gradient'] = [fd if i == data['axis'] else _slopes(p[f'g{i}'], h)[1]
                                     for i in range(9)]
            field = data['field_steps_au'][-1]
            result['fd_dipole'] = [-_slopes(p[f'f{i}'], field)[1] for i in range(3)]
        yield result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--collect', type=Path)
    args = parser.parse_args()
    if args.write is not None:
        for window, name, j, deck in inputs():
            directory = args.write/window/name/str(j)
            directory.mkdir(parents=True)
            (directory/'calc.inp').write_text(deck)
            if j == 0:
                (directory/'calc.json.conf').write_text(json.dumps(CONFIG)+'\n')
    elif args.collect is not None:
        print(json.dumps(collect(args.collect), indent=2, allow_nan=False))
    else:
        for result in replay(json.loads(ARCHIVE.read_text())):
            print(json.dumps(result, allow_nan=False))
