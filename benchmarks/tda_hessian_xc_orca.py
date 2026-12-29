"""Prepare or replay ORCA 7 TDA singlet and triplet XC controls on water."""
import argparse
import json
from pathlib import Path
import re

from .tda_cpcm_orca import root_character
from .tda_hessian_orca import DATA, _probe_input

FIXTURE = Path(__file__).with_name('data')/'tda_hessian_xc_orca7.json'
METHODS = {
    'libCAM': 'Functional hyb_gga_xc_cam_b3lyp',
    'libwB97X': 'Functional hyb_gga_xc_wb97x',
    'libTPSS': 'Exchange mgga_x_tpss\n Correlation mgga_c_tpss',
    'libTPSSh': 'Functional hyb_mgga_xc_tpssh',
    'libM11': 'Exchange hyb_mgga_x_m11\n Correlation mgga_c_m11',
}
CASES = [name+'-s1' for name in METHODS]+['libCAM-t1', 'libTPSSh-t1', 'libM11-t1']
STEPS = [0., -.004, .004, -.002, .002, -.001, .001]
AXIS = 1  # oxygen y


def inputs():
    """Use exactly the tightened SCF and TD settings of the PBE0 probe."""
    template = DATA['cases']['water-pbe0-s1']['probe']['input']
    for case in CASES:
        method, root = case.split('-')
        deck = template.replace('! PBE0 ', '! ').replace(
            '%method', '%method\n Method DFT\n '+METHODS[method])
        if root == 't1':
            deck = deck.replace('Triplets false', 'Triplets true')
            deck = deck.replace('IRootMult Singlet', 'IRootMult Triplet')
        yield case+'/freq', deck
        if root == 's1':
            num = deck.replace(' Freq ', ' NumFreq ')
            yield case+'/num', num.replace('%method', '%freq\n Increment 0.002\nend\n%method')
        for step in STEPS:
            yield f'{case}/{step:.3f}', _probe_input(dict(input=deck, axis=AXIS), step)
        if root == 's1' or method == 'libM11':
            # Align the SCF, TD and CP response grids. DefGrid3 uses
            # smaller grids for TD and the orbital response by default.
            deck = deck.replace('%method\n', '%method\n AngularGrid 6\n IntAcc 4.959\n'
                                ' Z_GridXC 6\n Z_IntAccXC 4.959\n')
            deck = deck.replace('%tddft\n', '%tddft\n GridXC 6\n IntAccXC 4.959\n')
            if root == 's1':
                yield f'aligned/{case}/freq', deck
            for step in STEPS[:5]:
                yield f'aligned/{case}/{step:.3f}', _probe_input(dict(input=deck, axis=AXIS), step)


def _frequency(path, deck, text):
    from .rraman import read_hessian
    numerical = 'ORCA NUMERICAL FREQUENCIES' in text
    triplet = 'IRootMult Triplet' in deck
    if (numerical != (triplet or ' NumFreq ' in deck)
            or (not numerical and 'EXCITED STATE HESSIAN' not in text)
            or (triplet and 'Switching to Numerical Frequencies!' not in text)):
        raise ValueError(f'unexpected frequency route in {path}')
    h = read_hessian(path, deck, 'calc.hess')
    row = dict(numerical=numerical, hessian_upper=h['hessian_upper'])
    if numerical:
        row['increment'] = float(re.search(r'Numerical increment\s+\.\.\. (\S+) bohr', text)[1])
    return row


def collect(directory):
    """Read each matching deck, completed output and raw Cartesian derivative."""
    rows = {}
    for name, deck in inputs():
        key, job = name.rsplit('/', 1)
        path = directory/name
        row = rows.setdefault(key, dict(steps=[], energies=[], gradients=[], roots=[]))
        if (path/'calc.inp').read_text() != deck:
            raise ValueError(f'unexpected input in {path}')
        text = (path/'calc.out').read_text()
        try:
            root = root_character(deck, text)
        except ValueError as exc:
            raise ValueError(f'{path}: {exc}') from exc
        energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', text)[1])
        if job in ('freq', 'num'):
            row[job] = dict(root=root, energy=energy, **_frequency(path, deck, text))
        else:
            data = [s for s in (path/'calc.engrad').read_text().splitlines() if not s.startswith('#')]
            if int(data[0]) != 3 or len(data) != 14:
                raise ValueError(f'unexpected gradient file in {path}')
            if abs(float(data[1])-energy) > 1.e-8:
                raise ValueError(f'gradient total inconsistent with output energy in {path}')
            if float(job) == 0.:
                points = re.findall(r'Total number of grid points\s*\.\.\.\s*(\d+)', text)
                row['grid_points'] = [int(n) for n in points]
            row['steps'].append(float(job))
            row['energies'].append(float(data[1]))
            row['gradients'].append(float(data[2+AXIS]))
            row['roots'].append(root)
    return dict(axis=AXIS, cases=rows)


def probes(data=None):
    """Report signed O-y curvatures, including ORCA's triplet fallback flag."""
    if data is None:
        data = json.loads(FIXTURE.read_text())
    axis = data['axis']
    for name, row in data['cases'].items():
        e = dict(zip(row['steps'], row['energies']))
        g = dict(zip(row['steps'], row['gradients']))
        for step in row['steps']:
            if step <= 0:
                continue
            rec = dict(case=name, step=step,
                       energy_fd=((e[step]-e[0])+(e[-step]-e[0]))/step**2,
                       gradient_fd=(g[step]-g[-step])/(2*step))
            if 'freq' in row:
                rec.update(freq=row['freq']['hessian_upper'][axis][0],
                           numerical=row['freq']['numerical'])
            if 'num' in row:
                rec['num_freq'] = row['num']['hessian_upper'][axis][0]
            yield rec


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path, help='create a new directory with the input decks')
    group.add_argument('--collect', type=Path, help='read completed runs and emit JSON')
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for key, value in inputs():
            target = args.write/key
            target.mkdir(parents=True)
            (target/'calc.inp').write_text(value)
    elif args.collect:
        print(json.dumps(collect(args.collect), indent=2, allow_nan=False))
    else:
        for probe in probes():
            print(json.dumps(probe, allow_nan=False))
