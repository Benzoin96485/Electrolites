"""ORCA 7 native GFN frequency, Cartesian dipole and spectrum controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_qfield_orca as qf
from benchmarks.vibrations import hessian_data

electric = qf.electric
DATA = Path(__file__).with_name('data')/'gfn_ir_orca7.json'
STEPS = dict(default=.005, coarse=.002, fine=.001)
METHODS = {
    'gfn1': 'GFN1/water/gas/300', 'gfn2': 'GFN2/water/gas/300',
    'regular': 'GFN2/water/regular/300', 'hot': 'GFN2/water/gas/12000',
    'alpb1': 'GFN1/water/alpb/300', 'alpb2': 'GFN2/water/alpb/300',
    'gost': 'GFN2/water/gostshyp/300', 'joint': 'GFN1/water/joint/300',
    'cation': 'GFN1/ammonium/iefpcm/300', 'anion': 'GFN2/formate/cpcm/300',
    'sp1': 'spGFN1/oh/lpb/1500', 'sp2': 'spGFN2/oh/slic/1500',
    'spin': 'spGFN2/oh/gas/1500', 'metal': 'GFN2/fecl2/gas/5000',
}
DEFAULT = ('gfn1', 'gfn2', 'alpb2', 'sp2', 'cation', 'spin', 'joint')


@dataclass(frozen=True)
class Series:
    base: str

    @property
    def system(self):
        return electric.SERIES[self.base]

    def deck(self, step):
        job = 'Freq' if step == 'default' else 'NumFreq'
        inp = qf.Series(self.base, tight=True).deck('zero').replace(' SP ', f' {job} ')
        inp = inp.replace('Quadrupole true ', '')
        if step != 'default':
            h = f'{STEPS[step]:.3f}'.lstrip('0')
            control = f'%freq CentralDiff true Increment {h} TransInvar false NumHessTransInvar false end\n'
            inp = inp.replace('%elprop', control+'%elprop')
        return inp


SERIES = {key: Series(name) for key, name in METHODS.items()}
CASES = {key+'/'+step: (s, step) for key, s in SERIES.items()
         for step in STEPS if step != 'default' or key in DEFAULT}
META = dict(program=qf.META['program'], moist=qf.META['moist'], steps=STEPS,
            units=dict(energy='Eh', step='bohr', dipole_derivative='e', mass='amu',
                       hessian='Eh/bohr^2', frequency='cm^-1', intensity='km/mol'))


def _translation(s, step):
    return step == 'default' and s.system.geometry[0] == 0


def _record(folder, key, exe):
    s, step = CASES[key]
    path, inp = folder/key, s.deck(step)
    if exe is not None:
        electric._execute(path, exe, inp)
    code = int((path/'returncode').read_text())
    text = electric._input(path, inp)
    case = s.system
    special = case.model in ('gas', 'alpb')
    if (code or 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or ('Using special xTB SCF mixer' in text) != special
            or ('Setting regular ORCA SCF and ShellPairData' in text) != case.moist
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(case.base.gfn)+r'-xTB\b', text)):
        raise ValueError(f'bad native SCF at {key} (status {code})')
    if case.moist:
        label = {'iefpcm': 'IEF-PCM', 'joint': 'SLIC + PV + GOSTSHYP'}.get(
            case.model, case.model.upper())
        if 'Components used: SVDW-DROP CAVITY, '+label not in text or META['moist'] not in text:
            raise ValueError(f'unexpected MOIST model at {key}')
    atoms, xyz = electric.pv._coords(case.geometry)
    translated = _translation(s, step)
    count = text.count('Calculating gradient on displaced geometry')
    observed = re.findall(r'Numerical increment\s+\.\.\.\s+(\S+) bohr', text)
    origin = electric._triplet(text, r'Position of electric origin\s+\.\.\.(?!\s*\()')
    if ('ORCA NUMERICAL FREQUENCIES' not in text
            or ('Switching to Numerical Hessian!' in text) != (step == 'default')
            or not re.search(r'Central differences\s+\.\.\. used', text)
            or re.findall(r'Translation invariance\s+\.\.\. ((?:not )?used)', text)
               != ['used' if translated else 'not used']
            or list(map(float, observed)) != [STEPS[step]]
            or count != 6*(len(atoms)-int(translated))
            or abs(origin-np.array(qf.ORIGIN)/electric.gf.BOHR).max() > 6.e-7):
        raise ValueError(f'invalid frequency settings at {key}')
    hess = (path/'calc.hess').read_text()

    def rows(name):
        block = hess.split('$'+name+'\n')[1].split('\n\n')[0].splitlines()
        return block[1:]

    data = hessian_data(path, inp, rows)
    apt = np.array([v.split() for v in rows('dipole_derivatives')], float)
    ir = np.array([v.split() for v in rows('ir_spectrum')], float)
    if (data['atoms'] != atoms or np.max(abs(xyz-data['bohr'])) > 1.e-9
            or ir.shape != (3*len(atoms), 6) or not np.isfinite(ir).all()
            or np.max(abs(ir[:, 0]-data['frequency'])) > .006):
        raise ValueError(f'invalid frequency output at {key}')
    energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)
    table = text.split('IR SPECTRUM')[1].split('* The epsilon')[0]
    printed = re.findall(r'^\s*(\d+):\s+(\S+)\s+\S+\s+(\S+)', table, re.M)
    if not printed:
        raise ValueError(f'missing IR spectrum at {key}')
    for mode, freq, intensity in printed:
        i = int(mode)
        if abs(float(freq)-ir[i, 0]) > .006 or abs(float(intensity)-ir[i, 2]) > .006:
            raise ValueError(f'inconsistent IR spectrum at {key}')
    return key, dict(input=inp, count=count, translated=translated, energy=float(energy),
                     mass=data['mass'], hessian=data['hessian_upper'], frequency=data['frequency'],
                     dipole_derivative=apt.tolist(), intensity=ir[:, 2].tolist())


def _matrix(row):
    h = np.zeros((len(row['frequency']),)*2)
    h[np.triu_indices(len(h))] = np.concatenate(row['hessian'])
    return h+np.triu(h, 1).T


def _validate(data):
    rows = data['rows']
    if data['meta'] != META or rows.keys() != CASES.keys():
        raise ValueError('inconsistent GFN IR archive')
    for key, (s, step) in CASES.items():
        row = rows[key]
        trans = _translation(s, step)
        n = len(electric.pv._coords(s.system.geometry)[0])
        m = 3*n
        if (row['input'] != s.deck(step) or row['translated'] != trans
                or row['count'] != 6*(n-int(trans)) or np.shape(row['mass']) != (n,)
                or min(row['mass']) <= 0. or np.shape(row['dipole_derivative']) != (m, 3)
                or list(map(len, row['hessian'])) != list(range(m, 0, -1))
                or np.shape(row['frequency']) != (m,) or np.shape(row['intensity']) != (m,)
                or min(row['intensity']) < 0.):
            raise ValueError(f'inconsistent frequency archive at {key}')
        a = np.array(row['dipole_derivative'])
        vals = np.r_[row['energy'], row['mass'], _matrix(row).ravel(), a.ravel(),
                     row['frequency'], row['intensity']]
        center = rows[key.split('/')[0]+'/fine']
        if (not np.isfinite(vals).all() or row['mass'] != center['mass']
                or abs(row['energy']-center['energy']) > 1.e-10):
            raise ValueError(f'inconsistent central data at {key}')
    return data


def generate(folder, exe=None, workers=1):
    if exe is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if next(folder.iterdir(), None) is not None:
            raise ValueError('use an empty folder for new native calculations')
    with ThreadPoolExecutor(workers) as pool:
        rows = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
    return _validate(dict(meta=META, rows=rows))


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def compare(key, data, device='cpu'):
    """Compare APT at each step and project on the identical ORCA Hessian."""
    from electrolites.gfn import GFN
    from electrolites.vibrations import ir_modes
    case = SERIES[key].system
    mol = electric.pv.molecule(case.geometry)
    mf = GFN(mol, case.base.gfn, field_origin=np.array(qf.ORIGIN)/electric.gf.BOHR,
             device=device, **case.base.settings()).run()
    response = mf.ir_response()
    apt = response.dipole_derivative
    base = data['rows'][key+'/fine']
    out = dict(name=key, device=device, energy=mf.e_tot-base['energy'],
               charge=response.charge_error, residual=response.residuals.max(),
               curvature=response.lowest_curvature)
    for step in STEPS:
        row = data['rows'].get(key+'/'+step)
        if row is None:
            continue
        h = _matrix(row)
        d = np.array(row['dipole_derivative']).reshape(apt.shape)
        modes = ir_modes(mol, h, apt, mass=row['mass'])
        check = ir_modes(mol, h, d, mass=row['mass'])
        freq = np.array(row['frequency'])
        pos = freq > 0.
        if pos.sum() != len(modes['frequency']):
            raise ValueError(f'inconsistent number of positive modes at {key}/{step}')
        ir = np.array(row['intensity'])[pos]
        out[step] = dict(apt=abs(d-apt).max(),
                         frequency=abs(freq[pos]-modes['frequency']).max(),
                         intensity=abs(ir-modes['ir_intensity']).max(),
                         projection=abs(ir-check['ir_intensity']).max(),
                         charge=abs(d.sum(0)-np.eye(3)*mol.charge).max())
    coarse = np.array(data['rows'][key+'/coarse']['dipole_derivative'])
    fine = np.array(base['dipole_derivative'])
    extra = ((4*fine-coarse)/3).reshape(apt.shape)
    out['extrapolated'] = abs(extra-apt).max()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--case', action='append', choices=SERIES)
    args = parser.parse_args()
    if not args.folder and (args.orca or args.write):
        parser.error('--orca and --write require --folder')
    data = generate(args.folder, args.orca, args.workers) if args.folder else read()
    if args.write:
        payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
        args.write.write_text(payload.replace('},"', '},\n"')+'\n')
        return
    for key in args.case or SERIES:
        print(json.dumps(compare(key, data, args.device), allow_nan=False))


if __name__ == '__main__':
    main()
