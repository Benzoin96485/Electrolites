"""Independent EnGrad, full NumFreq and IR checks for fixed-radius MOIST.

Without arguments replay the archived controls. Pass a new directory and
--orca /path/to/orca for serial ORCA 7 jobs.
Omit --orca for exact-input replay. --numfreq adds all 18 displacements
at each increment. --save stores the extracted numerical references.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf

from benchmarks.draco_hessian_orca import _read
from benchmarks.isodensity_orca import (
    KEYWORDS, OFFSETS, STEP, _direction, _geometry, _prepare, deck, pressure_scan,
)
from benchmarks.moist import model
from electrolites import moist, moist_hessian, pressure


@dataclass(frozen=True)
class Case:
    key: str
    cavity: str = 'DROP'
    point: bool = False

    def deck(self, k=0, step=None):
        cavity = 'SVDW-DROP' if self.cavity == 'DROP' else self.cavity
        job = 'NumFreq' if step else 'EnGrad'
        return deck(self.key, k, job, step, full=True, cavity=cavity, point=self.point, points=110)

    def scf(self, gpu, source=None, mol=None):
        if mol is None:
            mol = _geometry(self.key)
        name, eps, other, load = model(dict(keywords=KEYWORDS[self.key]))
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        if gpu:
            mf = mf.to_gpu()
            mf.direct_scf = False
        mf = moist.attach(mf, name, eps, lebedev_order=17, cavity=self.cavity,
                          scheme='ORCA7' if self.cavity == 'DROP' else None,
                          point_potential=self.point, nle_source=source, **other)
        if load:
            mf = pressure.attach(mf, **load)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=300)
        if not mf.converged:
            raise RuntimeError('unconverged MOIST SCF')
        return mf


CASES = {key: Case(key) for key in ('cpcm', 'cosmo', 'iefpcm', 'ssvpe', 'dpcm', 'slic',
                                    'lpb', 'nh2', 'mix', 'nle')}
CASES.update({'ief-iswig': Case('iefpcm', 'ISWIG'), 'slic-point': Case('slic', point=True),
              'dpcm-iswig': Case('dpcm', 'ISWIG', True), 'nle-iswig': Case('nle', 'ISWIG')})
STEPS = (.005, .0025, .00125)
UNITS = dict(engrad='Eh and Eh/bohr', hessian='Eh/bohr^2', dipole='e', frequency='cm^-1',
             ir='km/mol', mass='amu', step='bohr')
DATA = Path(__file__).with_name('data')/'moist_hessian_orca7.json'


def save(path, cases):
    data = dict(program='ORCA 7.0.0', direction=_direction().tolist(), step=STEP,
                units=UNITS, cases=cases)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def read(path=DATA):
    data = json.loads(path.read_text())
    if (data['program'] != 'ORCA 7.0.0' or data['step'] != STEP or data['units'] != UNITS
            or not np.allclose(data['direction'], _direction(), atol=1.e-14, rtol=0.)):
        raise ValueError('unexpected ORCA reference settings')
    for name, case in data['cases'].items():
        if (name not in CASES or case['input'] != CASES[name].deck()
                or [r['offset'] for r in case['engrad']] != list(OFFSETS)):
            raise ValueError(f'unexpected ORCA input or stencil for {name}')
        for row in case['engrad']:
            if (np.shape(row['values']) != (10,) or row['points'] <= 0
                    or not np.isfinite([*row['values'], row['orbital']]).all()):
                raise ValueError(f'invalid EnGrad record for {name}')
        previous = np.inf
        for row in case['numfreq']:
            if (not 0. < row['step'] < previous
                    or row['mass'] != case['numfreq'][0]['mass'] or len(row['mass']) != 3
                    or min(row['mass']) <= 0. or np.shape(row['dipole']) != (9, 3)
                    or [len(r) for r in row['hessian']] != list(range(9, 0, -1))
                    or np.shape(row['frequency']) != (3,) or np.shape(row['ir']) != (3,)
                    or not np.isfinite(np.concatenate([*row['hessian'], *row['dipole'],
                                                        row['mass'], row['frequency'],
                                                        row['ir']])).all()):
                raise ValueError(f'invalid NumFreq record for {name}')
            previous = row['step']
    return data['cases']


def _job(case, directory, exe, k=0, step=None):
    inp = case.deck(k, step)
    path = directory/(f'full{step}' if step else f'point{k:+d}')
    return _measurement(case, path, inp, exe, k, step)


def _measurement(case, path, inp, exe, k=0, step=None, *, component=None, lebedev_points=None,
                 ri=False):
    """Read an EnGrad or NumFreq calculation with a known model and geometry."""
    out = _prepare(path, inp, exe)
    echo = re.findall(r'^\| *\d+> (.*)$', out, flags=re.M)
    if echo[:-1] != inp.splitlines():
        raise ValueError(f'unexpected ORCA input echo at {path}')
    labels = {'iefpcm': 'IEF-PCM', 'ssvpe': 'SS(V)PE', 'nle': 'NONLOCAL', 'nh2': 'CPCM',
              'gost': 'GOSTSHYP', 'nlelocal': 'NONLOCAL',
              'mix': 'CPCM + PV + GOSTSHYP'}
    label = component or labels.get(case.key, case.key.upper())
    cavity = {'DROP': 'SVDW-DROP', 'ISODENSITY': 'ISODENSITY-DROP',
              'ISWIG': 'ISWIG', 'CFC-DROP': 'CFC-DROP'}[case.cavity]
    esp = 'point,' if ri else 'point' if case.point else 'Gaussian'
    lebedev = 'num_leb' if case.cavity == 'ISWIG' else 'Number of Leb. points'

    def field(name):
        items = re.findall(re.escape(name)+r'\s+\.\.\.\s+(\S+)', out)
        if not items:
            raise ValueError(f'missing ORCA {name} at {path}')
        return items[-1]

    has_solvent = case.key not in ('gost', 'pv')
    points = str(lebedev_points or (170 if case.cavity == 'ISODENSITY' else 110))
    if (not re.search(rf'^\s*Components used: {re.escape(cavity)} CAVITY, {re.escape(label)}\s*$',
                      out, flags=re.M) or field(lebedev) != points
            or ri and not re.search(r'^\s*ESP integrals\s+\.\.\.\s+point, RI-J\s*$', out, re.M)
            or has_solvent and (field('ESP integrals') != esp or float(field('Epsilon')) != 78.355)):
        raise ValueError(f'unexpected ORCA model at {path}')
    mol = _geometry(case.key)
    if step:
        if out.count('Calculating gradient on displaced geometry') != 18:
            raise ValueError(f'incomplete ORCA NumFreq at {path}')
        data, h, dipole = _read(path, inp)
        ir = (path/'case.hess').read_text().split('$ir_spectrum\n')[1].split('\n\n')[0]
        ir = np.array([row.split() for row in ir.splitlines()[1:]], float)
        if (ir.shape != (9, 6) or dipole.shape != (9, 3)
                or not np.isfinite(np.r_[h.ravel(), ir.ravel(), dipole.ravel()]).all()
                or data['atoms'] != mol.elements
                or not np.allclose(data['bohr'], mol.atom_coords(), atol=1.e-9, rtol=0.)
                or not np.allclose(data['frequency'], ir[:, 0], atol=.006, rtol=0.)):
            raise ValueError(f'unexpected ORCA frequency data at {path}')
        return dict(step=step, mass=data['mass'], hessian=data['hessian_upper'],
                    dipole=dipole.tolist(), frequency=data['frequency'][6:], ir=ir[6:, 2].tolist())
    raw = [s for s in (path/'case.engrad').read_text().splitlines()
           if s.strip() and not s.lstrip().startswith('#')]
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-0-9.]+)', out)[-1])
    xyz = np.column_stack((mol.atom_charges(), mol.atom_coords()+k*STEP*_direction()))
    orbital = float(field('Last Orbital Gradient'))
    if (len(raw) != 14 or int(raw[0]) != 3 or abs(float(raw[1])-final) > 1.e-9
            or not np.isfinite([orbital, *map(float, raw[1:11])]).all()
            or not np.allclose(np.array([s.split() for s in raw[11:]], float), xyz,
                               atol=1.e-7, rtol=0.)):
        raise ValueError(f'unexpected ORCA gradient at {path}')
    return dict(offset=k, values=list(map(float, raw[1:11])), orbital=orbital,
                points=int(field('Grid points')))


def reference(case, directory, exe, steps, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        displacements = [pool.submit(_job, case, directory, exe, k) for k in OFFSETS]
        frequencies = [pool.submit(_job, case, directory, exe, step=t) for t in steps]
        return dict(input=case.deck(), engrad=[f.result() for f in displacements],
                    numfreq=[f.result() for f in frequencies])


def compare(case, data, gpu=False, source=None, axis=None):
    """Compare individual Cartesian derivatives and two independent energy stencils."""
    if case.deck() != data['input']:
        raise ValueError('the ORCA reference uses a different input')
    mf = case.scf(gpu, source)
    samples = data['numfreq']
    result = moist_hessian.vibrational(mf, mass=samples[0]['mass'] if samples else None)
    h = result['hessian'].transpose(0, 2, 1, 3).reshape(9, 9)
    apt = result['dipole_derivative'].reshape(9, 3)
    g = result['gradient'].ravel()
    direct = {r['offset']: np.array(r['values']) for r in data['engrad']}
    out = dict(energy=float(mf.e_tot)-direct[0][0], gradient=abs(g-direct[0][1:]).max(),
               points=result['points'], response=result['response_residual'])
    if axis is not None:
        if case.key != 'mix' or not samples:
            raise ValueError('the pressure scan needs mix with NumFreq references')

        def reference(key, gpu, mol):
            return case.scf(gpu, source, mol)

        out['scan'] = pressure_scan(case.key, mf, h, gpu, axis, reference=reference,
                                    steps=[s['step'] for s in samples])
    v = _direction().ravel()
    for k in (2, 1):
        p, m, pp, mm = (direct[i*k]-direct[0] for i in (1, -1, 2, -2))
        step = STEP*k
        first = (8.*(p-m)-pp+mm)/(12.*step)
        second = (16.*(p+m)-pp-mm)/(12.*step**2)
        out[str(step)] = dict(gradient_derivative=abs(h @ v-first[1:]).max(),
                              curvature=v @ h @ v-second[0], slope=g @ v-first[0])

    def errors(a, b, f, ir):
        return dict(hessian=abs(a-h).max(), dipole=abs(b-apt).max(),
                    frequency=abs(f-result['modes']['frequency']).max(),
                    ir=abs(ir-result['modes']['ir_intensity']).max())

    previous = {}
    for ref in samples:
        t = ref['step']
        a = np.empty_like(h)
        for i, values in enumerate(ref['hessian']):
            a[i, i:] = a[i:, i] = values
        values = previous[t] = [a, *[np.array(ref[key]) for key in ('dipole', 'frequency', 'ir')]]
        row = out[f'full{t}'] = errors(*values)
        if 2.*t in previous:
            row['extrapolated'] = errors(*[(4.*x-y)/3. for x, y in zip(values, previous[2.*t])])
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path, nargs='?')
    cli.add_argument('--data', type=Path, help='replay extracted references')
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--axis', type=int, choices=range(9),
                     help='repeat the mix pressure switch scan for one Cartesian coordinate')
    cli.add_argument('--numfreq', action='store_true')
    cli.add_argument('--steps', nargs='+', type=float, default=STEPS)
    cli.add_argument('--orca-only', action='store_true')
    cli.add_argument('--select', nargs='+', choices=CASES)
    cli.add_argument('--save', type=Path)
    args = cli.parse_args()
    if args.axis is not None and (args.select != ['mix'] or args.orca_only):
        cli.error('--axis requires --select mix and a local comparison')
    if args.data and args.folder:
        cli.error('choose either an extracted reference file or a raw calculation directory')
    if not args.folder and (args.orca or args.save or args.numfreq or args.orca_only):
        cli.error('supply the directory containing the ORCA calculations')
    if args.workers < 1 or any(not np.isfinite(t) or t <= 0. for t in args.steps):
        cli.error('workers and increments must be positive and finite')
    exe = args.orca.resolve() if args.orca else None
    archive = {} if args.folder else read(args.data or DATA)
    for name in args.select or (CASES if args.folder else archive):
        case = CASES[name]
        steps = sorted(set(args.steps), reverse=True) if args.numfreq else ()
        if args.folder:
            archive[name] = reference(case, args.folder/name, exe, steps, args.workers)
        elif name not in archive:
            cli.error(f'no stored reference for {name}')
        data = archive[name]
        record = dict(case=name, gpu=args.gpu, orbital=max(z['orbital'] for z in data['engrad']),
                      orca_points=sorted({z['points'] for z in data['engrad']}))
        if not args.orca_only:
            record.update(compare(case, data, args.gpu, axis=args.axis))
            if case.key == 'nle':
                record['mixed'] = compare(case, data, args.gpu, 'mixed')
        print(json.dumps(record), flush=True)
    if args.save:
        save(args.save, archive)


if __name__ == '__main__':
    main()
