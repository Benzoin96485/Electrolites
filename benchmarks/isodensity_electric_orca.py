"""ORCA 7 finite fields with self-consistent ISODENSITY cavities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import moist_electric_orca as fields
from benchmarks import moist_hessian_orca as nuclear


@dataclass(frozen=True)
class Case:
    key: str
    point: bool = True
    cavity: str = 'ISODENSITY'

    def deck(self, k=0, step=None):
        job = 'NumFreq' if step else 'EnGrad'
        return iso.deck(self.key, k, job, step, full=True)


CASES = {key: Case(key) for key in iso.KEYWORDS}
DATA = Path(__file__).with_name('data')/'isodensity_electric_orca7.json'


def reference(name, folder, exe, workers, resume):
    case = CASES[name]

    def point(job):
        label = job[0]
        completed = resume and (folder/label/'case.property.txt').is_file()
        return fields._point(case, folder, None if completed else exe, job)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(point, fields.inputs(case)))
    return dict(input=fields._deck(case, False), rows=rows)


def _steps(key):
    if key == 'cpcm':
        return nuclear.STEPS
    if key in ('mix', 'gost'):
        return (*nuclear.STEPS, .000625, .0003125)
    return (.00125,)


def read(path=DATA):
    data = json.loads(path.read_text())
    if (data['program'] != 'ORCA 7.0.0' or data['units'] != 'atomic'
            or data['columns'] != fields.COLUMNS or not data['cases']
            or not set(data['cases']).issubset(CASES)):
        raise ValueError('expected ORCA 7.0.0 isodensity field data')
    for key, row in data['cases'].items():
        case = CASES[key]
        x = np.array([f for _, f, _ in fields.inputs(case)])
        y = np.asarray(row['rows'])
        if (row['input'] != fields._deck(case, False)
                or y.shape != (len(x), 18) or not np.isfinite(y).all()
                or not np.array_equal(x, y[:, :3]) or np.any(y[:, -2] < 0.)
                or np.any(y[:, -1] <= 0.) or np.any(y[:, -1] != y[:, -1].astype(int))):
            raise ValueError(f'invalid field series for {key}')
        if 'numfreq' in row:
            if tuple(r['step'] for r in row['numfreq']) != _steps(key):
                raise ValueError(f'unexpected frequency displacements for {key}')
            for f in row['numfreq']:
                if (np.shape(f['dipole']) != (9, 3) or np.shape(f['mass']) != (3,)
                        or min(f['mass']) <= 0. or f['mass'] != row['numfreq'][0]['mass']
                        or np.shape(f['frequency']) != (3,) or np.shape(f['ir']) != (3,)
                        or [len(v) for v in f['hessian']] != list(range(9, 0, -1))
                        or not np.isfinite(np.concatenate([*f['hessian'], *f['dipole'],
                                                            f['mass'], f['frequency'], f['ir']])).all()):
                    raise ValueError(f'invalid NumFreq data for {key}')
    return data['cases']


def compare(name, data, gpu=False, step=.0003, order=4, source='mixed'):
    """Compare direct field observables, tensor estimates and projected activities."""
    from electrolites import isodensity_electric as electric
    from electrolites import isodensity_hessian, vibrations

    source = source if name in ('nle', 'nlelocal') else None
    mf = iso._reference(name, gpu, nle_source=source)
    r = electric.raman_response(mf, step=step, order=order)
    h = isodensity_hessian.analyze(mf)
    y = np.asarray(data['rows'])
    maximum = fields._maximum
    changes = np.flatnonzero(y[:, -1] != y[0, -1])
    result = dict(case=name, gpu=gpu, source=source, orbital=float(y[:, -2].max()),
                  energy=float(mf.e_tot)-y[0, 3], points=r['points'],
                  orca_points=int(y[0, -1]), branches=r['branches'],
                  gradient=maximum(h['gradient'].ravel()-y[0, 4:13]),
                  dipole=maximum(r['dipole']-y[0, 13:16]), changes=changes.tolist(),
                  volume_response=maximum(r['surface_response']['volume']),
                  medium_beta=maximum(r['beta_terms']['medium']))
    for label in ('field_residual', 'second_residual', 'translation', 'beta_difference',
                  'permutation_error', 'stencil_evaluations', 'step', 'order'):
        result[label] = r[label]
    target = dict(dipole=r['dipole'], polarizability=r['polarizability'],
                  energy_alpha=r['polarizability'], apt=h['dipole_derivative'].reshape(9, 3),
                  beta=r['hyperpolarizability'], energy_beta=r['hyperpolarizability'],
                  derivative=r['derivative'].reshape(9, 3, 3))
    if 'numfreq' in data:
        freq = data['numfreq']
        projected = vibrations.raman_modes(mf.mol, h['hessian'], r['derivative'], mass=freq[0]['mass'])
        modes = fields._modes(mf.mol, freq)
        result['numfreq_apt'] = maximum(target['apt']-freq[-1]['dipole'])
    for label, measured in fields.estimates(data).items():
        out = result[str(label)] = {k: maximum(v-target[k]) for k, v in measured.items()}
        if 'numfreq' in data:
            activity, depol = fields._activities(modes, measured['derivative'])
            out.update(activity=maximum(projected['activity']-activity),
                       depolarization=maximum(projected['depolarization']-depol))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--frequencies', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--source', choices=['potential', 'mixed'], default='mixed')
    parser.add_argument('--step', type=float, default=.0003)
    parser.add_argument('--order', type=int, choices=(2, 4), default=4)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--select', nargs='+', choices=CASES)
    args = parser.parse_args()
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        data = {}
        for key in args.select or CASES:
            data[key] = reference(key, args.folder/key, exe, args.workers, args.resume)
            rows = np.array(data[key]['rows'])
            print(key, len(rows), np.unique(rows[:, -1], return_counts=True),
                  rows[:, -2].max(), flush=True)
            if args.frequencies:
                samples = data[key]['numfreq'] = []
                for step in _steps(key):
                    directory = args.folder/key
                    done = args.resume and (directory/f'full{step}'/'case.hess').is_file()
                    samples.append(nuclear._job(CASES[key], directory, None if done else exe, step=step))
            fields.save(args.data, data)
        return
    data = read(args.data)
    for key in args.select or data:
        result = compare(key, data[key], args.gpu, args.step, args.order, args.source)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
