"""Native ORCA 7 EnGrad and individual surface records for DROP weight pruning."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import moist_hessian_orca as ref
from benchmarks.moist import model


DATA = Path(__file__).with_name('data')/'drop_pruning_orca7.json'


@dataclass(frozen=True)
class Case:
    level: int
    points: int = 110
    cavity: str = 'DROP'
    key: str = 'cpcm'
    point: bool = True
    preset: str = ''
    stencil: bool = False
    step: float = iso.STEP

    @property
    def offsets(self):
        return (0, -2, -1, 1, 2) if self.stencil else (0,)

    def deck(self, offset=0):
        cavity = 'SVDW-DROP' if self.cavity == 'DROP' else self.cavity
        text = iso.deck(self.key, offset*self.step/iso.STEP, full=True,
                        cavity=cavity, point=self.point, points=self.points)
        text = text.replace('1e-9', '1e-11').replace('1e-10', '1e-12')
        text = text.replace('%moist\n', '%moist\n %pcm\n  Solver iterative\n  Storage dense\n'
                            '  Solver_MaxIter 1000\n  Solver_Restart 40\n  Solver_Tol 1e-12\n end\n')
        if self.preset:
            text = text.replace(' %drop\n  WLeb_Prune 0\n end\n', '')
            if self.preset != 'default':
                text = text.replace('SVDW-DROP\n', f'SVDW-DROP {self.preset}\n')
                text = text.replace(f' Num_Leb {self.points}\n', ' ESP exact\n')
            return text
        return text.replace('WLeb_Prune 0', f'WLeb_Prune {self.level}')

    def scf(self, gpu=False):
        from pyscf import scf
        from pyscf.dft import gen_grid
        from electrolites import moist, pressure
        mol = iso._geometry(self.key)
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        if gpu:
            mf = mf.to_gpu()
            mf.direct_scf = False
        method, eps, settings, load = model(dict(keywords=iso.KEYWORDS[self.key]))
        order = next(k for k, n in gen_grid.LEBEDEV_ORDER.items() if n == self.points)
        mf = moist.attach(mf, method, eps, cavity=self.cavity, scheme='ORCA7',
                          point_potential=self.point, lebedev_order=order, wleb_prune=self.level,
                          drop_tolerance=1.e-13 if self.level == 0 else None, **settings)
        if load:
            mf = pressure.attach(mf, **load)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=300)
        if not mf.converged:
            raise RuntimeError(f'unconverged solution for {self}')
        return mf


CASES = {f'{cavity.lower()}-{level}': Case(level, cavity=cavity)
         for cavity in ('DROP', 'ISODENSITY') for level in range(6)}
CASES.update({
    'default': Case(2, preset='default'),
    'fast': Case(4, 86, preset='FASTMOIST'),
    'veryfast': Case(5, 50, preset='VERYFASTMOIST'),
    'explicit-86': Case(4, 86),
    'explicit-50': Case(5, 50),
    'dense-302': Case(5, 302),
    'dense-590': Case(5, 590),
    'dense-974': Case(5, 974, stencil=True),
    'fine-974': Case(5, 974, stencil=True, step=.00025),
    'iso-590': Case(5, 590, 'ISODENSITY', stencil=True),
    'nh2': Case(5, key='nh2', point=False),
    'mix': Case(5, key='mix', stencil=True),
    'slic': Case(4, key='slic', point=False),
})


def _surface(case, path):
    data = (path/('case.slic' if case.key == 'slic' else 'case.cpcm')).read_text().splitlines()
    index, = [i for i, line in enumerate(data) if line.strip().startswith('X ') and 'potential' in line]
    columns = data[index].split()
    if columns[:9] != 'X Y Z area potential charge Switch_F xi atom'.split():
        raise ValueError(f'unexpected ORCA surface header in {path}')
    raw = np.asarray([line.split() for line in data[index+1:] if line.strip()], dtype=float)
    if raw.shape != (int(data[1].split()[0]), len(columns)) or not np.isfinite(raw).all():
        raise ValueError(f'incomplete surface in {path}')
    return raw[:, [0, 1, 2, 3, 6, 7, 8]].tolist()


def _measure(case, path, exe, k):
    text = case.deck(k)
    row = ref._measurement(case, path, text, exe, k=k*case.step/iso.STEP,
                           lebedev_points=case.points)
    row['offset'] = k
    out = (path/'case.out').read_text()
    tol, = re.findall(r'Main tolerance\s+\.\.\.\s+(\S+)', out)
    if float(tol) != 1.e-13:
        raise ValueError(f'unexpected DROP tolerance in {path}')
    row['medium'] = float(re.findall(r'MOIST Solvation\s+:\s+(\S+) Eh', out)[-1])
    if case.key == 'mix':
        raw = (path/'case.cpcm').read_text()
        volume, = re.findall(r'^\s*(\S+)\s+# Volume\s*$', raw, re.M)
        row['pressure'] = [float(volume)]
        for term in ('PV', 'GOSTSHYP', 'CPCM'):
            value, = re.findall(rf'^\s*{term}\s+:\s+(\S+) Eh', out, re.M)
            row['pressure'].append(float(value))
    return row


def generate(folder, exe, names, workers):
    cases = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in names:
            case = CASES[name]
            jobs = [pool.submit(_measure, case, folder/name/f'k{k:+}', exe, k)
                    for k in case.offsets]
            rows = [j.result() for j in jobs]
            table = _surface(case, folder/name/'k+0')
            if case.stencil:
                from scipy.spatial import cKDTree
                xyz = np.asarray(table)
                # The owner label as a fourth coordinate separates close points
                # projected from different atoms by at least one unit.
                tree = cKDTree(xyz[:, [0, 1, 2, 6]])
                for row in rows[1:]:
                    view = np.asarray(_surface(case, folder/name/f"k{row['offset']:+}"))
                    distance, ids = tree.query(view[:, [0, 1, 2, 6]])
                    row['same_grid'] = (len(view) == len(table) == len(set(ids))
                                        and np.array_equal(view[:, 6], xyz[ids, 6])
                                        and float(distance.max()) < .04)
            cases[name] = dict(input=case.deck(), step=case.step, engrad=rows, surface=table)
            print(name, flush=True)
    return dict(program='ORCA 7.0.0', units='atomic', cases=cases)



def read(path=DATA):
    archive = json.loads(path.read_text())
    if (archive['program'] != 'ORCA 7.0.0' or archive['units'] != 'atomic'
            or not archive['cases'] or not set(archive['cases']) <= CASES.keys()):
        raise ValueError('unexpected ORCA pruning reference')
    for name, data in archive['cases'].items():
        case = CASES[name]
        if (case.deck() != data['input'] or data['step'] != case.step
                or tuple(r['offset'] for r in data['engrad']) != case.offsets):
            raise ValueError(f'unexpected input or incomplete stencil for {name}')
        rows = np.asarray(data['surface'])
        if (rows.shape != (data['engrad'][0]['points'], 7) or not np.isfinite(rows).all()
                or np.any(rows[:, 3:6] < 0.) or np.any(rows[:, 4] > 1.)
                or not np.isin(rows[:, 6], [0., 1., 2.]).all()):
            raise ValueError(f'invalid surface for {name}')
        for row in data['engrad']:
            if case.key == 'mix':
                volume, pv, gost, cpcm = row['pressure']
                if (not np.isfinite(row['pressure']).all() or min(volume, pv, gost) <= 0.
                        or abs(pv+gost+cpcm-row['medium']) > 1.e-12):
                    raise ValueError('invalid pressure decomposition')
            if row['offset'] and (not isinstance(row['same_grid'], bool)
                                  or row['same_grid'] and row['points'] != len(rows)):
                raise ValueError(f'invalid displaced point assignment for {name}')
            if (np.shape(row['values']) != (10,) or row['points'] < 1 or row['orbital'] < 0.
                    or not np.isfinite([*row['values'], row['medium'], row['orbital']]).all()):
                raise ValueError(f'invalid energy or gradient for {name}')
    return archive['cases']


def compare(name, data, gpu=False):
    from scipy.spatial import cKDTree
    from electrolites._population import host
    mf = CASES[name].scf(gpu)
    gradient = host(mf.nuc_grad_method().kernel())
    solvent = mf.with_solvent
    surface = solvent._host
    medium = float(solvent.e)
    if hasattr(mf, 'with_pressure'):
        medium += mf.with_pressure.e_pv+mf.with_pressure.e_gostshyp
    reference = np.asarray(data['surface'])
    state = surface._state
    observed = np.column_stack((surface['grid_coords'], state['owner']))
    distance, ids = cKDTree(reference[:, [0, 1, 2, 6]]).query(observed)
    if (len(ids) != len(reference) or len(set(ids)) != len(ids)
            or not np.array_equal(state['owner'], reference[ids, 6])):
        raise ValueError(f'inconsistent native point selection or assignment for {name}')
    center = data['engrad'][0]
    result = dict(name=name, gpu=gpu, points=len(ids), distance=float(distance.max()),
                  active=int(np.count_nonzero(abs(state.get('area_slope', 1.)-1.) > 1.e-6)),
                  energy=float(mf.e_tot)-center['values'][0], medium=medium-center['medium'],
                  gradient=float(max(abs(gradient.ravel()-center['values'][1:]))))
    if 'pressure' in center:
        from electrolites.pressure import GPA
        v, pv, gost, cpcm = center['pressure']
        # Report a diagnostic from native pV/V and the input pressure.
        # Leave the energy, medium energy and gradient in their original units.
        pressure_ratio = 2.*GPA*v/pv
        result.update(pressure_scale_shift=(pressure_ratio-1.)*(pv+gost),
                      pv=mf.with_pressure.e_pv-pv, gost=mf.with_pressure.e_gostshyp-gost,
                      cpcm=float(solvent.e)-cpcm, volume=mf.with_pressure.volume()-v)
    for i, key in enumerate(('area', 'switch_fun', 'charge_exp'), start=3):
        result[key] = float(abs(surface[key]-reference[ids, i]).max())
    if len(data['engrad']) > 1:
        result['same_grid'] = all(r['same_grid'] for r in data['engrad'][1:])
        if not result['same_grid']:
            return result
        e = {r['offset']: r['values'][0] for r in data['engrad']}
        for scale in (1, 2):
            result[f'slope_{scale}'] = float(np.sum(gradient*iso._direction())
                                              -(e[scale]-e[-scale])/(2.*scale*data['step']))
        result['direction'] = (4.*result['slope_1']-result['slope_2'])/3.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--select', nargs='+', choices=CASES)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        data = generate(args.folder, exe, args.select or CASES, args.workers)
        text = json.dumps(data, allow_nan=False, separators=(',', ':'))
        args.data.write_text(text.replace('],[', '],\n[')+'\n')
        return
    data = read(args.data)
    for name in args.select or data:
        print(json.dumps(compare(name, data[name], args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
