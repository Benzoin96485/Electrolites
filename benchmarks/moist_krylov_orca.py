"""Independent ORCA 7 controls of boundary-equation scaling, solve and storage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import moist_hessian_orca as ref
from benchmarks.moist import model as parameters


DATA = Path(__file__).with_name('data')/'moist_krylov_orca7.json'
METHODS = ('cpcm', 'cosmo', 'iefpcm', 'ssvpe', 'dpcm', 'original', 'lpb', 'slic', 'nle')
MODES = dict(dense=('dense', 'dense'), iterative=('iterative', 'dense'),
             matrix_free=('iterative', 'matrix_free'))
LABELS = dict(original='DPCM (ORIGINAL)', iefpcm='IEF-PCM', ssvpe='SS(V)PE', nle='NONLOCAL')


@dataclass(frozen=True)
class Case:
    key: str
    method: str
    cavity: str
    point: bool

    @property
    def keywords(self):
        return 'DPCM-ORIGINAL(water)' if self.method == 'original' else iso.KEYWORDS[self.method]

    @property
    def label(self):
        cavity = 'SVDW-DROP' if self.cavity == 'DROP' else self.cavity
        return f"{self.key}-{self.method}-{cavity}-{'point' if self.point else 'gaussian'}"

    @property
    def offsets(self):
        if self.key == 'dpcm' and self.cavity == 'DROP':
            return (0, -2, -1, 1, 2)
        return (0,)

    def deck(self, mode, offset=0, tight=True):
        cavity = 'SVDW-DROP' if self.cavity == 'DROP' else self.cavity
        text = iso.deck(self.key, offset, full=True, cavity=cavity, point=self.point, points=110)
        text = text.replace(iso.KEYWORDS[self.key], self.keywords)
        if tight:
            text = text.replace('1e-9', '1e-11').replace('1e-10', '1e-12')
        solver, storage = MODES[mode]
        block = (f' %pcm\n  Solver {solver}\n  Storage {storage}\n  Solver_MaxIter 1000\n'
                 '  Solver_Restart 40\n  Solver_Tol 1e-12\n end\n')
        return text.replace('%moist\n', '%moist\n'+block)

    def scf(self, mode, gpu=False, **extra):
        from pyscf import scf
        from electrolites import moist
        mol = iso._geometry(self.key)
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        if gpu:
            mf = mf.to_gpu()
            mf.direct_scf = False
        name, eps, kw, _ = parameters(dict(keywords=self.keywords))
        if self.method == 'nle':
            kw['nle_source'] = 'mixed'
        solver, storage = MODES[mode]
        mf = moist.attach(mf, name, eps, cavity=self.cavity, point_potential=self.point,
                          lebedev_order=17, scheme=None if self.cavity == 'ISWIG' else 'ORCA7',
                          solver=solver, storage=storage, solver_tol=1.e-12, solver_restart=40,
                          **kw, **extra)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=300)
        if not mf.converged:
            raise RuntimeError(f'unconverged {self.label} solution')
        return mf


CASES = {f'{name}-{cavity.lower()}': Case('dpcm' if name == 'original' else name, name, cavity,
                                           cavity != 'ISWIG')
         for name in METHODS for cavity in ('DROP', 'ISWIG', 'ISODENSITY')}
CASES.update({f'{key}-nh2': Case('nh2', key, 'DROP', True)
              for key in ('cpcm', 'iefpcm', 'original')})


def measure(case, mode, offset, folder, exe, tight):
    inp = case.deck(mode, offset, tight)
    path = folder/f'{case.label}-{mode}-{offset:+}'
    row = ref._measurement(case, path, inp, exe, k=offset, lebedev_points=110,
                           component=LABELS.get(case.method, case.method.upper()))
    out = (path/'case.out').read_text()
    settings = re.findall(r'^\s*(Solver|Storage)\s+\.\.\.\s+\d+\s+([^\n]+)$', out, re.M)
    expected = [('Solver', 'Dense')] if mode == 'dense' else [
        ('Solver', 'Iterative (GMRES)'), ('Storage', 'Dense' if mode == 'iterative' else 'Matrix-free')]
    if settings != expected:
        raise ValueError(f'unexpected solver settings {settings} at {path}')
    row['medium'] = float(re.findall(r'MOIST Solvation\s+:\s+(\S+) Eh', out)[-1])
    return row


def _surface(case, path):
    suffix = {'nle': 'nonlocal', 'original': 'dpcm_original'}.get(case.method, case.method)
    lines = (path/f'case.{suffix}').read_text().splitlines()
    index, = [i for i, s in enumerate(lines) if s.strip().startswith('X ') and 'potential' in s]
    cols = 'X Y Z area potential charge Switch_F xi atom'.split()
    if case.method not in ('cpcm', 'cosmo', 'nle'):
        cols.append('surface_charge')
    if lines[index].split() != cols:
        raise ValueError(f'invalid surface columns in {path}')
    data = np.asarray([s.split() for s in lines[index+1:] if s.strip()], dtype=float)
    count = int(lines[1].split()[0])
    if data.shape != (count, len(cols)) or not np.isfinite(data).all():
        raise ValueError(f'invalid surface data in {path}')
    return data[:, [0, 1, 2, 3, 4, 5]+([9] if len(cols) == 10 else [])].tolist()


def _point_errors(mf, reference):
    """Match point sets in Cartesian coordinates, with no ordering assumption."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from electrolites._population import host
    s = mf.with_solvent
    data = np.asarray(reference)
    surface = s._host
    # A gradient can rebuild the contour, invalidating the SCF field cache.
    v, vn = s._solute(mf.make_rdm1())
    full = s.model.charges(v, vn)
    weights = host(s.model.weights(v, vn, full)[0] if s.model.normal else s._matrix @ v)
    distance = cdist(surface['grid_coords'], data[:, :3])
    i, j = linear_sum_assignment(distance)
    missing = max(np.delete(surface['area'], i).max(initial=0.), np.delete(data[:, 3], j).max(initial=0.))
    out = dict(matched=len(i), distance=float(distance[i, j].max()), missing_area=float(missing),
               area=float(abs(surface['area'][i]-data[j, 3]).max()),
               potential=float(abs(host(v)[i]-data[j, 4]).max()),
               weight=float(abs(weights[i]-data[j, 5]).max()))
    # Only a separate surface_charge column reports the primal charge.
    # In particular, NONLOCAL writes the potential weight alone.
    if data.shape[1] == 7:
        out['apparent'] = float(abs(host(full)[i]-data[j, 6]).max())
    return out


def generate(folder, exe, workers, names, standard=False):
    series = {'ext-tight': True}
    if standard:
        series['ext'] = False
    data = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in names:
            case = CASES[name]
            runs = {(variant, mode): [pool.submit(measure, case, mode, k, folder/variant, exe, tight)
                                      for k in case.offsets]
                    for variant, tight in series.items() for mode in MODES}
            rows = data[name] = dict(input=case.deck('dense'))
            for (variant, mode), jobs in runs.items():
                rows.setdefault(variant, {})[mode] = [j.result() for j in jobs]
            rows['surface'] = _surface(case, folder/'ext-tight'/f'{case.label}-iterative-+0')
            print(name, flush=True)
    return dict(program='ORCA 7.0.0', units='atomic', cases=data)


def read(path=DATA):
    data = json.loads(path.read_text())
    if (data['program'] != 'ORCA 7.0.0' or data['units'] != 'atomic'
            or not data['cases'] or not set(data['cases']) <= CASES.keys()):
        raise ValueError('unexpected ORCA MOIST solver archive')
    for name, case in data['cases'].items():
        ref_case = CASES[name]
        if (case['input'] != ref_case.deck('dense') or 'ext-tight' not in case
                or not set(case) <= {'input', 'ext-tight', 'ext', 'surface'}):
            raise ValueError(f'unexpected solver input for {name}')
        table = np.asarray(case['surface'])
        cols = 6 if ref_case.method in ('cpcm', 'cosmo', 'nle') else 7
        if (table.shape != (case['ext-tight']['iterative'][0]['points'], cols)
                or not np.isfinite(table).all() or np.any(table[:, 3] < 0.)):
            raise ValueError(f'invalid surface for {name}')
        for key in ('ext-tight', 'ext'):
            if key not in case:
                continue
            group = case[key]
            if set(group) != MODES.keys():
                raise ValueError(f'expected three solver controls for {name}')
            for rows in group.values():
                if tuple(r['offset'] for r in rows) != ref_case.offsets:
                    raise ValueError(f'incomplete solver stencil for {name}')
                for r in rows:
                    if (np.shape(r['values']) != (10,) or r['points'] < 1 or r['orbital'] < 0.
                            or not np.isfinite([*r['values'], r['orbital'], r['medium']]).all()):
                        raise ValueError(f'invalid ORCA record for {name}')
    return data['cases']


def compare(name, case, mode, gpu=False):
    """Compare a fresh self-consistent energy, solvent contribution and gradient."""
    from electrolites._population import host
    mf = CASES[name].scf(mode, gpu)
    gradient = host(mf.nuc_grad_method().kernel())
    s = mf.with_solvent
    ref_data = case['ext-tight'][mode]
    row = ref_data[0]
    de = float(mf.e_tot)-row['values'][0]
    dg = float(abs(gradient.ravel()-row['values'][1:]).max())
    dw = float(s.e)-row['medium']
    if not np.isfinite([de, dg, dw]).all():
        raise FloatingPointError(f'nonfinite result for {name}')
    report = dict(name=name, gpu=gpu, mode=mode, energy=de, gradient=dg, medium=dw,
                  points=len(s.surface['area']), orca_points=row['points'],
                  orbital=row['orbital'], **s.solver_info)
    if len(ref_data) > 1:
        e = {r['offset']: r['values'][0] for r in ref_data}
        deriv = (8.*(e[1]-e[-1])-e[2]+e[-2])/(12.*iso.STEP)
        report['direction'] = float(np.sum(gradient*iso._direction())-deriv)
    report.update(_point_errors(mf, case['surface']))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--standard', action='store_true', help='include the looser SCF series as well')
    parser.add_argument('--select', nargs='+', choices=CASES)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['iterative'])
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        data = generate(args.folder, exe, args.workers, args.select or CASES, args.standard)
        args.data.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')).replace('],[', '],\n[')+'\n')
        return
    data = read(args.data)
    for name in args.select or data:
        for mode in args.modes:
            print(json.dumps(compare(name, data[name], mode, args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
