"""Shared native MOIST surface, force and numerical frequency comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import moist_hessian_orca as ref
from benchmarks.moist import model


STEP = .00125
COLUMNS = dict(
    pcm='X Y Z area potential charge Switch_F xi atom',
    gostshyp='X Y Z area nx ny nz omega gt ftilde amplitude dE dV atom',
    pv='X Y Z area nx ny nz dV dE atom')


class SurfaceCase:
    """Native run controls shared by switched spheres and projected surfaces."""
    inner = False

    @property
    def files(self):
        name, _, _, load = model(dict(keywords=iso.KEYWORDS[self.key]))
        return ([name.lower()] if name else [])+list(load)

    @property
    def offsets(self):
        offsets = (0, -2, -1, 1, 2) if self.stencil else (0,)
        return offsets+(-.25, -.125, .125, .25) if self.inner else offsets

    def increments(self):
        return {'frequency': (STEP, ''), 'coarse': (2.*STEP, 'coarse')} if self.freq else {}

    def audit(self, path):
        """Additional checks on version-specific model fields."""

    def scf(self, gpu=False):
        from pyscf import scf
        from pyscf.dft import gen_grid
        from electrolites import moist, pressure
        mol = iso._geometry(self.key)
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        if gpu:
            mf = mf.to_gpu()
            mf.direct_scf = False
        name, eps, other, load = model(dict(keywords=iso.KEYWORDS[self.key]))
        order = next(o for o, n in gen_grid.LEBEDEV_ORDER.items() if n == self.points)
        params = dict(lebedev_order=order, **self.options())
        if name:
            mf = moist.attach(mf, name, eps, cavity=self.cavity, point_potential=self.point,
                              **params, **other)
        if load:
            if not name:
                load.update(surface_discretization_method=self.cavity, **params)
            mf = pressure.attach(mf, **load)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=300)
        if not mf.converged:
            raise RuntimeError(f'unconverged {self.cavity} solution for {self.key}')
        return mf


def rejection(folder, exe, key, rejected):
    case, message = rejected[key]
    path = folder/'rejected'/key
    if exe:
        try:
            iso.run(exe, path, case.deck())
        except subprocess.CalledProcessError:
            pass
        else:
            raise ValueError(f'ORCA accepted invalid cavity parameters in {path}')
    text = (path/'case.out').read_text()
    if ((path/'case.inp').read_text() != case.deck() or 'Program Version 7.0.0' not in text
            or 'Error (ORCA/MOIST): '+message not in text or 'SCF CONVERGED AFTER' in text):
        raise ValueError(f'unexpected ORCA rejection in {path}')
    return dict(input=case.deck(), message=message)


def columns(suffix):
    header = COLUMNS.get(suffix, COLUMNS['pcm'])
    if suffix in ('iefpcm', 'ssvpe', 'lpb', 'slic', 'dpcm', 'dpcm_original'):
        header += ' surface_charge'
    return header.split()


def _surface(path, suffix, n):
    file = path/f'case.{suffix}'
    lines = file.read_text().splitlines()
    first, = [i for i, line in enumerate(lines) if line.split()[:4] == ['X', 'Y', 'Z', 'area']]
    if lines[first].split() != columns(suffix) or int(lines[1].split()[0]) != n:
        raise ValueError(f'incompatible surface header in {file}')
    data = np.asarray([line.split() for line in lines[first+1:] if line.strip()], float)
    if data.shape != (n, len(columns(suffix))) or not np.isfinite(data).all():
        raise ValueError(f'incomplete surface in {file}')
    return data.tolist()


def _measure(case, base, exe, offset=0, step=None):
    path = base/('freq' if step else f'k{offset:+}')
    row = ref._measurement(case, path, case.deck(offset, step), exe, k=offset,
                           step=step, lebedev_points=case.points)
    case.audit(path)
    if not step:
        tables = {s: _surface(path, s, row['points']) for s in case.files}
        row['active'] = case.active(offset, tables[case.files[0]])
        if not offset:
            row['surface'] = tables
    return row


def generate(folder, exe, names, workers, cases, rejected):
    def one(name):
        case = cases[name]
        base = folder/name
        rows = [_measure(case, base, exe, k) for k in case.offsets]
        item = dict(input=case.deck(), rows=rows)
        for tag, (step, subdir) in case.increments().items():
            item[tag] = _measure(case, base/subdir, exe, step=step)
        print(name, flush=True)
        return item

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = dict(zip(names, pool.map(one, names)))
    return dict(program='ORCA 7.0.0', units=ref.UNITS, direction=iso._direction().tolist(),
                step=iso.STEP, cases=records,
                rejected={key: rejection(folder, exe, key, rejected) for key in rejected})


def read(path, cases, rejected):
    data = json.loads(path.read_text())
    if (data['program'] != 'ORCA 7.0.0' or data['units'] != ref.UNITS
            or data['direction'] != iso._direction().tolist() or data['step'] != iso.STEP
            or not data['cases'] or not set(data['cases']) <= cases.keys()):
        raise ValueError('inconsistent MOIST reference metadata')
    if data['rejected'] != {key: dict(input=c.deck(), message=m)
                            for key, (c, m) in rejected.items()}:
        raise ValueError('inconsistent ORCA parameter rejection controls')
    for name, item in data['cases'].items():
        case = cases[name]
        rows = item['rows']
        if (item['input'] != case.deck() or case.offsets != tuple(x['offset'] for x in rows)
                or set(item) != {'input', 'rows', *case.increments()}):
            raise ValueError(f'inconsistent input or offsets for {name}')
        for row in rows:
            active = row['active']
            if (row['points'] < 1 or row['orbital'] < 0. or len(row['values']) != 10
                    or active != sorted(set(active)) or len(active) != row['points']
                    or any(type(i) is not int or not 0 <= i < case.points*3 for i in active)
                    or not np.isfinite([row['orbital'], *row['values']]).all()):
                raise ValueError(f'invalid gradient in {name}')
        row = rows[0]
        if set(row['surface']) != set(case.files):
            raise ValueError(f'incomplete surface list in {name}')
        for suffix, table in row['surface'].items():
            raw = np.asarray(table)
            owner = columns(suffix).index('atom')
            if (raw.shape != (row['points'], len(columns(suffix))) or not np.isfinite(raw).all()
                    or (raw[:, 3] < 0.).any() or not np.isin(raw[:, owner], [0, 1, 2]).all()):
                raise ValueError(f'invalid {suffix} surface in {name}')
            if case.active(0, raw, suffix) != row['active']:
                raise ValueError(f'inconsistent surface owner or direction in {name}')
        for tag, (step, _) in case.increments().items():
            s = item[tag]
            h = s['hessian']
            if (s['step'] != step or list(map(len, h)) != list(range(9, 0, -1))
                    or np.shape(s['dipole']) != (9, 3) or np.shape(s['mass']) != (3,)
                    or np.shape(s['frequency']) != (3,) or np.shape(s['ir']) != (3,)
                    or not np.isfinite(np.concatenate(h)).all()
                    or not np.isfinite(s['dipole']).all()
                    or not np.isfinite([s['mass'], s['frequency'], s['ir']]).all()):
                raise ValueError(f'invalid NumFreq data in {name}')
    return data['cases']


def _point_errors(mf, row, case):
    sol = getattr(mf, 'with_solvent', None)
    surf = sol._host if sol is not None else mf.with_pressure.surface
    index, margin = case.selection(surf)
    if not np.array_equal(np.sort(index), row['active']):
        raise ValueError(f'{case.cavity} retained a different set of angular points')
    return dict(cutoff_margin=margin, **point_errors(mf, row, index//surf['ng']))


def point_errors(mf, row, owner=None):
    """Compare every printed surface point, including its owning sphere."""
    from scipy.spatial import cKDTree
    from electrolites._population import host
    sol = getattr(mf, 'with_solvent', None)
    surf = sol._host if sol is not None else mf.with_pressure.surface
    n = len(surf['area'])
    if n != row['points']:
        raise ValueError('different number of surface points')
    out = dict(points=n)
    if owner is None:
        owner = np.repeat(np.arange(mf.mol.natm), [j-i for i, j in surf['gslice_by_atom']])
    for suffix, table in row['surface'].items():
        raw = np.asarray(table)
        distance, index = cKDTree(raw[:, :3]).query(surf['grid_coords'])
        if (len(set(index)) != n or not np.array_equal(
                raw[index, columns(suffix).index('atom')], owner)):
            raise ValueError('surface points or sphere owners disagree')
        out['distance'] = max(out.get('distance', 0.), float(distance.max()))
        raw = raw[index]

        def check(key, delta):
            out[key] = max(out.get(key, 0.), float(np.max(np.abs(delta))))

        check('area', surf['area']-raw[:, 3])
        if suffix in ('pv', 'gostshyp'):
            check('normal', surf['norm_vec']-raw[:, 4:7])
            from electrolites.pressure import GPA
            load = mf.with_pressure
            # Infer the given pressure unit from the native energy and
            # volume columns. Keep raw errors and conversion diagnostics separate.
            native_e = raw[:, 8 if suffix == 'pv' else 11].sum()
            native_v = raw[:, 7 if suffix == 'pv' else 12].sum()
            out['pressure_shift'] = (out.get('pressure_shift', 0.)
                                     +getattr(load, suffix)*GPA*native_v-native_e)
            if suffix == 'pv':
                x = surf['grid_coords']-surf['atom_coords'].mean(axis=0)
                dv = np.einsum('gx,gx,g->g', x, surf['norm_vec'], surf['area'])/3.
                check('volume_element', dv-raw[:, 7])
                check('pv_element', load.pv*GPA*dv-raw[:, 8])
            else:
                load.kernel(mf.make_rdm1())
                active = load.info['points']
                if not np.array_equal(active, np.flatnonzero(raw[:, 7] > 0.)):
                    raise ValueError('GOSTSHYP active set differs')
                check('omega', load._omega-raw[active, 7])
                for j, key in enumerate(('g', 'f', 'amplitude', 'energy'), 8):
                    check('gost_'+key, load.info[key]-raw[active, j])
            continue
        check('switch', surf['switch_fun']-raw[:, 6])
        check('width', surf['charge_exp']-raw[:, 7])
        v, vn = sol._solute(mf.make_rdm1())
        check('potential', host(v)-raw[:, 4])
        if suffix in ('slic', 'dpcm', 'dpcm_original'):
            charge = host(sol.model.charges(v, vn))
            check('weight', .5*charge-raw[:, 5])
            check('apparent', charge-raw[:, 9])
        elif suffix == 'nonlocal' and sol.model.normal:
            charge = sol.model.charges(v, vn)
            weight, _ = sol.model.weights(v, vn, charge)
            check('weight', host(weight)-raw[:, 5])
        else:
            check('weight', host(sol._matrix @ v)-raw[:, 5])
            if raw.shape[1] == 10:
                check('apparent', host(sol.model.charges(v, vn))-raw[:, 9])
    return out


def frequency_errors(mf, freq, coarse_sample, samples=()):
    """Compare response and modes with the native central-difference tables."""
    from electrolites import moist_hessian
    from electrolites._population import host
    out = {}
    if hasattr(mf, 'with_solvent'):
        result = moist_hessian.vibrational(mf, mass=freq['mass'])
        h = result['hessian']
        dip = result['dipole_derivative'].reshape(9, 3)
        out.update(dipole=float(abs(dip-freq['dipole']).max()),
                   frequency=float(abs(result['modes']['frequency']-freq['frequency']).max()),
                   ir=float(abs(result['modes']['ir_intensity']-freq['ir']).max()))
    else:
        h = host(mf.Hessian().kernel())
    h = h.transpose(0, 2, 1, 3).reshape(9, 9)

    def expand(sample):
        a = np.empty_like(h)
        for i, values in enumerate(sample['hessian']):
            a[i, i:] = a[i:, i] = values
        return a

    fine, coarse = expand(freq), expand(coarse_sample)
    out['hessian'] = float(abs(h-fine).max())
    out['coarse_hessian'] = float(abs(h-coarse).max())
    out['extrapolated_hessian'] = float(abs(h-(4.*fine-coarse)/3.).max())
    if samples:
        samples = [expand(q) for q in samples]
        out['step_errors'] = [float(abs(h-q).max()) for q in samples]
        out['extrapolations'] = [float(abs(h-(4.*p-q)/3.).max())
                                 for p, q in zip(samples, samples[1:])]
    if 'dipole' in out:
        approx = (4.*np.array(freq['dipole'])-coarse_sample['dipole'])/3.
        out['extrapolated_dipole'] = float(abs(dip-approx).max())
    return h, out


def compare(case, name, item, gpu):
    from electrolites._population import host
    mf = case.scf(gpu)
    g = host(mf.nuc_grad_method().kernel()).ravel()
    rows = item['rows']
    center = rows[0]
    out = dict(name=name, gpu=gpu, energy=float(mf.e_tot)-center['values'][0],
               gradient=float(abs(g-center['values'][1:]).max()), **_point_errors(mf, center, case))
    if 'frequency' in item:
        freq = item['frequency']
        extra = [item[tag] for tag in case.increments()] if len(case.increments()) > 2 else ()
        h, errors = frequency_errors(mf, freq, item['coarse'], extra)
        out.update(errors)
    if len(rows) > 1:
        direct = {r['offset']: np.array(r['values']) for r in rows}
        p, m, pp, mm = (direct[i]-direct[0] for i in (1, -1, 2, -2))
        first = (8.*(p-m)-pp+mm)/(12.*iso.STEP)
        direction = iso._direction().ravel()
        out['slope'] = float(g @ direction-first[0])
        out['counts'] = [r['points'] for r in rows]
        out['changes'] = [r['offset'] for r in rows if r['active'] != center['active']]
        if case.inner:
            p, m, pp, mm = (direct[i/8]-direct[0] for i in (1, -1, 2, -2))
            first_inner = (8.*(p-m)-pp+mm)/(12.*iso.STEP/8.)
            out['inner_slope'] = float(g @ direction-first_inner[0])
            if 'frequency' in item:
                out['inner_gradient_derivative'] = float(abs(h @ direction-first_inner[1:]).max())
            if .0625 in direct:
                p, m, pp, mm = (direct[i/16]-direct[0] for i in (1, -1, 2, -2))
                first_small = (8.*(p-m)-pp+mm)/(12.*iso.STEP/16.)
                out['small_slope'] = float(g @ direction-first_small[0])
        if 'frequency' in item:
            out['gradient_derivative'] = float(abs(h @ direction-first[1:]).max())
    return out


def main(description, archive, cases, rejected):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data', type=Path, default=archive)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--select', nargs='+', choices=cases)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        data = generate(args.folder, exe, args.select or cases, args.workers, cases, rejected)
        text = json.dumps(data, allow_nan=False, separators=(',', ':'))
        args.data.write_text(text.replace('],[', '],\n[')+'\n')
        return
    data = read(args.data, cases, rejected)
    for name in args.select or data:
        print(json.dumps(compare(cases[name], name, data[name], args.gpu), allow_nan=False), flush=True)
