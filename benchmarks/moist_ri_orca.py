"""ORCA 7 RI-J point-potential controls with identical vacuum starting orbitals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import moist_hessian_orca as ref
from benchmarks import moist_krylov_orca as boundary
from benchmarks.moist import model


DATA = Path(__file__).with_name('data')/'moist_ri_orca7.json'
MODES = {'exact': ('exact', 100), 'reset': ('ri', 1), 'increment': ('ri', 100)}
AUX = 'def2-universal-jfit'


@dataclass(frozen=True)
class Case:
    key: str
    cavity: str = 'DROP'
    points: int = 110
    level: int = 2
    preset: str = ''
    stencil: bool = False
    point: bool = True

    @property
    def method(self):
        return 'cpcm' if self.key == 'nh2' else self.key

    @property
    def offsets(self):
        return (0, -2, -1, 1, 2) if self.stencil else (0,)

    def deck(self, mode, k=0):
        cavity = 'SVDW-DROP' if self.cavity == 'DROP' else self.cavity
        text = iso.deck(self.key, k, full=True, cavity=cavity, points=self.points)
        text = text.replace('def2-SVP ', 'def2-SVP def2/J RIJONX ')
        text = text.replace('1e-9', '1e-11').replace('1e-10', '1e-12')
        if mode == 'gas':
            text = text.replace(f' {iso.KEYWORDS[self.key]} {cavity}', '')
            return re.sub(r'%moist\n.*?\nend\n', '', text, count=1, flags=re.S)
        field, freq = MODES[mode]
        text = text.replace('DirectResetFreq 1 ', f'DirectResetFreq {freq} ')
        text = text.replace('\n%maxcore', ' MOREAD\n%moinp "start.gbw"\n%maxcore')
        text = text.replace('%moist\n', '%moist\n %pcm\n  Solver iterative\n  Storage dense\n'
                            '  Solver_MaxIter 1000\n  Solver_Restart 40\n  Solver_Tol 1e-12\n end\n')
        if self.preset:
            text = text.replace('SVDW-DROP MOREAD', f'SVDW-DROP {self.preset} MOREAD')
            text = text.replace(' %drop\n  WLeb_Prune 0\n end\n', '')
            text = text.replace(f' Num_Leb {self.points}\n', ' ESP exact\n' if mode == 'exact' else '')
        else:
            text = text.replace('WLeb_Prune 0', f'WLeb_Prune {self.level}')
            text = text.replace(f' Num_Leb {self.points}\n', f' Num_Leb {self.points}\n ESP {field}\n')
        return text


CASES = {name: Case(name, stencil=name == 'cpcm')
         for name in ('cpcm', 'cosmo', 'iefpcm', 'ssvpe', 'lpb', 'nh2')}
CASES.update({'cpcm-iswig': Case('cpcm', 'ISWIG'),
              'iefpcm-iswig': Case('iefpcm', 'ISWIG'),
              'fast': Case('cpcm', points=86, level=4, preset='FASTMOIST'),
              'veryfast': Case('cpcm', points=50, level=5, preset='VERYFASTMOIST')})


def _run(path, inp, exe, seed=None):
    path.mkdir(parents=True, exist_ok=False)
    if seed is not None:
        shutil.copyfile(seed/'case.gbw', path/'start.gbw')
    (path/'case.inp').write_text(inp)
    with (path/'case.out').open('w') as stream:
        subprocess.run([str(exe), 'case.inp'], cwd=path, stdin=subprocess.DEVNULL,
                       stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=300)
    with (path/'convert.log').open('w') as stream:
        subprocess.run([str(exe.with_name('orca_2mkl')), 'case', '-molden'], cwd=path,
                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=60)


def _jobs(folder, case, exe):
    for k in case.offsets:
        target = folder/f'k{k:+}'
        if exe:
            _run(target/'gas', case.deck('gas', k), exe)
        for mode in MODES:
            if exe:
                _run(target/mode, case.deck(mode, k), exe, target/'gas')


def _density(case, k, path):
    """Unpack occupied ORCA orbitals and verify the AO metric before reuse."""
    from pyscf.tools import molden
    mol = iso._geometry(case.key)
    mol.set_geom_(mol.atom_coords()+k*iso.STEP*iso._direction(), unit='Bohr')
    src, _, c, occ, *_ = molden.load(str(path/'case.molden.input'), verbose=0)
    c, occ = np.asarray(c), np.asarray(occ)
    shape = (2, mol.nao) if mol.spin else (mol.nao,)
    if (src.elements != mol.elements or abs(src.atom_coords()-mol.atom_coords()).max() > 1.e-6
            or occ.shape != shape or c.shape != (*shape, mol.nao)
            or not np.isfinite(c).all() or not np.isin(occ, [0., 1. if mol.spin else 2.]).all()
            or not np.array_equal(occ.sum(axis=-1), mol.nelec if mol.spin else mol.nelectron)
            or abs(c.swapaxes(-1, -2) @ mol.intor('int1e_ovlp') @ c-np.eye(mol.nao)).max() > 1.e-6):
        raise ValueError(f'incompatible occupied orbital file in {path}')
    return ((c*occ[..., None, :]) @ c.swapaxes(-1, -2)).tolist()


def _record(case, folder):
    rows = []
    for k in case.offsets:
        area = folder/f'k{k:+}'
        gas = area/'gas'
        gas_in = case.deck('gas', k)
        out = iso._prepare(gas, gas_in, None)
        if (re.findall(r'^\| *\d+> (.*)$', out, flags=re.M)[:-1] != gas_in.splitlines()
                or 'MOIST SOLVATION MODEL' in out):
            raise ValueError(f'unexpected gas reference at {gas}')
        energy = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-0-9.]+)', out)[-1])
        entry = dict(offset=k, gas_energy=energy)
        if not k:
            entry['seed'] = _density(case, k, gas)
        for mode, (field, frequency) in MODES.items():
            path = area/mode
            row = ref._measurement(case, path, case.deck(mode, k), None, k=k,
                                   lebedev_points=case.points, ri=field == 'ri')
            text = (path/'case.out').read_text()
            cycles, = re.findall(r'SCF CONVERGED AFTER\s+(\d+) CYCLES', text)
            aux, = re.findall(r'# of basis functions in Aux-J\s+\.\.\.\s+(\d+)', text)
            freq, = re.findall(r'DirectResetFreq\s+\.{4}\s+(\d+)', text)
            if (int(freq) != frequency or int(aux) != 71
                    or 'Guess MOs are being read from file: start.gbw' not in text
                    or 'Your calculation utilizes the auxiliary basis: def2/J' not in text
                    or (path/'start.gbw').read_bytes() != (gas/'case.gbw').read_bytes()
                    or (mode == 'increment' and int(cycles) >= frequency)):
                raise ValueError(f'unexpected RI-J protocol or seed at {path}')
            medium = float(re.findall(r'MOIST Solvation\s+:\s+(\S+) Eh', text)[-1])
            row.update(cycles=int(cycles), medium=medium)
            if not k:
                row['surface'] = boundary._surface(case, path)
                row['density'] = _density(case, k, path)
            entry[mode] = row
        rows.append(entry)
    return dict(inputs={m: case.deck(m) for m in ('gas', *MODES)}, rows=rows)


def generate(folder, exe, names, workers):
    def one(name):
        case, directory = CASES[name], folder/name
        _jobs(directory, case, exe)
        result = _record(case, directory)
        print(name, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cases = dict(zip(names, pool.map(one, names)))
    return dict(program='ORCA 7.0.0', units='atomic', cases=cases)


def read(path=DATA):
    data = json.loads(path.read_text())
    if (data['program'] != 'ORCA 7.0.0' or data['units'] != 'atomic'
            or not data['cases'] or not set(data['cases']) <= CASES.keys()):
        raise ValueError('unexpected ORCA RI-J records')
    for name, item in data['cases'].items():
        case = CASES[name]
        if (item['inputs'] != {m: case.deck(m) for m in ('gas', *MODES)}
                or tuple(row['offset'] for row in item['rows']) != case.offsets):
            raise ValueError(f'inconsistent inputs or displacements for {name}')
        mol = iso._geometry(case.key)
        shape = (2, mol.nao, mol.nao) if mol.spin else (mol.nao, mol.nao)
        metric = mol.intor('int1e_ovlp')
        for row in item['rows']:
            for mode in MODES:
                r = row[mode]
                if (r['offset'] != row['offset'] or np.shape(r['values']) != (10,)
                        or r['orbital'] < 0. or r['points'] < 1 or r['cycles'] < 1
                        or (mode == 'increment' and r['cycles'] >= MODES[mode][1])
                        or not np.isfinite([*r['values'], r['medium'], r['orbital'],
                                            row['gas_energy']]).all()):
                    raise ValueError(f'invalid gradient for {name}')
                if not row['offset']:
                    tab = np.asarray(r['surface'])
                    cols = 6 if case.method in ('cpcm', 'cosmo') else 7
                    if (tab.shape != (r['points'], cols) or not np.isfinite(tab).all()
                            or (tab[:, 3] < 0.).any()):
                        raise ValueError(f'invalid surface in {name}')
                    for dm in (row['seed'], r['density']):
                        p = np.asarray(dm)
                        if (p.shape != shape or not np.isfinite(p).all()
                                or not np.allclose(p, p.swapaxes(-1, -2), atol=1.e-10, rtol=0.)
                                or not np.allclose(np.einsum('...ij,ji->...', p, metric),
                                                   mol.nelec if mol.spin else mol.nelectron,
                                                   atol=1.e-7, rtol=0.)):
                            raise ValueError(f'invalid AO density in {name}')
    return data['cases']


def reference(case, gpu=False):
    from pyscf import scf
    mol = iso._geometry(case.key)
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    mf = mf.density_fit(auxbasis=AUX, only_dfj=True)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 1.e-9, 250
    return mf


def settings(case):
    from pyscf.dft import gen_grid
    method, eps, extra, _ = model(dict(keywords=iso.KEYWORDS[case.key]))
    order = next(k for k, n in gen_grid.LEBEDEV_ORDER.items() if n == case.points)
    opts = dict(method=method, eps=eps, cavity=case.cavity, lebedev_order=order,
                point_potential=True, **extra)
    if case.cavity == 'DROP':
        opts.update(scheme='ORCA7', wleb_prune=case.level)
    elif case.cavity == 'ISWIG':
        opts.update(cut_f=1.e-10)
    return opts


def _solve(case, mode, dm0, gpu):
    from electrolites import moist, moist_ri
    from electrolites._population import host
    mf = reference(case, gpu)
    cfg = settings(case)
    if mode != 'exact':
        return moist_ri.orca_report(mf, dm0, reset_frequency=MODES[mode][1], **cfg)
    wet = moist.attach(mf, **cfg)
    solvent = wet.with_solvent
    wet.kernel(dm0=solvent._xp.asarray(dm0))
    if not wet.converged:
        raise RuntimeError('unconverged exact MOIST solution')
    grad = host(wet.nuc_grad_method().kernel())
    dm = wet.make_rdm1()
    v, _ = solvent._solute(dm)
    return dict(energy=float(wet.e_tot), medium=float(solvent.e), density=host(dm),
                reported_gradient=grad, potential=host(v), weights=host(solvent._matrix @ v),
                charges=host(solvent.model.charges(v, None)), coords=solvent._host['grid_coords'],
                areas=solvent._host['area'])


def compare(name, data, mode, gpu=False):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    center = data['rows'][0]
    refrow = center[mode]
    result = _solve(CASES[name], mode, np.asarray(center['seed']), gpu)
    native = np.asarray(refrow['surface'])
    distance = cdist(result['coords'], native[:, :3])
    i, j = linear_sum_assignment(distance)
    missing = max(np.delete(result['areas'], i).max(initial=0.),
                  np.delete(native[:, 3], j).max(initial=0.))
    report = dict(name=name, mode=mode, gpu=gpu, missing_area=float(missing),
                  area=float(abs(result['areas'][i]-native[j, 3]).max()),
                  energy=result['energy']-refrow['values'][0],
                  medium=result['medium']-refrow['medium'],
                  gradient=float(abs(result['reported_gradient'].ravel()
                                     -refrow['values'][1:]).max()),
                  density=float(abs(result['density']-refrow['density']).max()),
                  distance=float(distance[i, j].max()), matched=len(i),
                  points=len(result['coords']), native_points=len(native),
                  potential=float(abs(result['potential'][i]-native[j, 4]).max()),
                  weight=float(abs(result['weights'][i]-native[j, 5]).max()))
    if native.shape[1] == 7:
        report['apparent'] = float(abs(result['charges'][i]-native[j, 6]).max())
    if mode != 'exact':
        report.update(updates=result['updates'], rebuilds=list(result['rebuilds']),
                      linear_correction=result['linear_correction'])
    if len(data['rows']) > 1:
        e = {row['offset']: row[mode]['values'][0] for row in data['rows']}
        slope = (8.*(e[1]-e[-1])-e[2]+e[-2])/(12.*iso.STEP)
        report['native_derivative_gap'] = float(np.dot(refrow['values'][1:],
                                                        iso._direction().ravel())-slope)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--select', nargs='+', choices=CASES)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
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
        for mode in args.modes:
            print(json.dumps(compare(name, data[name], mode, args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
