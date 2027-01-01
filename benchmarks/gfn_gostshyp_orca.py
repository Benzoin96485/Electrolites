"""Native GFN with GOSTSHYP. Keep failed spin-polarized SCFs separate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks import _moist_surface as surface
from benchmarks import gfn_pv_orca as pv

DATA = Path(__file__).with_name('data')/'gfn_gostshyp_orca7.json'
D_PRESSURE = .1
META = {**pv.META, 'pressure_step': D_PRESSURE,
        'units': {**pv.META['units'], 'gostshyp': 'GPa', 'pressure_step': 'GPa',
                  'temperature': 'K'}}


@dataclass(frozen=True)
class Case:
    gfn: int
    name: str
    mode: str = 'svdw'
    temperature: int = 300
    offset: int = 0
    pressure: float = 2.
    control: str = ''

    @property
    def base(self):
        return pv.Case(self.gfn, self.name, offset=self.offset)

    @property
    def cavity(self):
        return 'svdw' if self.mode == 'mix' else self.mode

    @property
    def failed(self):
        return self.gfn == 2 and self.name == 'oh' and self.temperature == 300

    def deck(self):
        kw = f' GOSTSHYP({self.pressure:g}GPa)'
        if self.mode == 'mix':
            kw += ' PV(1GPa)'
        elif self.mode != 'svdw':
            kw += ' '+pv.CAVITIES[self.mode]
        inp = self.base.deck().replace('PrintMOs', 'PrintMOs'+kw)
        if self.temperature != 300:
            return inp.replace('MaxIter 300 end', f'MaxIter 500 SmearTemp {self.temperature} end')
        if self.control == 'r45':
            return inp.replace('MaxIter 300 end', 'MaxIter 500 Rotate {2, 3, 45, 1, 1} end end')
        if self.control == 'kdiis':
            return inp.replace('PrintMOs', 'KDIIS PrintMOs')
        if self.control == 'long':
            return inp.replace('MaxIter 300 end', 'MaxIter 1500 end')
        return inp


def cases():
    for level in (1, 2):
        for mode in (*pv.CAVITIES, 'mix'):
            for name in ('water', 'formaldehyde', 'dimer', 'formate', 'ammonium', 'oh'):
                yield f'{level}/{name}/{mode}', Case(level, name, mode)
            for k in pv.OFFSETS:
                yield f'{level}/scan/{mode}{k:+d}', Case(level, 'water', mode, offset=k)
            if level == 2:
                for t in (600, 1500):
                    yield f'oh/{mode}/t{t}', Case(2, 'oh', mode, temperature=t)
        for k in pv.OFFSETS:
            yield f'{level}/pressure/{k:+d}', Case(level, 'water', pressure=2.+k*D_PRESSURE)
    for control in ('kdiis', 'r45', 'long'):
        yield f'oh/{control}', Case(2, 'oh', control=control)


CASES = dict(cases())


def _run(path, case, exe):
    inp = case.deck()
    try:
        text = pv._run(path, inp, exe)
    except (subprocess.CalledProcessError, ValueError):
        if not case.failed:
            raise
        text = (path/'case.out').read_text()
        echo = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
        cycles = int(re.search(r'MaxIter (\d+)', inp)[1])-1
        if ('Program Version 7.0.0' not in text or (path/'case.inp').read_text() != inp
                or '\n'.join(echo).rstrip() != inp.rstrip()
                or f'SCF NOT CONVERGED AFTER {cycles} CYCLES' not in text
                or 'the SCF has not converged' not in text or 'ORCA TERMINATED NORMALLY' in text):
            raise ValueError(f'unexpected failure at {path}')
    else:
        if case.failed:
            raise ValueError(f'previously failed OH SCF now converged at {path}')
    return text


def _record(folder, key, exe):
    case, path = CASES[key], folder/key
    text = _run(path, case, exe)
    cavity = {'svdw': 'SVDW-DROP', 'cfc': 'CFC-DROP', 'iswig': 'ISWIG'}[case.cavity]
    components = 'PV + GOSTSHYP' if case.mode == 'mix' else 'GOSTSHYP'
    if ('v1.2.1-alpha (ba52c8c)' not in text
            or 'Setting regular ORCA SCF and ShellPairData' not in text
            or 'Using special xTB SCF mixer' in text
            or f'Components used: {cavity} CAVITY, {components}' not in text
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(case.gfn)+r'-xTB\b', text)
            or not re.search(r'NUM_LEB \(points per atom\) +\.\.\. +170\b', text)
            or (case.cavity != 'iswig'
                and not re.search(r'WLEB_PRUNE \(DROP\) +\.\.\. +2\b', text))):
        raise ValueError(f'unexpected native settings at {path}')
    msg = re.search(r'SCF (?:NOT )?CONVERGED AFTER +\d+ CYCLES', text)[0]
    row = dict(input=case.deck(), scf=msg, temperature=case.temperature)
    if case.failed:
        return key, row
    geo = case.base.geometry()
    row.update(pv.native._parse(path, text, case.name, geometry=geo, stem='case'))
    atoms, xyz = pv._coords(geo)
    lines = (path/'case.gostshyp').read_text().splitlines()
    n, neg, off = [int(lines[i].split()[0]) for i in (1, 8, 9)]
    p, au, vol, area, total, energy, one = [float(lines[i].split()[0])
                                          for i in (6, 7, 11, 12, 14, 15, 16)]
    raw = np.asarray([s.split() for s in lines[21:21+len(atoms)]], float)
    grad = text.split('\nMOIST GRADIENT\n')[-1].split('Norm of the MOIST gradient')[0]
    deriv = [s.split() for s in grad.splitlines() if ':' in s]

    def value(component):
        return float(re.search(component+r' +: +([-\d.]+) Eh', text)[1])

    work = value('GOSTSHYP')
    static = value('PV') if case.mode == 'mix' else 0.
    if (int(lines[0].split()[0]) != len(atoms) or p != case.pressure
            or 'MOIST radii (GAUSS)' not in lines[3] or abs(energy-work) > 5.01e-10
            or abs(total-work-static) > 5.01e-10 or abs(value('MOIST Solvation')-work-static) > 2.e-14
            or not np.array_equal(raw[:, -1], [pv.charge(a) for a in atoms])
            or np.max(abs(raw[:, :3]-xyz)) > 6.e-9 or [s[1] for s in deriv] != atoms
            or [int(s[0]) for s in deriv] != list(range(1, len(atoms)+1))):
        raise ValueError(f'inconsistent native pressure record at {path}')
    row.update(gostshyp=p, atomic_pressure=au, volume=vol, area=area, work=work,
               static=static, one_electron=one, points=n, negative=neg, off=off,
               radii=raw[:, 3].tolist(),
               pressure_gradient=[[float(x) for x in a[3:]] for a in deriv])
    if case.mode == 'mix':
        aux = (path/'case.pv').read_text().splitlines()
        if (int(aux[1].split()[0]) != n or float(aux[6].split()[0]) != 1.
                or float(aux[9].split()[0]) != vol or abs(float(aux[13].split()[0])-static) > 5.01e-10):
            raise ValueError(f'inconsistent mixed GOSTSHYP and pV work at {path}')
    if not case.offset and case.pressure == 2.:
        suffixes = ('gostshyp', 'pv') if case.mode == 'mix' else ('gostshyp',)
        row['surface'] = {s: surface._surface(path, s, n) for s in suffixes}
    return key, row


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        data = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
    return _validate(dict(meta=META, rows=data))


def _validate(data):
    if data['meta'] != META or set(data['rows']) != set(CASES):
        raise ValueError('inconsistent native GFN GOSTSHYP archive')
    for key, row in data['rows'].items():
        case = CASES[key]
        if (row['input'] != case.deck() or case.temperature != row['temperature']
                or case.failed != ('SCF NOT CONVERGED' in row['scf'])):
            raise ValueError(f'inconsistent input at {key}')
        if case.failed:
            n = int(re.search(r'MaxIter (\d+)', row['input'])[1])-1
            if (row['scf'] != f'SCF NOT CONVERGED AFTER {n} CYCLES'
                    or set(row) != {'scf', 'input', 'temperature'}):
                raise ValueError(f'inconsistent failed calculation at {key}')
            continue
        n = len(case.base.geometry()[2].split(';'))
        nspin = 2 if case.name == 'oh' else 1
        points, p = row['points'], row['atomic_pressure']
        if (not re.fullmatch(r'SCF CONVERGED AFTER +\d+ CYCLES', row['scf'])
                or case.pressure != row['gostshyp'] or abs(p-case.pressure*pv.GPA2018) > 1.e-15
                or abs(row['static']-(pv.GPA2018*row['volume'] if case.mode == 'mix' else 0.)) > 1.e-11
                or min(row['volume'], row['area'], points) <= 0.
                or np.shape(row['pressure_gradient']) != (n, 3) or np.shape(row['gradient']) != (n, 3)
                or np.shape(row['radii']) != (n,) or min(row['radii']) <= 0.
                or np.shape(row['populations']) != (n, nspin) or np.ndim(row['orbitals']) != 3
                or len(row['orbitals']) != nspin or np.shape(row['orbitals'])[-1] != 2
                or not all(np.isfinite(row[k]).all() for k in ('energy', 'gradient', 'populations',
                        'orbitals', 'pressure_gradient', 'work', 'static', 'volume', 'area',
                        'radii', 'one_electron', 'atomic_pressure'))):
            raise ValueError(f'inconsistent native pressure or electronic fields at {key}')
        if case.offset or case.pressure != 2.:
            continue
        suffixes = ('gostshyp', 'pv') if case.mode == 'mix' else ('gostshyp',)
        for s in suffixes:
            raw = np.asarray(row['surface'][s])
            if (raw.shape != (points, len(surface.columns(s))) or not np.isfinite(raw).all()
                    or not np.isin(raw[:, -1], np.arange(n)).all() or raw[:, 3].min() < 0.
                    or abs(raw[:, 3].sum()-row['area']) > 1.e-7):
                raise ValueError(f'invalid {s} surface at {key}')
            if s == 'gostshyp':
                if (np.sum(raw[:, 7] == 0.) != row['off'] or np.sum(raw[:, 10] < 0.) != row['negative']
                        or abs(raw[:, 11].sum()-row['work']) > 1.e-11
                        or abs(raw[:, 8]*raw[:, 10]-raw[:, 11]).max() > 1.e-14
                        or abs(raw[:, 12]*p-raw[:, 11]).max() > 1.e-14):
                    raise ValueError(f'inconsistent GOSTSHYP point data at {key}')
            elif (abs(raw[:, 8].sum()-row['static']) > 1.e-11
                  or abs(raw[:, 7].sum()-row['volume']) > 1.e-9):
                raise ValueError(f'inconsistent pV point data at {key}')
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def compare(key, data, device='cpu'):
    """Raw electronic, geometry and point errors on converged native cases."""
    case, row = CASES[key], data['rows'][key]
    if case.failed:
        raise ValueError(f'no converged native reference for {key}')
    from electrolites.gfn import GFN
    mf = GFN(pv.molecule(case.base.geometry()), case.gfn, temperature=case.temperature,
             spin_polarized=case.name == 'oh', device=device, gostshyp=case.pressure,
             pv=1. if case.mode == 'mix' else None,
             pressure_options={'cavity': pv.CAVITIES[case.cavity]}).run()
    load = mf.with_pressure
    pop = np.asarray(row['populations'])
    occ, eps = np.moveaxis(np.asarray(row['orbitals']), -1, 0)
    dm = mf.make_rdm1()
    if load.info['negative'] != row['negative'] or load.info['switched_off'] != row['off']:
        raise ValueError(f'unexpected surface branch at {key}')
    out = dict(name=key, device=device, energy=mf.e_tot-row['energy'],
               gradient=abs(mf.gradient()-row['gradient']).max(),
               charge=abs(mf.charges-pop[:, 0]).max(),
               occupation=abs(np.atleast_2d(mf.mo_occ)-occ).max(),
               orbital=abs(np.atleast_2d(mf.mo_energy)-eps).max(),
               volume=load.volume()-row['volume'], total_area=load.surface['area'].sum()-row['area'],
               static=load.e_pv-row['static'], work=mf.components['gostshyp']-row['work'],
               radii=abs(load.radii_table.resolve(mf.mol)-row['radii']).max(),
               gradient_pressure=abs(load.grad(dm)-row['pressure_gradient']).max())
    if mf.spin_polarized:
        out['spin'] = abs(mf.spins-pop[:, 1]).max()
    if 'surface' in row:
        out.update(surface.point_errors(mf, row))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--case', action='append', choices=CASES)
    args = parser.parse_args()
    if not args.folder and (args.orca or args.write):
        parser.error('--orca and --write require --folder')
    data = generate(args.folder, args.orca, args.workers) if args.folder else read()
    if args.write:
        args.write.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)
                              .replace('],[', '],\n[')+'\n')
        return
    for key in args.case or CASES:
        if CASES[key].failed:
            print(json.dumps(dict(name=key, scf=data['rows'][key]['scf'])))
        else:
            print(json.dumps(compare(key, data, args.device), allow_nan=False))


if __name__ == '__main__':
    main()
