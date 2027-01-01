"""Independent ORCA 7 native GFN gradients with MOIST polarization."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import _moist_surface as surface
from benchmarks import gfn_pv_orca as pv
from benchmarks.gfn_gostshyp_orca import _run

DATA = Path(__file__).with_name('data')/'gfn_moist_orca7.json'
META = {**pv.META, 'units': {**pv.META['units'], 'temperature': 'K', 'gostshyp': 'GPa'}}
BOHR = .529177210903
METHODS = {'cpcm': 'CPCM', 'cosmo': 'COSMO', 'iefpcm': 'IEFPCM', 'ssvpe': 'SSVPE',
           'dpcm': 'DPCM', 'dpcm-original': 'DPCM-ORIGINAL', 'lpb': 'LPB', 'nle': 'NONLOCAL'}
CAVITIES = {'svdw': 'SVDW-DROP', 'iswig': 'ISWIG', 'cfc': 'CFC-DROP'}
SOLVENTS = ('water', 'toluene', 'acetonitrile', 'ethanol', 'methanol',
            'dichloromethane', 'thf', 'hexane', 'benzene')


@dataclass(frozen=True)
class Case:
    gfn: int
    model: str
    name: str = 'water'
    solvent: str = 'water'
    cavity: str = 'svdw'
    offset: int = 0
    temperature: int = 300
    point: bool = True
    joint: bool = False
    mixer: str = 'auto'

    @property
    def failed(self):
        return (self.gfn == 2 and self.name == 'oh' and self.temperature == 300
                and self.model in ('iefpcm', 'ssvpe', 'nle'))

    @property
    def base(self):
        return pv.Case(self.gfn, self.name, offset=self.offset)

    @property
    def suffix(self):
        return {'nle': 'nonlocal', 'dpcm-original': 'dpcm_original'}.get(self.model, self.model)

    def deck(self):
        kw = f'{METHODS[self.model]}({self.solvent}) {CAVITIES[self.cavity]}'
        if self.joint:
            kw += ' GOSTSHYP(2GPa) PV(1GPa)'
        inp = self.base.deck().replace('PrintMOs', 'PrintMOs '+kw)
        if self.temperature != 300:
            inp = inp.replace('MaxIter 300 end', f'MaxIter 500 SmearTemp {self.temperature} end')
        options = [] if self.point else ['ESP Gaussian']
        if self.model == 'lpb':
            options.append('%lpb Kappa 0.5 end')
        if self.model == 'nle':
            options.append('%nonlocal Lambda 20.0 Eps_Inf 1.776356 end')
        if options:
            inp = inp.replace('* xyz', '%moist '+' '.join(options)+' end\n* xyz')
        if self.mixer != 'auto':
            inp = inp.replace('%scf ', f'%scf UseXTBMixer {self.mixer} ')
        return inp


def cases():
    for level in (1, 2):
        for model in METHODS:
            prefix = f'{level}/{model}'
            for name in ('water', 'formate', 'ammonium'):
                yield prefix+'/'+name, Case(level, model, name)
            for cavity in ('cfc', 'iswig'):
                yield prefix+'/'+cavity, Case(level, model, cavity=cavity)
            yield prefix+'/gaussian', Case(level, model, point=False)
            yield prefix+'/mix', Case(level, model, joint=True)
            yield prefix+'/oh', Case(level, model, 'oh', temperature=300 if level == 1 else 600)
            if level == 2:
                for k in pv.OFFSETS:
                    yield prefix+f'/scan{k:+d}', Case(level, model, offset=k)
    for model in METHODS:
        yield f'control/{model}/auto', Case(2, model, 'oh')
    for mixer in ('true', 'false'):
        yield f'control/cpcm/{mixer}', Case(2, 'cpcm', 'oh', mixer=mixer)
    for solvent in SOLVENTS[1:]:
        yield 'solvents/'+solvent, Case(2, 'iefpcm', solvent=solvent)


CASES = dict(cases())


def settings(case):
    options = dict(point_potential=case.point, cavity=pv.CAVITIES[case.cavity])
    if case.model == 'lpb':
        options['kappa'] = .5*BOHR
    elif case.model == 'nle':
        options.update(correlation_length=20./BOHR, eps_inf=1.776356)
    kw = dict(model='moist-'+case.model, solvent=case.solvent, moist_options=options,
              spin_polarized=case.name == 'oh', temperature=case.temperature)
    if case.name == 'oh' and case.gfn == 2 and case.temperature == 300:
        kw['resolve_degeneracy'] = False
    if case.joint:
        kw.update(pv=1., gostshyp=2.)
    return kw


def _record(folder, key, exe, cases=CASES):
    c, path = cases[key], folder/key
    text = _run(path, c, exe)
    label = {'iefpcm': 'IEF-PCM', 'ssvpe': 'SS(V)PE', 'dpcm-original': 'DPCM (ORIGINAL)'}.get(
        c.model, METHODS.get(c.model, c.model.upper()))
    expected = f'{CAVITIES[c.cavity]} CAVITY, {label}'+(' + PV + GOSTSHYP' if c.joint else '')
    esp = 'point' if c.point else 'Gaussian'
    if ('v1.2.1-alpha (ba52c8c)' not in text or 'Setting regular ORCA SCF and ShellPairData' not in text
            or 'Using special xTB SCF mixer' in text or 'Components used: '+expected not in text
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(c.gfn)+r'-xTB\b', text)
            or not re.search(r'ESP integrals +\.\.\. +'+esp+r'\b', text)
            or not re.search(r'NUM_LEB \(points per atom\) +\.\.\. +170\b', text)
            or (c.cavity != 'iswig' and not re.search(r'WLEB_PRUNE \(DROP\) +\.\.\. +2\b', text))
            or (c.model == 'lpb' and not re.search(r'Kappa +\.\.\. +0\.264589 bohr', text))
            or (c.model == 'nle' and not re.search(r'Correlation length +\.\.\. +37\.794523 bohr', text))):
        raise ValueError(f'unexpected MOIST settings at {path}')
    scf = re.search(r'SCF (?:NOT )?CONVERGED AFTER +\d+ CYCLES', text)[0]
    row = dict(input=c.deck(), scf=scf, temperature=c.temperature)
    if c.failed:
        return key, row
    geo = c.base.geometry()
    row.update(pv.native._parse(path, text, c.name, geometry=geo, stem='case'))
    atoms, xyz = pv._coords(geo)
    lines = (path/f'case.{c.suffix}').read_text().splitlines()
    n = int(lines[1].split()[0])
    eps, x, volume, area, total, pol, one = [float(lines[i].split()[0])
                                            for i in (7, 8, 10, 11, 13, 14, 15)]
    raw = np.asarray([s.split() for s in lines[20:20+len(atoms)]], float)
    grad = text.split('\nMOIST GRADIENT\n')[-1].split('Norm of the MOIST gradient')[0]
    deriv = [s.split() for s in grad.splitlines() if ':' in s]

    def value(name):
        return float(re.search(re.escape(name)+r' *: +([-\d.]+) Eh', text)[1])

    work = value('MOIST Solvation')
    component = {'dpcm-original': 'DPCM original', 'nle': 'Nonlocal electro'}.get(c.model, label)
    energy = value(component)
    g, v = (value('GOSTSHYP'), value('PV')) if c.joint else (0., 0.)
    pcm_type = {'cpcm': 40, 'cosmo': 41, 'iefpcm': 42, 'ssvpe': 43, 'dpcm': 44,
                'dpcm-original': 45, 'lpb': 46, 'slic': 47, 'nle': 48}
    if (int(lines[0].split()[0]) != len(atoms) or 'MOIST radii (GAUSS)' not in lines[3]
            or int(lines[6].split()[0]) != pcm_type[c.model] or x != (.5 if c.model == 'cosmo' else 0.)
            or abs(energy-pol) > 5.01e-10 or abs(total-work) > 5.01e-10
            or abs(energy+g+v-work) > 2.1e-14
            or not np.array_equal(raw[:, -1], [pv.charge(a) for a in atoms])
            or np.max(abs(raw[:, :3]-xyz)) > 6.e-9 or [s[1] for s in deriv] != atoms
            or [int(s[0]) for s in deriv] != list(range(1, len(atoms)+1))):
        raise ValueError(f'inconsistent MOIST energy, surface or gradient at {path}')
    row.update(points=n, eps=eps, volume=volume, area=area, total=work, polarization=energy,
               static=v, compression=g, one_electron=one, radii=raw[:, 3].tolist(),
               moist_gradient=[[float(x) for x in a[3:]] for a in deriv])
    if not c.offset:
        parts = (c.suffix, 'gostshyp', 'pv') if c.joint else (c.suffix,)
        row['surface'] = {s: surface._surface(path, s, n) for s in parts}
    return key, row


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        data = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
    return _validate(dict(meta=META, rows=data))


def _validate(data, cases=CASES, meta=META):
    if data['meta'] != meta or set(data['rows']) != set(cases):
        raise ValueError('inconsistent native GFN MOIST archive')
    for key, row in data['rows'].items():
        c = cases[key]
        if row['input'] != c.deck() or c.temperature != row['temperature']:
            raise ValueError(f'inconsistent native input at {key}')
        if c.failed:
            maximum = int(re.search(r'MaxIter (\d+)', row['input'])[1])
            if (row['scf'] != f'SCF NOT CONVERGED AFTER {maximum-1} CYCLES'
                    or set(row) != {'input', 'scf', 'temperature'}):
                raise ValueError(f'inconsistent failed calculation at {key}')
            continue
        n = len(c.base.geometry()[2].split(';'))
        spins = 2 if c.name == 'oh' else 1
        points, ref = row['points'], row['polarization']
        if (not re.fullmatch(r'SCF CONVERGED AFTER +\d+ CYCLES', row['scf'])
                or abs(ref+row['static']+row['compression']-row['total']) > 2.1e-14
                or abs(row['static']-(pv.GPA2018*row['volume'] if c.joint else 0.)) > 1.e-11
                or min(row['volume'], row['area'], points) <= 0. or row['eps'] < 1.
                or np.shape(row['radii']) != (n,) or min(row['radii']) <= 0.
                or np.shape(row['gradient']) != (n, 3) or np.shape(row['moist_gradient']) != (n, 3)
                or np.shape(row['populations']) != (n, spins) or np.ndim(row['orbitals']) != 3
                or len(row['orbitals']) != spins or np.shape(row['orbitals'])[-1] != 2
                or not all(np.isfinite(row[k]).all() for k in ('energy', 'gradient', 'populations',
                        'orbitals', 'moist_gradient', 'static', 'compression', 'total', 'polarization',
                        'radii', 'volume', 'area', 'eps', 'one_electron'))):
            raise ValueError(f'inconsistent native MOIST or electronic fields at {key}')
        if c.offset:
            continue
        parts = (c.suffix, 'gostshyp', 'pv') if c.joint else (c.suffix,)
        for s in parts:
            raw = np.asarray(row['surface'][s])
            owner = surface.columns(s).index('atom')
            if (raw.shape != (points, len(surface.columns(s))) or not np.isfinite(raw).all()
                    or not np.isin(raw[:, owner], np.arange(n)).all() or raw[:, 3].min() < 0.
                    or abs(raw[:, 3].sum()-row['area']) > 1.e-7):
                raise ValueError(f'invalid {s} surface at {key}')
            if s == 'gostshyp':
                if abs(raw[:, 11].sum()-row['compression']) > 1.e-11:
                    raise ValueError(f'inconsistent GOSTSHYP work at {key}')
            elif s == 'pv':
                if (abs(raw[:, 8].sum()-row['static']) > 1.e-11
                        or abs(raw[:, 7].sum()-row['volume']) > 1.e-9):
                    raise ValueError(f'inconsistent pV work at {key}')
            elif s != 'nonlocal':
                apparent = raw[:, 9] if raw.shape[1] == 10 else raw[:, 5]
                if abs(.5*raw[:, 4]@apparent+getattr(c, 'static_shift', 0.)-ref) > 1.e-8:
                    raise ValueError(f'inconsistent polarization work at {key}')
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def compare(key, data, device='cpu', *, cases=CASES, settings_fn=settings):
    """Compare full energies, surface fields and fixed-density and relaxed gradients."""
    c, row = cases[key], data['rows'][key]
    if c.failed:
        raise ValueError(f'no converged native reference for {key}')
    from electrolites.gfn import GFN
    mf = GFN(pv.molecule(c.base.geometry()), c.gfn, device=device, **settings_fn(c)).run()
    medium = mf.with_solvent
    dm = mf.make_rdm1()
    pop = np.asarray(row['populations'])
    occ, eps = np.moveaxis(np.asarray(row['orbitals']), -1, 0)
    grad = medium.grad(dm)
    if c.joint:
        grad += mf.with_pressure.grad(dm)
    if medium.eps != row['eps']:
        raise ValueError(f'wrong solvent permittivity for {key}')
    out = dict(name=key, device=device, energy=mf.e_tot-row['energy'],
               gradient=abs(mf.gradient()-row['gradient']).max(),
               charge=abs(mf.charges-pop[:, 0]).max(),
               occupation=abs(np.atleast_2d(mf.mo_occ)-occ).max(),
               orbital=abs(np.atleast_2d(mf.mo_energy)-eps).max(),
               volume=medium._host.volume()-row['volume'],
               total_area=medium._host['area'].sum()-row['area'],
               radii=abs(medium.radii_table.resolve(mf.mol)-row['radii']).max(),
               polarization=mf.components['moist']-row['polarization'],
               # ORCA prints half the AO contraction for this field.
               one_electron=.5*float(np.sum(medium.v*dm))-row['one_electron'],
               host=mf.components['moist']-medium.e,
               moist_gradient=abs(grad-row['moist_gradient']).max())
    if mf.spin_polarized:
        out['spin'] = abs(mf.spins-pop[:, 1]).max()
    if c.joint:
        out.update(static=mf.components['pv']-row['static'],
                   compression=mf.components['gostshyp']-row['compression'])
    if 'surface' in row:
        out.update(surface.point_errors(mf, row))
    return out


def _cli(cases, generate, read, compare, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--case', action='append', choices=cases)
    args = parser.parse_args()
    if not args.folder and (args.orca or args.write):
        parser.error('--orca and --write require --folder')
    data = generate(args.folder, args.orca, args.workers) if args.folder else read()
    if args.write:
        payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
        args.write.write_text(payload.replace('],[', '],\n[')+'\n')
        return
    for key in args.case or cases:
        if cases[key].failed:
            print(json.dumps(dict(name=key, scf=data['rows'][key]['scf'])))
        else:
            print(json.dumps(compare(key, data, args.device), allow_nan=False))


def main():
    _cli(CASES, generate, read, compare, __doc__)


if __name__ == '__main__':
    main()
