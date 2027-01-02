"""Native GFN1/2 and static pressure-volume work in ORCA 7.

Use --folder DIR --orca /path/to/orca for new runs, omit --orca to
reparse or omit both to compare against the stored archive.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto
from pyscf.data.elements import charge

from benchmarks import _moist_surface as surface
from benchmarks import gfn_parameters as native

DATA = Path(__file__).with_name('data')/'gfn_pv_orca7.json'
BOHR = native.BOHR
PRESSURES = {'bar': (.1, 'PV(1000bar)'), 'gpa': (.1, 'PV(0.1GPa)'),
             'high': (25., 'PV(25GPa)'), 'override': (5., 'PV(1000bar)'),
             'gas': (None, ''), 'zero': (0., 'PV(0GPa)'), 'mid': (3., 'PV(3GPa)'),
             'six': (6., 'PV(6GPa)')}
CAVITIES = {'svdw': 'DROP', 'cfc': 'CFC-DROP', 'iswig': 'ISWIG'}
STEP = .001
OFFSETS = (-2, -1, 1, 2)


def dichloroethane(torsion):
    """Two tetrahedral starting fragments with a specified Cl-C-C-Cl torsion."""
    atoms = ['C -.77 .01 .02', 'C .77 .01 .02']
    for sign, angle in [(-1, 14.), (1, 14.+torsion)]:
        for i, (atom, r) in enumerate([('Cl', 1.78), ('H', 1.09), ('H', 1.09)]):
            phi = np.radians(angle+120.*i)
            off = r*np.sqrt(8.)/3.
            x, y, z = sign*(.77+r/3.), .01+off*np.cos(phi), .02+off*np.sin(phi)
            atoms.append(f'{atom} {x:.10f} {y:.10f} {z:.10f}')
    return 0, 1, ';'.join(atoms)


SYSTEMS = {
    'water': (0, 1, 'O 0 .1 .03;H .91 -.02 .14;H -.21 .93 -.09'),
    'formaldehyde': (0, 1, 'C 0 .1 -.07;O 1.19 0 .02;H -.55 .99 .1;H -.54 -.84 -.13'),
    'ammonium': (1, 1, 'N .04 .02 0;H .6 .6 .6;H .58 -.6 -.6;H -.6 .6 -.6;H -.6 -.6 .6'),
    'formate': (-1, 1, 'C .1 0 0;O 1.13 .55 .05;O -1.05 .72 0;H -.02 -1.12 .1'),
    'dimer': (0, 1, 'O 0 0 0;H .961 0 .015;H -.251 .927 -.06;O 2.839 .01 0;'
                    'H 3.447 .498 .574;H 3.032 -.928 .18'),
    'oh': native.MOLECULES['oh'],
    'gauche': dichloroethane(65.),
    'trans': dichloroethane(178.),
}


@dataclass(frozen=True)
class Case:
    gfn: int
    name: str
    pressure: str = 'gas'
    cavity: str = 'svdw'
    offset: int = 0
    optimize: bool = False
    mixer: bool | None = None
    very_tight: bool = False

    @property
    def pv(self):
        return PRESSURES[self.pressure][0]

    @property
    def method(self):
        return ('sp' if self.name == 'oh' else '')+f'GFN{self.gfn}-xTB'

    def geometry(self):
        q, mult, geom = SYSTEMS[self.name]
        if self.offset:
            atoms = geom.split(';')
            _, x, y, z = atoms[1].split()
            atoms[1] = f'H {float(x)+self.offset*STEP*BOHR:.14f} {y} {z}'
            geom = ';'.join(atoms)
        return q, mult, geom

    def deck(self, final=None):
        q, mult, geom = self.geometry() if final is None else final
        task = 'VeryTightOpt' if self.very_tight else 'TightOpt'
        if not self.optimize or final is not None:
            task = 'EnGrad'
        inp = f'! Native-{self.method} {task} NoSym NoAutoStart VeryTightSCF PrintMOs'
        if self.pv is not None:
            inp += ' '+PRESSURES[self.pressure][1]
            if self.cavity != 'svdw':
                inp += ' '+CAVITIES[self.cavity]
        inp += ('\n%scf ConvCheckMode 0 TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9 '
                'MaxIter 300 end\n%output Print[P_OrbEn] 2 end\n')
        if self.mixer is not None:
            value = 'true' if self.mixer else 'false'
            inp = inp.replace('%scf ', f'%scf UseXTBMixer {value} ')
        if self.pressure == 'override':
            inp += '%moist PV_Pressure 5.0 end\n'
        return inp+f'* xyz {q} {mult}\n'+geom.replace(';', '\n')+'\n*\n'


def cases():
    for gfn in (1, 2):
        for name in ('water', 'formaldehyde', 'ammonium', 'formate', 'dimer', 'oh'):
            key = f'{gfn}/{name}'
            yield key+'/gas', Case(gfn, name)
            for cavity in CAVITIES:
                yield key+'/'+cavity, Case(gfn, name, 'high', cavity)
        for pressure in ('bar', 'gpa', 'override'):
            yield f'{gfn}/water/{pressure}', Case(gfn, 'water', pressure)
        for mode in ('gas', *CAVITIES):
            for offset in OFFSETS:
                case = Case(gfn, 'water') if mode == 'gas' else Case(gfn, 'water', 'high', mode)
                yield f'{gfn}/scan/{mode}{offset:+d}', replace(case, offset=offset)
        for pressure in ('gas', 'bar', 'high'):
            case = Case(gfn, 'water', pressure, optimize=True)
            yield f'{gfn}/opt/water/{pressure}', case
            if pressure == 'high':
                yield f'{gfn}/tight/water/{pressure}', replace(case, very_tight=True)
    for name in ('gauche', 'trans'):
        for pressure in ('gas', 'mid', 'six'):
            case = Case(2, name, pressure, optimize=True)
            yield f'2/opt/{name}/{pressure}', case
            if pressure != 'gas':
                yield f'2/tight/{name}/{pressure}', replace(case, very_tight=True)

    for label, mixer in [('auto', None), ('on', True), ('off', False)]:
        for pressure in ('gas', 'zero', 'bar', 'high'):
            if label == 'auto' and pressure in ('gas', 'high'):
                continue  # already present as 2/oh/gas and 2/oh/svdw
            yield f'2/mixer/{label}/{pressure}', Case(2, 'oh', pressure, mixer=mixer)


CASES = dict(cases())


def _run(path, inp, exe):
    if exe:
        path.mkdir(parents=True, exist_ok=False)
        (path/'case.inp').write_text(inp)
        with (path/'case.out').open('w') as stream:
            subprocess.run([str(exe), 'case.inp'], cwd=path, stdin=subprocess.DEVNULL,
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600)
    text = (path/'case.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0' not in text or (path/'case.inp').read_text() != inp
            or '\n'.join(echo).rstrip() != inp.rstrip() or 'ORCA TERMINATED NORMALLY' not in text
            or 'SCF CONVERGED AFTER' not in text or 'SCF NOT CONVERGED' in text):
        raise ValueError(f'incomplete ORCA calculation or inconsistent input at {path}')
    return text


def _optimized(path, case, exe):
    text = _run(path, case.deck(), exe)
    if text.count('THE OPTIMIZATION HAS CONVERGED') != 1:
        raise ValueError(f'incomplete optimization at {path}')
    q, mult, geo = case.geometry()
    lines = (path/'case.xyz').read_text().splitlines()
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    if (abs(float(lines[1].split()[-1])-final) > 1.e-9 or
            [s.split()[0] for s in geo.split(';')] != [s.split()[0] for s in lines[2:]]):
        raise ValueError(f'changed atom order or inconsistent geometry at {path}')
    return (q, mult, ';'.join(' '.join(s.split()) for s in lines[2:])), final


def _coords(geometry):
    rows = [line.split() for line in geometry[2].split(';')]
    return [r[0] for r in rows], np.array([r[1:] for r in rows], float)/BOHR


def molecule(geometry):
    atoms, xyz = _coords(geometry)
    return gto.M(atom=list(zip(atoms, xyz)), charge=geometry[0], spin=geometry[1]-1,
                 unit='bohr', basis=[[0, [1., 1.]]], verbose=0)


def _pressure(path, case, text, geometry):
    cavity = {'svdw': 'SVDW-DROP', 'cfc': 'CFC-DROP', 'iswig': 'ISWIG'}[case.cavity]
    if ('v1.2.1-alpha (ba52c8c)' not in text
            or 'Setting regular ORCA SCF and ShellPairData' not in text
            or f'Components used: {cavity} CAVITY, PV' not in text
            or not re.search(r'NUM_LEB \(points per atom\) +\.\.\. +170\b', text)
            or (cavity != 'ISWIG'
                and not re.search(r'WLEB_PRUNE \(DROP\) +\.\.\. +2\b', text))):
        raise ValueError(f'inconsistent cavity settings at {path}')
    atoms, xyz = _coords(geometry)
    lines = (path/'case.pv').read_text().splitlines()
    n = int(lines[1].split()[0])
    p, au, volume, area, work, energy, fock = [float(lines[i].split()[0])
                                             for i in (6, 7, 9, 10, 12, 13, 14)]
    raw = np.asarray([s.split() for s in lines[19:19+len(atoms)]], float)
    moist = float(re.search(r'MOIST Solvation +: +([-\d.]+) Eh', text)[1])
    if (int(lines[0].split()[0]) != len(atoms) or p != case.pv or fock or energy != work
            or abs(energy-moist) > 5.01e-10 or 'MOIST radii (GAUSS)' not in lines[3]
            or not np.array_equal(raw[:, -1], [charge(a) for a in atoms])
            or np.max(abs(raw[:, :3]-xyz)) > 6.e-9):
        raise ValueError(f'inconsistent PV header at {path}')
    gradient = text.split('\nMOIST GRADIENT\n')[-1].split('Norm of the MOIST gradient')[0]
    rows = [l.split() for l in gradient.splitlines() if ':' in l]
    if ([l[1] for l in rows] != atoms or [int(l[0]) for l in rows] != list(range(1, len(atoms)+1))):
        raise ValueError(f'invalid native MOIST gradient at {path}')
    values = dict(pv=p, atomic_pressure=au, volume=volume, area=area, work=moist,
                  radii=raw[:, 3].tolist(), points=n,
                  pressure_gradient=[[float(x) for x in row[3:]] for row in rows])
    if not case.offset:
        values['surface'] = {'pv': surface._surface(path, 'pv', n)}
    return values


def _record(folder, name, exe):
    case = CASES[name]
    path = folder/name
    final, e = _optimized(path/'opt', case, exe) if case.optimize else (None, None)
    inp = case.deck(final)
    text = _run(path/'grad', inp, exe)
    if not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(case.gfn)+r'-xTB\b', text):
        raise ValueError(f'wrong GFN model at {path}')
    geo = final or case.geometry()
    row = native._parse(path/'grad', text, case.name, geometry=geo, stem='case')
    row.update(input=inp, xtb_mixer='Using special xTB SCF mixer' in text)
    if final:
        row.update(optimization=dict(input=case.deck(), geometry=final[2], energy=e))
    if case.pv is not None:
        row.update(_pressure(path/'grad', case, text, geo))
    elif 'MOIST Solvation' in text or (path/'grad'/'case.pv').exists():
        raise ValueError(f'unexpected pressure on the gas reference at {path}')
    return name, row


META = dict(program='ORCA 7.0.0', moist='1.2.1-alpha (ba52c8c)', step=STEP,
            units=dict(energy='Eh', gradient='Eh/bohr', geometry='angstrom',
                       pv='GPa', surface='atomic units', step='bohr'))
# From the MOIST component type and CODATA 2018, in Eh/bohr^3 per GPa.
GPA2018 = 1.e9*5.29177210903e-11*(2.4188843265857e-17)**2/9.1093837015e-31


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        data = dict(pool.map(lambda name: _record(folder, name, exe), CASES))
    return _validate(dict(meta=META, rows=data))


def _geometry(case, row):
    if not case.optimize:
        return case.geometry()
    return (*SYSTEMS[case.name][:2], row['optimization']['geometry'])


def _validate(data):
    if data['meta'] != META or set(data['rows']) != set(CASES):
        raise ValueError('inconsistent native GFN pV archive')
    for name, row in data['rows'].items():
        case = CASES[name]
        original, _ = _coords(case.geometry())
        geo = _geometry(case, row)
        atoms, xyz = _coords(geo)
        n, nspin = len(atoms), (2 if case.name == 'oh' else 1)
        if case.optimize:
            opt = row['optimization']
            if (opt['input'] != case.deck() or not np.isfinite(opt['energy'])
                    or abs(opt['energy']-row['energy']) > 1.e-8):
                raise ValueError(f'inconsistent optimized point for {name}')
        if (row['input'] != case.deck(geo if case.optimize else None) or atoms != original
                or row['xtb_mixer'] is not (case.pv is None and case.mixer is not False)
                or xyz.shape != (n, 3) or not np.isfinite(xyz).all()
                or not np.isfinite(row['energy']) or np.shape(row['gradient']) != (n, 3)
                or np.shape(row['populations']) != (n, nspin)
                or np.ndim(row['orbitals']) != 3 or len(row['orbitals']) != nspin
                or np.shape(row['orbitals'])[-1] != 2
                or not all(np.isfinite(row[k]).all() for k in ('gradient', 'populations',
                                                               'orbitals'))):
            raise ValueError(f'inconsistent electronic record for {name}')
        if case.pv is None:
            if 'work' in row or 'surface' in row:
                raise ValueError(f'unexpected gas contribution for {name}')
            continue
        p = row['atomic_pressure']
        if (case.pv != row['pv'] or not np.isfinite([p, row['volume'], row['area'],
                                                     row['work']]).all()
                or abs(p-case.pv*GPA2018) > 1.e-15*case.pv
                or min(row['volume'], row['area']) <= 0.
                or abs(row['work']-p*row['volume']) > 1.e-11
                or np.shape(row['pressure_gradient']) != (n, 3)
                or not np.isfinite(row['pressure_gradient']).all()
                or np.shape(row['radii']) != (n,) or not np.isfinite(row['radii']).all()
                or min(row['radii']) <= 0. or row['points'] < 1):
            raise ValueError(f'inconsistent pressure or volume for {name}')
        if case.offset:
            continue
        raw = np.asarray(row['surface']['pv'])
        if (raw.shape != (row['points'], len(surface.columns('pv'))) or not np.isfinite(raw).all()
                or not np.isin(raw[:, -1], np.arange(n)).all() or np.min(raw[:, 3]) < 0.
                or abs(raw[:, 7].sum()-row['volume']) > 1.e-9
                or abs(raw[:, 8].sum()-row['work']) > 1.e-11
                or abs(raw[:, 3].sum()-row['area']) > 1.e-7
                or abs(raw[:, 7]*p-raw[:, 8]).max() > 1.e-14):
            raise ValueError(f'inconsistent point data for {name}')
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))



def projected(xyz, gradient):
    """Remove translations and infinitesimal rotations for an endpoint diagnostic."""
    x = xyz-xyz.mean(axis=0)
    rot = np.cross(np.eye(3)[:, None], x).reshape(3, -1).T
    g = (gradient-gradient.mean(axis=0)).ravel()
    return (g-rot @ np.linalg.lstsq(rot, g, rcond=None)[0]).reshape(-1, 3)


def compare(name, data, device='cpu'):
    """Check total energies, raw Cartesian gradients and point data against native GFN."""
    from electrolites.gfn import GFN
    from electrolites import pressure
    case, row = CASES[name], data['rows'][name]
    mol = molecule(_geometry(case, row))
    opts = None if case.pv is None else dict(cavity=CAVITIES[case.cavity])
    settings = dict(spin_polarized=case.name == 'oh', device=device,
                    pv=case.pv, pressure_options=opts)
    default = GFN(mol, case.gfn, **settings).run()
    # For OH the regular ORCA SCF retains the symmetric half-occupied pair.
    # Keep both energies so that the independent occupancy choice stays visible.
    equal = case.name == 'oh' and case.gfn == 2 and not row['xtb_mixer']
    mf = GFN(mol, case.gfn, resolve_degeneracy=False, **settings).run() if equal else default
    g = mf.gradient()
    pop = np.array(row['populations'])
    occ, eps = np.moveaxis(np.array(row['orbitals']), -1, 0)
    out = dict(name=name, device=device, energy=mf.e_tot-row['energy'],
               gradient=abs(g-row['gradient']).max(), charge=abs(mf.charges-pop[:, 0]).max(),
               occupation=abs(np.atleast_2d(mf.mo_occ)-occ).max(),
               orbital=abs(np.atleast_2d(mf.mo_energy)-eps).max())
    if equal:
        out.update(default_energy=default.e_tot-row['energy'], relaxation=default.e_tot-mf.e_tot)
    if mf.spin_polarized:
        out['spin'] = abs(mf.spins-pop[:, 1]).max()
    if case.optimize:
        out['raw_max'] = abs(g).max()
        out['internal_max'] = abs(projected(mf.xyz, g)).max()
    if case.pv is None:
        return out
    load = mf.with_pressure
    s = load.surface
    shift = (load.pv*pressure.GPA-row['atomic_pressure'])*row['volume']
    out.update(volume=load.volume()-row['volume'], area=s['area'].sum()-row['area'],
               work=mf.components['pv']-row['work'],
               radii=abs(load.radii_table.resolve(mol)-row['radii']).max(),
               pressure_gradient=abs(load.pv*pressure.GPA*s.volume_gradient()
                                     -row['pressure_gradient']).max(),
               pressure_shift=shift, work_residual=mf.components['pv']-row['work']-shift)
    if 'surface' in row:
        owners = np.repeat(np.arange(mol.natm), [j-i for i, j in s['gslice_by_atom']])
        out.update(surface.point_errors(mf, row, owners))
    return out


def stencil(data, name):
    gfn, _, mode = name.split('/')
    rows = data['rows']
    mm, m, p, pp = [rows[f'{gfn}/scan/{mode}{k:+d}']['energy'] for k in OFFSETS]
    return (8.*(p-m)-pp+mm)/(12.*STEP)


def optimize(name, data, device='cpu'):
    """Relax the input structure in a fixed frame, then compare internal distances."""
    from scipy.linalg import null_space
    from scipy.optimize import minimize
    from scipy.spatial.distance import pdist
    from electrolites import xtb
    case, row = CASES[name], data['rows'][name]
    if not case.optimize:
        raise ValueError('choose an optimization case')
    mol = molecule(case.geometry())
    x = mol.atom_coords()
    # Eckart frame fixed by the input alone. The finite surface quadrature
    # can give a torque, so do not use rotation as a minimization degree.
    rot = np.cross(np.eye(3)[:, None], x-x.mean(axis=0)).reshape(3, -1)
    basis = null_space(np.vstack([np.tile(np.eye(3), (1, len(x))), rot]))

    def evaluate(u):
        xyz = x+(basis @ u).reshape(x.shape)
        current = mol.set_geom_(xyz, unit='bohr', symmetry=False, inplace=False)
        return xyz, xtb.run(current, case.gfn, backend='native', device=device,
                            pv=case.pv, grad=True)

    def fun(u):
        _, result = evaluate(u)
        return result.energy, basis.T @ result.gradient.ravel()

    relaxed = minimize(fun, np.zeros(basis.shape[1]), method='BFGS', jac=True,
                       options={'gtol': 1.e-7, 'maxiter': 160})
    if not relaxed.success:
        raise RuntimeError(f'{name} optimization failed: {relaxed.message}')
    xyz, result = evaluate(relaxed.x)
    _, reference = _coords(_geometry(case, row))
    out = dict(name=name, device=device, steps=relaxed.nit, energy=result.energy,
               energy_error=result.energy-row['energy'], max_gradient=abs(relaxed.jac).max(),
               max_distance_error=abs(pdist(xyz)-pdist(reference)).max())
    if case.pv is not None:
        out.update(volume=result.volume, volume_error=result.volume-row['volume'])
    control = name.replace('/opt/', '/tight/')
    if control != name and control in CASES:
        tight = data['rows'][control]
        _, target = _coords(_geometry(CASES[control], tight))
        out.update(tight_energy_error=result.energy-tight['energy'],
                   tight_max_distance_error=abs(pdist(xyz)-pdist(target)).max())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--optimize', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--case', nargs='+', choices=CASES)
    args = parser.parse_args()
    if (args.orca or args.save) and not args.folder:
        parser.error('--orca and --save require --folder')
    if args.orca and args.folder.exists() and any(args.folder.iterdir()):
        parser.error('use a fresh directory for native GFN calculations')
    if args.folder:
        data = generate(args.folder, args.orca.resolve() if args.orca else None, args.workers)
        if args.save:
            text = json.dumps(data, separators=(',', ':'), allow_nan=False)
            args.data.write_text(text.replace('],[', '],\n[')+'\n')
    else:
        data = read(args.data)
    run = optimize if args.optimize else compare
    selected = args.case or [k for k, v in CASES.items()
                             if not args.optimize or v.optimize and not v.very_tight]
    for name in selected:
        print(json.dumps(run(name, data, args.device), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
