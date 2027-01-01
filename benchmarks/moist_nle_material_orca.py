"""Nonlocal screening in ORCA 7, Table 2.103 and material derivatives.

Run --folder DIR --orca /path/to/orca to generate native jobs, omit
--orca to reparse or omit both arguments to use the stored archive.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import dft, gto, scf

from benchmarks import _moist_surface as surface
from benchmarks import isodensity_orca as iso
from benchmarks.moist_slic_orca import IONS, KCAL
from electrolites import moist
from electrolites._population import host
from electrolites.moist_radii import RadiiSet, _ORCA_BOHR as BOHR

DATA = Path(__file__).with_name('data')/'moist_nle_material_orca7.json'
CONTROL_DATA = DATA.with_name('moist_nle_controls_orca7.json')
# Fixed geometries in angstrom. The printed table omits the coordinates.
ACETAMIDE = """C -1.03557002 -0.29663988 0.25656181
C 0.09175825 0.51371439 -0.31663089
O -0.07882522 1.55825710 -0.93362761
N 1.34000804 0.01245806 -0.10806095
H -1.58769813 0.31711619 0.97333873
H -1.70241510 -0.60342145 -0.55369377
H -0.67060368 -1.19124784 0.76843569
H 1.52075776 -0.84416292 0.39487412
H 2.12258812 0.53392636 -0.48119712"""
NITRO = """O -3.05692316 -1.49367150 0.74235983
C -2.55968111 -0.51004602 0.22736027
O -3.31794536 0.46003465 -0.31118060
C -1.10648721 -0.23240301 0.11420722
C -0.20863472 -1.17282310 0.64025828
C 1.17072428 -0.95647516 0.55815754
C 1.65137884 0.20878682 -0.05457123
N 3.09915499 0.44119799 -0.14359562
O 3.48208522 1.48377078 -0.69293277
O 3.85111221 -0.41895934 0.33583360
C 0.76178065 1.15457456 -0.58330213
C -0.61670616 0.93072821 -0.49715728
H -4.23733794 0.15019334 -0.16765911
H -0.58195152 -2.07876793 1.11663823
H 1.84896638 -1.69988672 0.97323801
H 1.12114286 2.06392715 -1.06185520
H -1.30067825 1.66981932 -0.91005582"""
MOLECULES = dict(**IONS, acetamide=(0, ACETAMIDE), para=(0, NITRO))
MANUAL = dict(Na=(-60.2, -42.6), NH4=(-79.6, -54.), F=(-92.7, -59.8), Cl=(-77.2, -50.5),
              acetamide=(-9.8, -3.5), para=(-9.6, -3.6))
OPTICAL = 1.78
INDEX = 1.3328
TABLE = {f'{case}/{mode}': (case, mode) for case in MOLECULES
         for mode in ('ief', 'fixed', 'default', 'optical')}


CONTROLS = {f'{kind}/{case}/{mode}': (kind, case+'/'+mode)
            for kind, cases in [('tight', ('acetamide', 'para')),
                                ('opt', ('NH4', 'acetamide', 'para'))]
            for case in cases for mode in ('fixed', 'ief')}


def table_deck(name):
    if name in CONTROLS:
        variant, base = CONTROLS[name]
        inp = table_deck(base)
        if variant == 'opt':
            return inp.replace('GSOLV', 'GSOLV Opt')
        threshold = ('%scf ConvCheckMode 0 TolE 1e-11 TolErr 1e-9 TolRMSP 1e-9 '
                     'TolMaxP 1e-8 MaxIter 250 end')
        return inp.replace('TightSCF', 'VeryTightSCF NoSOSCF').replace('* xyz', threshold+'\n* xyz')
    case, mode = TABLE[name]
    charge, xyz = MOLECULES[case]
    method = 'NONLOCAL' if mode in ('fixed', 'default') else 'IEFPCM'
    inp = f'! PBE def2-SVP TightSCF NoAutoStart GSOLV {method}(water) SVDW-DROP\n%maxcore 2200\n'
    if mode == 'optical':
        inp += f'%moist\n Epsilon {OPTICAL}\nend\n'
    elif mode in ('fixed', 'default'):
        high = f' Eps_Inf {OPTICAL}' if mode == 'fixed' else ''
        inp += f'%moist\n %nonlocal Lambda 20{high} end\nend\n'
    return inp+f'* xyz {charge} 1\n{xyz}\n*\n'


FIELDS = dict(ion=('H 0 0 0\nHe .1 .02 2.45', 1),
              water=('O 0 0 .15\nH 0 1.43 -.92\nH .14 -1.4 -.89', 0))
STEPS = dict(eps=.15, eps_inf=.005, correlation_length=.1, refractive_index=.003)
OFFSETS = (-2, -1, 1, 2)
SCAN = {f'{key}/{mode}': dict(eps=30., correlation_length=17., **optical)
        for key in FIELDS for mode, optical in
        [('optical', dict(eps_inf=1.96)), ('index', dict(refractive_index=1.4))]}
LIMITS = dict(default=('Lambda 20', ''), exact_water=('Lambda 20 Eps_Inf 1.77635584', ''),
              refr=('Lambda 20', 'Refrac 1.3328'),
              priority=('Lambda 20 Eps_Inf 1.78', 'Refrac 1.42'),
              explicit=('Lambda 20 Eps_Inf 1.78', ''), local=('Lambda 20 Eps_Inf 78.355', ''),
              short=('Lambda 5 Eps_Inf 78.355', ''), long=('Lambda 80 Eps_Inf 78.355', ''))
REJECTED = {
    'low': ('Lambda 20 Eps_Inf .95', '',
            'EPS_INF in the Nonlocal subblock of %moist must be at least 1'),
    'length': ('Lambda 0', '', 'LAMBDA in the Nonlocal subblock of %moist must be positive'),
    'missing': ('', '', 'the nonlocal model needs LAMBDA (A) in the %nonlocal subblock of %moist'),
    'index': ('Lambda 20', 'Refrac .92',
              'REFRAC in the %solvent subblock of %moist must be at least 1'),
    'high': ('Lambda 20 Eps_Inf 90', '', 'the nonlocal model needs EPS_INF <= EPSILON'),
}
UNITS = dict(energy='Eh', gradient='Eh/bohr', field_coordinates='bohr',
             table_coordinates='angstrom', input_length='angstrom',
             correlation_length='bohr', surface='atomic units')


def field_cases():
    for name, values in SCAN.items():
        yield name+'/center', values
        for key, value in values.items():
            for k in OFFSETS:
                yield f'{name}/{key}{k:+d}', {**values, key: value+k*STEPS[key]}


JOBS = dict(field_cases())


def field_deck(name):
    xyz, charge = FIELDS.get(name.partition('/')[0], FIELDS['ion'])
    if name in JOBS:
        params = JOBS[name]
        eps = params['eps']
        nle = f"Lambda {params['correlation_length']:.15g}"
        solvent = ''
        if 'eps_inf' in params:
            nle += f" Eps_Inf {params['eps_inf']:.15g}"
        else:
            solvent = f"Refrac {params['refractive_index']:.15g}"
    else:
        eps = 78.355
        nle, solvent = LIMITS[name] if name in LIMITS else REJECTED[name][:2]
    inp = ('! HF Bohrs def2-SVP VeryTightSCF NoSOSCF EnGrad NoAutoStart NONLOCAL(water) SVDW-DROP\n'
           f'%maxcore 1300\n%moist\n Epsilon {eps:.15g}\n Num_Leb 110\n'
           ' %drop WLeb_Prune 0 end\n %pcm Solver dense end\n')
    if solvent:
        inp += f' %solvent {solvent} end\n'
    if nle:
        inp += f' %nonlocal {nle} end\n'
    return (inp+'end\n%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG 1e-9 '
            'TolX 1e-9 TolErr 1e-10 MaxIter 250 TolRMSP 1e-10 TolMaxP 1e-9 DirectResetFreq 1 end\n'
            f'* xyz {charge} 1\n{xyz}\n*\n')


def _material(out, high, length):
    for key, val in [('Epsilon (high-frequency)', high), ('Epsilon (solute)', 1.),
                     ('Correlation length', length/BOHR)]:
        match = re.search(re.escape(key)+r' +\.\.\. +([\d.]+)', out)
        if not match or abs(float(match[1])-val) > 5.1e-7:
            raise ValueError(f'inconsistent {key}')


def _surface(path, kind):
    suffix = kind.lower().replace('-', '')
    lines = (path/f'case.{suffix}').read_text().splitlines()
    label = 'Nonlocal electrostatics' if kind == 'NONLOCAL' else kind
    if 'MOIST radii (GAUSS)' not in lines[3] or f'{label} energy' not in lines[14]:
        raise ValueError(f'invalid native surface at {path}')
    n = int(lines[1].split()[0])
    return dict(points=n, surface={suffix: surface._surface(path, suffix, n)})


def _table(folder, name, exe):
    from benchmarks.moist_slic_orca import _output
    variant, base = CONTROLS.get(name, ('table', name))
    path = folder/variant/base
    case, mode = TABLE[base]
    inp = table_deck(name)
    if exe and name in CONTROLS:
        path.mkdir(parents=True, exist_ok=False)
        (path/'case.inp').write_text(inp)
        with (path/'case.out').open('w') as stream:
            subprocess.run([str(exe), 'case.inp'], cwd=path, stdin=subprocess.DEVNULL,
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=2700)
        exe = None
    nle = mode in ('fixed', 'default')
    kind = 'NONLOCAL' if nle else 'IEF-PCM'
    out = _output(path, inp, exe, kind, 'SVDW-DROP', 170, OPTICAL if mode == 'optical' else 78.355)
    if nle:
        _material(out, OPTICAL if mode == 'fixed' else INDEX**2, 20.)
    summary = out.split('SOLVATION FREE ENERGY (GSOLV)')[-1]
    geometry = 'optimized in each phase' if variant == 'opt' else 'input geometry in both phases'
    if (geometry not in summary
            or ('Nonlocal' if nle else kind)+', SvdW-DROP cavity' not in summary
            or not re.search(r'Solver +\.\.\. +2 Iterative \(GMRES\)', out)
            or out.count('SCF CONVERGED AFTER') < 2):
        raise ValueError(f'invalid GSOLV output at {path}')

    def number(label):
        return float(re.search(r'^\s*'+re.escape(label)+r'\s+([-\d.]+)', summary, re.M)[1])

    label = 'Nonlocal electrostatics' if nle else kind
    row = dict(input=inp, gas=number('E(gas)'), solution=number('E(solution)'),
               model=number(f'moist energy ({label})'), dg=number('dGsolv = E(solution) - E(gas)'))
    orbital = re.findall(r'Last Orbital Gradient +\.\.\. +([\d.eE+-]+)', out)
    row['orbital'] = float(orbital[-1])
    if variant == 'opt':
        if out.count('THE OPTIMIZATION HAS CONVERGED') != 2:
            raise ValueError(f'incomplete phase optimization at {path}')
        atoms = [line.split()[0] for line in MOLECULES[case][1].splitlines()]
        row['geometry'] = {}
        for tag, stem in [('gas', 'case_gas'), ('solution', 'case')]:
            lines = (path/(stem+'.xyz')).read_text().splitlines()
            if ([s.split()[0] for s in lines[2:]] != atoms
                    or abs(float(lines[1].split()[-1])-row[tag]) > 1.e-9):
                raise ValueError(f'inconsistent optimized state at {path}')
            row['geometry'][tag] = [list(map(float, s.split()[1:])) for s in lines[2:]]
    else:
        energies = list(map(float, re.findall(r'FINAL SINGLE POINT ENERGY +([-\d.]+)', out)))
        if (len(energies) != 2
                or max(abs(np.array(energies)-[row['gas'], row['solution']])) > 1.e-9):
            raise ValueError(f'inconsistent phase energies at {path}')
    if variant == 'table' and mode in ('fixed', 'ief'):
        row.update(_surface(path, kind))
    return name, row


def _field(folder, name, exe):
    from benchmarks.moist_slic_orca import _output
    path = folder/'fields'/name
    inp = field_deck(name)
    if name in REJECTED:
        if exe:
            try:
                iso.run(exe, path, inp)
            except subprocess.CalledProcessError:
                pass
        text = (path/'case.out').read_text()
        msg = REJECTED[name][2]
        if (inp != (path/'case.inp').read_text() or 'Program Version 7.0.0' not in text
                or 'Error (ORCA/MOIST): '+msg not in text or 'ORCA TERMINATED NORMALLY' in text):
            raise ValueError(f'unexpected native rejection at {path}')
        return name, dict(input=inp, message=msg)
    if name in JOBS:
        args = JOBS[name]
        eps, length = args['eps'], args['correlation_length']
        high = args.get('eps_inf', args.get('refractive_index', INDEX)**2)
    else:
        parts = LIMITS[name][0].split()
        eps, length = 78.355, float(parts[1])
        high = float(parts[3]) if len(parts) == 4 else INDEX**2
    out = _output(path, inp, exe, 'NONLOCAL', 'SVDW-DROP', 110, eps)
    _material(out, high, length)
    if (not re.search(r'Solver +\.\.\. +1 Dense', out)
            or not re.search(r'Main tolerance +\.\.\. +1.00E-13', out)):
        raise ValueError(f'inconsistent tolerances at {path}')
    raw = [x for x in (path/'case.engrad').read_text().splitlines()
           if x.strip() and not x.lstrip().startswith('#')]
    energy = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-\d.]+)', out)[-1])
    xyz, _ = FIELDS.get(name.partition('/')[0], FIELDS['ion'])
    coords = [[{'H': 1, 'He': 2, 'O': 8}[line[0]], *map(float, line[1:])]
              for line in (s.split() for s in xyz.splitlines())]
    n = len(coords)
    if (len(raw) != 2+4*n or int(raw[0]) != n or abs(energy-float(raw[1])) > 1.e-9
            or not np.array_equal(np.array([x.split() for x in raw[2+3*n:]], float), coords)):
        raise ValueError(f'inconsistent EnGrad at {path}')
    row = dict(input=inp, energy=energy, gradient=list(map(float, raw[2:2+3*n])))
    if name.endswith('/center'):
        row.update(_surface(path, 'NONLOCAL'))
    return name, row


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        table = dict(pool.map(lambda name: _table(folder, name, exe), TABLE))
        fields = dict(pool.map(lambda name: _field(folder, name, exe),
                               (*JOBS, *LIMITS, *REJECTED)))
    return _validate(dict(program='ORCA 7.0.0', moist='1.2.1-alpha (ba52c8c)', units=UNITS,
                          steps=STEPS, offsets=list(OFFSETS), table=table, fields=fields))


def _points(row, suffix, xyz):
    if set(row['surface']) != {suffix}:
        raise ValueError(f'inconsistent {suffix} surface list')
    a = np.asarray(row['surface'][suffix])
    if (a.shape != (row['points'], len(surface.columns(suffix))) or row['points'] < 1
            or not np.isfinite(a).all() or np.any(a[:, 3] < 0.)
            or not np.isin(a[:, 8], np.arange(len(xyz.splitlines()))).all()):
        raise ValueError(f'invalid {suffix} surface')


def generate_controls(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        table = dict(pool.map(lambda name: _table(folder, name, exe), CONTROLS))
    return _validate(dict(program='ORCA 7.0.0', moist='1.2.1-alpha (ba52c8c)', units=UNITS,
                          table=table), controls=True)


def _validate(data, controls=False):
    table, fields = data['table'], data.get('fields', {})
    if controls:
        if set(table) != set(CONTROLS) or fields:
            raise ValueError('invalid native NLE controls')
    elif (data['steps'] != STEPS or data['offsets'] != list(OFFSETS)
          or set(table) != set(TABLE) or set(fields) != set(JOBS) | set(LIMITS) | set(REJECTED)):
        raise ValueError('invalid native parameter scans')
    if (data['program'] != 'ORCA 7.0.0' or data['moist'] != '1.2.1-alpha (ba52c8c)'
            or data['units'] != UNITS):
        raise ValueError('inconsistent native NLE data')
    for name, row in table.items():
        if (row['input'] != table_deck(name) or not 0. <= row['orbital'] < np.inf
                or not np.isfinite([row[k] for k in ('gas', 'solution', 'model', 'dg')]).all()
                or abs(row['solution']-row['gas']-row['dg']) > 1.51e-9):
            raise ValueError(f'inconsistent GSOLV calculation for {name}')
        if controls:
            variant, base = CONTROLS[name]
            if variant == 'opt':
                n = len(MOLECULES[TABLE[base][0]][1].splitlines())
                for phase in ('gas', 'solution'):
                    xyz = row['geometry'][phase]
                    if np.shape(xyz) != (n, 3) or not np.isfinite(xyz).all():
                        raise ValueError(f'invalid optimized coordinates for {name}')
            continue
        case, mode = TABLE[name]
        if mode in ('fixed', 'ief'):
            _points(row, 'nonlocal' if mode == 'fixed' else 'iefpcm', MOLECULES[case][1])
    for name, row in fields.items():
        if row['input'] != field_deck(name):
            raise ValueError(f'invalid native deck for {name}')
        if name in REJECTED:
            if row != dict(input=field_deck(name), message=REJECTED[name][2]):
                raise ValueError(f'invalid rejection for {name}')
            continue
        xyz, _ = FIELDS.get(name.partition('/')[0], FIELDS['ion'])
        if (np.shape(row['gradient']) != (3*len(xyz.splitlines()),)
                or not np.isfinite([row['energy'], *row['gradient']]).all()):
            raise ValueError(f'invalid parameter scan for {name}')
        if name.endswith('/center'):
            _points(row, 'nonlocal', xyz)
    return data


def read(path=DATA, controls=False):
    return _validate(json.loads(path.read_text()), controls)


def _reference(mf, gpu):
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    return mf


def compare_table(name, data, gpu=False):
    """Recompute both phases, using ORCA's final coordinates for optimization controls."""
    variant, key = CONTROLS.get(name, ('table', name))
    case, mode = TABLE[key]
    charge, xyz = MOLECULES[case]
    row = data['table'][name]

    def base(phase):
        geometry = xyz
        if variant == 'opt':
            atoms = (line.split()[0] for line in xyz.splitlines())
            geometry = list(zip(atoms, row['geometry'][phase]))
        mol = gto.M(atom=geometry, charge=charge, basis='def2-svp', verbose=0)
        mf = dft.RKS(mol, xc='pbe')
        mf.small_rho_cutoff = 0.
        mf.grids.level = 3
        return _reference(mf.density_fit(auxbasis='def2-universal-jfit', only_dfj=True), gpu)

    method, args = 'IEF-PCM', {}
    if mode in ('fixed', 'default'):
        optical = dict(eps_inf=OPTICAL) if mode == 'fixed' else dict(refractive_index=INDEX)
        args = dict(correlation_length=20./BOHR, nle_source='mixed', **optical)
        method = 'NLE'
    eps = OPTICAL if mode == 'optical' else 78.355
    gas = base('gas')
    wet = moist.attach(base('solution'), method, eps, point_potential=True, lebedev_order=21,
                       scheme='ORCA7', wleb_prune=2, radii_table=RadiiSet(),
                       solver='iterative', **args)
    for mf in (gas, wet):
        mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-7, max_cycle=180)
        if not mf.converged:
            raise RuntimeError(f'SCF did not converge for {name}')
    result = dict(name=name, gpu=gpu, gas=float(gas.e_tot)-row['gas'],
                  solution=float(wet.e_tot)-row['solution'],
                  model=float(wet.with_solvent.e)-row['model'],
                  dg=float(wet.e_tot-gas.e_tot)-row['dg'])
    if 'surface' in row:
        result.update(surface.point_errors(wet, row))
    return result


def native_derivatives(name, fields):
    d = {}
    for key in SCAN[name]:
        step = STEPS[key]/(BOHR if key == 'correlation_length' else 1.)
        mm, m, p, pp = [fields[f'{name}/{key}{k:+d}']['energy'] for k in OFFSETS]
        d[key] = (8.*(p-m)-pp+mm)/(12.*step)
    return d


def compare_parameters(name, data, gpu=False):
    from electrolites import moist_nle
    row = data['fields'][name+'/center']
    xyz, charge = FIELDS[name.partition('/')[0]]
    mol = gto.M(atom=xyz, charge=charge, unit='bohr', basis='def2-svp', verbose=0)
    args = SCAN[name].copy()
    args['correlation_length'] /= BOHR
    mf = moist.attach(_reference(scf.RHF(mol), gpu), 'NLE', **args, point_potential=True,
                      nle_source='mixed', scheme='ORCA7', lebedev_order=17, wleb_prune=0,
                      drop_tolerance=1.e-13, radii_table=RadiiSet())
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=250)
    if not mf.converged:
        raise RuntimeError(f'SCF did not converge for {name}')
    grad = host(mf.nuc_grad_method().kernel()).ravel()
    analytic = moist_nle.parameter_derivatives(mf)
    fd = native_derivatives(name, data['fields'])
    return dict(name=name, gpu=gpu, energy=float(mf.e_tot)-row['energy'],
                gradient=float(abs(grad-row['gradient']).max()), parameters=analytic,
                errors={key: analytic[key]-value for key, value in fd.items()},
                **surface.point_errors(mf, row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--case', nargs='+', choices=(*TABLE, *SCAN, *CONTROLS))
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    args.data = args.data or (CONTROL_DATA if args.controls else DATA)
    if args.case and any((k in CONTROLS) != args.controls for k in args.case):
        parser.error('use --controls only with tight/ or opt/ cases')
    if args.controls and args.gpu and not args.case:
        parser.error('name a control with --case for a GPU replay')
    if (args.orca or args.save) and not args.folder:
        parser.error('--orca and --save require --folder')
    if args.orca and args.folder.exists() and any(args.folder.iterdir()):
        parser.error('use a fresh ORCA directory')
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        builder = generate_controls if args.controls else generate
        data = builder(args.folder, exe, args.workers)
        if args.save:
            text = json.dumps(data, separators=(',', ':'), allow_nan=False)
            args.data.write_text(text.replace('],[', '],\n[')+'\n')
    else:
        data = read(args.data, args.controls)
    if args.controls and not args.case:
        for name, row in data['table'].items():
            print(name, 'MOIST %.6f, GSOLV %.6f kcal/mol' % (row['model']*KCAL, row['dg']*KCAL))
        return
    for name in args.case or (*SCAN, *TABLE):
        run = compare_parameters if name in SCAN else compare_table
        print(json.dumps(run(name, data, args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
