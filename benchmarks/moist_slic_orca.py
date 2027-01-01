"""SLIC nonlinear solver, material responses and charge asymmetry in ORCA 7.

Use --folder DIR --orca /path/to/orca for a fresh set of native jobs,
--folder DIR to read it again, or omit both to use the stored archive.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import sqrt
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist

from benchmarks import _moist_surface as surface
from benchmarks import isodensity_orca as iso
from benchmarks.draco_orca import run
from electrolites import moist, moist_slic
from electrolites._population import host
from electrolites.moist_radii import RadiiSet

DATA = Path(__file__).with_name('data')/'moist_slic_orca7.json'
KCAL = nist.HARTREE2J*nist.AVOGADRO/4184.
R = 1.03/sqrt(3.)
NH4 = 'N 0 0 0\n'+'\n'.join(f'H {x*R:.11f} {y*R:.11f} {z*R:.11f}'
                           for x, y, z in [(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)])
IONS = {'Na': (1, 'Na 0 0 0'), 'F': (-1, 'F 0 0 0'), 'Cl': (-1, 'Cl 0 0 0'), 'NH4': (1, NH4)}
WATER = 'Alpha 0.5 Beta -17.1 Gamma -0.5'
CASES = {f'{ion}-{kind}': (ion, kind) for ion in IONS for kind in ('CPCM', 'SLIC')}
CASES.update({'Na-shift': ('Na', 'SLIC'), 'F-shift': ('F', 'SLIC'), 'Na-mu': ('Na', 'SLIC'),
              'Na-tight': ('Na', 'SLIC')})
REJECTED = {
    'steps': (WATER, 'Newton_MaxIter 1', 'Newton did not converge'),
    'loose': (WATER, 'Newton_Tol 1', 'NEWTON_TOL in %pcm must lie strictly between 0 and 1'),
    'zero': (WATER, 'Newton_Tol 0', 'NEWTON_TOL in %pcm must lie strictly between 0 and 1'),
    'limit': (WATER, 'Newton_MaxIter 0', 'NEWTON_MAXITER in %pcm must be at least 1'),
    'singular': ('Alpha 0.6 Beta -17.1 Gamma 0', '', 'SLIC flux condition is singular'),
    'missing': ('Alpha 0.5 Beta -17.1', '', 'SLIC needs ALPHA, BETA and GAMMA'),
}
# Table 2.102 specifies one decimal in kcal/mol. Keep it separate from the runs.
MANUAL = {'Na': (-124.9, -74.3), 'NH4': (-85.4, -57.8),
          'F': (-99.0, -128.3), 'Cl': (-77.6, -92.7)}
DIATOMIC = 'H 0 0 0\nHe .1 .02 2.45'
STEPS = dict(eps=.15, alpha=.001, beta=.05, gamma=.001, mu=.001, phi_static=.01)
OFFSETS = (-2, -1, 1, 2)


CONTROLS = {name+'-'+mode: (name, mode) for name in CASES
            if name.endswith(('-SLIC', '-CPCM')) for mode in ('fine', 'nori', 'unpruned')}
CONTROLS.update({f'NH4-{kind}-opt': ('NH4-'+kind, 'opt') for kind in ('CPCM', 'SLIC')})
UNITS = dict(coordinates='angstrom', energy='Eh', gradient='Eh/bohr', phi_static='Eh/e',
             beta='inverse atomic field', surface='atomic units', manual='kcal/mol')


def ion_deck(name):
    if name in CONTROLS:
        base, mode = CONTROLS[name]
        inp = ion_deck(base)
        if mode == 'unpruned':
            if '%moist' not in inp:
                inp = inp.replace('* xyz', '%moist\nend\n* xyz')
            return inp.replace('%moist\n', '%moist\n %drop WLeb_Prune 0 end\n')
        return inp.replace('GSOLV', dict(nori='NORI GSOLV', fine='DefGrid3 GSOLV',
                                         opt='GSOLV OPT')[mode])
    if name in REJECTED:
        ion, kind = 'Na', 'SLIC'
        slic, newton, _ = REJECTED[name]
    else:
        ion, kind = CASES[name]
        slic, newton = WATER, ''
        if name.endswith('-shift'):
            slic += ' Phi_Static 0.01'
        elif name == 'Na-mu':
            slic += ' Mu -0.2'
        elif name == 'Na-tight':
            newton = 'Newton_Tol 1e-14 Newton_MaxIter 18'
    charge, xyz = IONS[ion]
    inp = f'! PBE def2-SVP TightSCF NoAutoStart GSOLV {kind}(water) ISODENSITY\n%maxcore 1300\n'
    if kind == 'SLIC':
        inp += f'%moist\n %slic {slic} end\n'
        if newton:
            inp += f' %pcm {newton} end\n'
        inp += 'end\n'
    return inp+f'* xyz {charge} 1\n{xyz}\n*\n'


def parameters(explicit):
    values = dict(eps=25., alpha=.4, beta=-11., gamma=-.35, phi_static=.01)
    if explicit:
        values['mu'] = -.18
    return values


def field_deck(values):
    params = ' '.join(f'{k} {v:.15g}' for k, v in values.items() if k != 'eps')
    return ('! HF Bohrs def2-SVP VeryTightSCF NoSOSCF EnGrad NoAutoStart SLIC(water) SVDW-DROP\n'
            f"%maxcore 1300\n%moist\n Epsilon {values['eps']:.15g}\n Num_Leb 110\n"
            ' %drop WLeb_Prune 0 end\n'
            ' %pcm Solver dense Newton_Tol 1e-13 Newton_MaxIter 40 end\n'
            f' %slic {params} end\nend\n'
            '%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG 1e-9 TolX 1e-9 '
            'TolErr 1e-10 MaxIter 250 TolRMSP 1e-10 TolMaxP 1e-9 DirectResetFreq 1 end\n'
            f'* xyz 1 1\n{DIATOMIC}\n*\n')


def parameter_cases():
    for name in ('implicit', 'explicit'):
        values = parameters(name == 'explicit')
        yield name+'/center', values
        for key, value in values.items():
            for k in OFFSETS:
                yield f'{name}/{key}{k:+d}', {**values, key: value+k*STEPS[key]}


def _output(path, inp, exe, kind, cavity, grid, eps):
    out = iso._prepare(path, inp, exe)
    echo = re.findall(r'^\| *\d+> (.*)$', out, re.M)
    if (echo[:-1] != inp.splitlines() or 'v1.2.1-alpha (ba52c8c)' not in out
            or f'Components used: {cavity} CAVITY, {kind}' not in out
            or not re.search(r'ESP integrals +\.\.\. +point\s*$', out, re.M)
            or not re.search(r'Number of Leb\. points +\.\.\. +'+str(grid)+r'\b', out)
            or not re.search(r'Epsilon +\.\.\. +'+re.escape(f'{eps:.6f}'), out)):
        raise ValueError(f'unexpected native model at {path}')
    return out


def _surface(path, kind):
    suffix = kind.lower()
    lines = (path/f'case.{suffix}').read_text().splitlines()
    if 'MOIST radii (GAUSS)' not in lines[3] or f'{kind} energy' not in lines[14]:
        raise ValueError(f'unexpected {kind} surface at {path}')
    n = int(lines[1].split()[0])
    return dict(points=n, surface={suffix: surface._surface(path, suffix, n)})


def _slic_parameters(path, out, values):
    expected = {**values}
    expected.setdefault('mu', values['alpha']*np.tanh(values['gamma']))
    for name in ('alpha', 'beta', 'gamma', 'mu', 'phi_static'):
        label = 'Static potential' if name == 'phi_static' else name.title()
        match = re.search(label+r'\s+\.\.\.\s+([-\d.]+)', out)
        if not match or abs(float(match[1])-expected[name]) > 5.01e-7:
            raise ValueError(f'changed {name} at {path}')


def _ion(folder, name, exe):
    path = folder/'ions'/name
    inp = ion_deck(name)
    if name in REJECTED:
        if exe:
            try:
                run(exe, path, inp)
            except subprocess.CalledProcessError:
                pass
            # LEANSCF can report a fatal Newton failure with a zero process status.
            # Require its precise diagnostic and no normal termination in either case.
        out = (path/'case.out').read_text()
        message = REJECTED[name][2]
        if (inp != (path/'case.inp').read_text() or 'Program Version 7.0.0' not in out
                or message not in out or 'ORCA TERMINATED NORMALLY' in out):
            raise ValueError(f'unexpected rejection at {path}')
        row = dict(input=inp, message=message)
        if name == 'steps':
            residual, steps = re.search(r'\|F\|/\|F\(0\)\| = ([\d.E+-]+) after (\d+) steps',
                                        out).groups()
            row.update(residual=float(residual), steps=int(steps))
        return name, row
    base, mode = CONTROLS.get(name, (name, None))
    _, kind = CASES[base]
    out = _output(path, inp, exe, kind, 'ISODENSITY-DROP', 302 if mode == 'fine' else 170,
                  78.355)
    if not re.search(r'Solver +\.\.\. +2 Iterative \(GMRES\)', out):
        raise ValueError(f'unexpected solver at {path}')
    if kind == 'SLIC':
        params = dict(alpha=.5, beta=-17.1, gamma=-.5, phi_static=.01 if base.endswith('-shift') else 0.)
        if base == 'Na-mu':
            params['mu'] = -.2
        _slic_parameters(path, out, params)
    summary = out.split('SOLVATION FREE ENERGY (GSOLV)')[-1]
    geometry = 'optimized in each phase' if mode == 'opt' else 'input geometry in both phases'
    if (geometry not in summary or f'{kind}, Isodensity-DROP cavity' not in summary
            or out.count('SCF CONVERGED AFTER') < 2):
        raise ValueError(f'unexpected GSOLV calculation at {path}')

    def number(label):
        return float(re.search(r'^\s*'+re.escape(label)+r'\s+([-\d.]+)', summary, re.M)[1])

    row = dict(input=inp, gas=number('E(gas)'), solution=number('E(solution)'),
               model=number(f'moist energy ({kind})'), dg=number('dGsolv = E(solution) - E(gas)'))
    if mode == 'opt':
        if out.count('THE OPTIMIZATION HAS CONVERGED') != 2:
            raise ValueError(f'incomplete phase optimization at {path}')
        row['geometry'] = {}
        for tag, stem in [('gas', 'case_gas'), ('solution', 'case')]:
            lines = (path/(stem+'.xyz')).read_text().splitlines()
            if ([s.split()[0] for s in lines[2:]] != ['N', 'H', 'H', 'H', 'H']
                    or abs(float(lines[1].split()[-1])-row[tag]) > 1.e-9):
                raise ValueError(f'inconsistent optimized state at {path}')
            row['geometry'][tag] = [list(map(float, s.split()[1:])) for s in lines[2:]]
    else:
        energies = list(map(float, re.findall(r'FINAL SINGLE POINT ENERGY +([-\d.]+)', out)))
        if len(energies) != 2 or max(abs(np.array(energies)-[row['gas'], row['solution']])) > 1.e-9:
            raise ValueError(f'inconsistent phase energies at {path}')
    if name in CASES:
        row.update(_surface(path, kind))
    return name, row


def _field(folder, item, exe):
    key, values = item
    path = folder/'fields'/key
    inp = field_deck(values)
    out = _output(path, inp, exe, 'SLIC', 'SVDW-DROP', 110, values['eps'])
    _slic_parameters(path, out, values)
    if (not re.search(r'Solver +\.\.\. +1 Dense', out)
            or not re.search(r'Main tolerance +\.\.\. +1.00E-13', out)):
        raise ValueError(f'unexpected solver at {path}')
    raw = [x for x in (path/'case.engrad').read_text().splitlines()
           if x.strip() and not x.lstrip().startswith('#')]
    energy = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-\d.]+)', out)[-1])
    if (len(raw) != 10 or int(raw[0]) != 2 or abs(energy-float(raw[1])) > 1.e-9
            or not np.array_equal(np.array([line.split() for line in raw[8:]], float),
                                  [[1, 0., 0., 0.], [2, .1, .02, 2.45]])):
        raise ValueError(f'inconsistent EnGrad at {path}')
    row = dict(input=inp, energy=energy, gradient=list(map(float, raw[2:8])))
    if key.endswith('/center'):
        row.update(_surface(path, 'SLIC'))
    return key, row


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        ions = dict(pool.map(lambda name: _ion(folder, name, exe),
                             (*CASES, *CONTROLS, *REJECTED)))
        fields = dict(pool.map(lambda item: _field(folder, item, exe), parameter_cases()))
    return _validate(dict(program='ORCA 7.0.0', moist='1.2.1-alpha (ba52c8c)', units=UNITS,
                          steps=STEPS, offsets=list(OFFSETS), ions=ions, fields=fields))


def _check_surface(row, kind, natom):
    suffix = kind.lower()
    if set(row['surface']) != {suffix}:
        raise ValueError(f'inconsistent {suffix} surface list')
    table = np.asarray(row['surface'][suffix])
    columns = surface.columns(suffix)
    if (table.shape != (row['points'], len(columns)) or row['points'] < 1
            or not np.isfinite(table).all() or np.any(table[:, 3] < 0.)
            or not np.isin(table[:, columns.index('atom')], np.arange(natom)).all()):
        raise ValueError(f'invalid {suffix} surface')
    if suffix == 'slic' and abs(2.*table[:, 5]-table[:, 9]).max() > 1.01e-9:
        raise ValueError('inconsistent apparent and variational SLIC charges')


def _validate(data):
    ions, fields = data['ions'], data['fields']
    if (data['program'] != 'ORCA 7.0.0' or data['moist'] != '1.2.1-alpha (ba52c8c)'
            or data['units'] != UNITS or data['steps'] != STEPS or data['offsets'] != list(OFFSETS)
            or set(ions) != set(CASES) | set(CONTROLS) | set(REJECTED)
            or set(fields) != {key for key, _ in parameter_cases()}):
        raise ValueError('inconsistent native data')
    for name, row in ions.items():
        if row['input'] != ion_deck(name):
            raise ValueError(f'unexpected GSOLV input for {name}')
        if name in REJECTED:
            if row['message'] != REJECTED[name][2] or (name == 'steps' and (
                    row['steps'] != 1 or not 1.e-10 < row['residual'] < np.inf)):
                raise ValueError(f'inconsistent SLIC failure for {name}')
            continue
        if (not np.isfinite([row[k] for k in ('gas', 'solution', 'model', 'dg')]).all()
                or abs(row['solution']-row['gas']-row['dg']) > 1.51e-9):
            raise ValueError(f'inconsistent GSOLV energy for {name}')
        if name in CASES:
            ion, kind = CASES[name]
            _check_surface(row, kind, 5 if ion == 'NH4' else 1)
        if name.endswith('-opt'):
            for phase in ('gas', 'solution'):
                xyz = row['geometry'][phase]
                if np.shape(xyz) != (5, 3) or not np.isfinite(xyz).all():
                    raise ValueError(f'invalid coordinates for {name}')
    for key, values in parameter_cases():
        row = fields[key]
        if (row['input'] != field_deck(values) or np.shape(row['gradient']) != (6,)
                or not np.isfinite([row['energy'], *row['gradient']]).all()):
            raise ValueError(f'invalid parameter scan for {key}')
        if key.endswith('/center'):
            _check_surface(row, 'SLIC', 2)
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def ion_scf(name, gpu=False):
    ion, kind = CASES[name]
    charge, xyz = IONS[ion]
    mol = gto.M(atom=xyz, charge=charge, basis='def2-svp', verbose=0)

    def base():
        mf = dft.RKS(mol, xc='pbe')
        mf.small_rho_cutoff = 0.
        mf.grids.level = 3
        mf = mf.density_fit(auxbasis='def2-universal-jfit', only_dfj=True)
        return mf.to_gpu() if gpu else mf

    options = dict(solver='iterative')
    if kind == 'SLIC':
        options['slic'] = moist.SLIC_WATER
        if name.endswith('-shift'):
            options['phi_static'] = .01
        elif name == 'Na-mu':
            options['slic'] = dict(moist.SLIC_WATER, mu=-.2)
        elif name == 'Na-tight':
            options.update(newton_tol=1.e-14, newton_maxiter=18)
    gas = base()
    wet = moist.attach(base(), kind, 78.355, cavity='ISODENSITY', point_potential=True,
                       lebedev_order=21, scheme='ORCA7', wleb_prune=2, radii_table=RadiiSet(),
                       **options)
    for mf in (gas, wet):
        mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-7, max_cycle=180)
        if not mf.converged:
            raise RuntimeError(f'SCF did not converge for {name}')
    return gas, wet


def compare_ion(name, data, gpu=False):
    row = data['ions'][name]
    gas, wet = ion_scf(name, gpu)
    s = wet.with_solvent
    result = dict(name=name, gpu=gpu, gas=float(gas.e_tot)-row['gas'],
                  solution=float(wet.e_tot)-row['solution'], model=float(s.e)-row['model'],
                  dg=float(wet.e_tot-gas.e_tot)-row['dg'], **surface.point_errors(wet, row))
    if CASES[name][1] == 'SLIC':
        result['parameters'] = moist_slic.parameter_derivatives(wet)
        result['newton'] = s.solver_info['newton'].copy()
    return result


def _native_derivatives(fields, name):
    d = {}
    for key in parameters(name == 'explicit'):
        mm, m, p, pp = [fields[f'{name}/{key}{k:+d}']['energy'] for k in OFFSETS]
        d[key] = (8.*(p-m)-pp+mm)/(12.*STEPS[key])
    return d


def compare_parameters(name, data, gpu=False):
    row = data['fields'][name+'/center']
    args = parameters(name == 'explicit')
    eps, phi = args.pop('eps'), args.pop('phi_static')
    mol = gto.M(atom=DIATOMIC, unit='bohr', charge=1, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    wet = moist.attach(mf, 'SLIC', eps, slic=args, phi_static=phi, point_potential=True,
                       lebedev_order=17, scheme='ORCA7', wleb_prune=0, drop_tolerance=1.e-13,
                       newton_tol=1.e-13, newton_maxiter=40, radii_table=RadiiSet())
    wet.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=250)
    if not wet.converged:
        raise RuntimeError('HeH+ SCF did not converge')
    grad = host(wet.nuc_grad_method().kernel()).ravel()
    analytic = moist_slic.parameter_derivatives(wet)
    fd = _native_derivatives(data['fields'], name)
    return dict(name=name, gpu=gpu, energy=float(wet.e_tot)-row['energy'],
                gradient=float(abs(grad-row['gradient']).max()), parameters=analytic,
                errors={key: value-fd[key] for key, value in analytic.items()},
                **surface.point_errors(wet, row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--case', nargs='+', choices=(*CASES, 'implicit', 'explicit'))
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if (args.orca or args.save) and not args.folder:
        parser.error('--orca and --save require --folder')
    if args.orca and args.folder.exists() and any(args.folder.iterdir()):
        parser.error('use a fresh ORCA directory')
    if args.folder:
        data = generate(args.folder, args.orca.resolve() if args.orca else None, args.workers)
        if args.save:
            text = json.dumps(data, separators=(',', ':'), allow_nan=False)
            args.data.write_text(text.replace('],[', '],\n[')+'\n')
    else:
        data = read(args.data)
    for name in args.case or (*CASES, 'implicit', 'explicit'):
        run_case = compare_ion if name in CASES else compare_parameters
        print(json.dumps(run_case(name, data, args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
