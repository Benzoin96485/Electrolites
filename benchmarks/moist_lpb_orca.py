"""LPB screening response and ORCA 7 salt and zero-concentration controls.

Run with --folder DIR --orca /path/to/orca to generate raw files in a
fresh directory. Omit --orca to reparse, or omit both to replay the archive.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.dft import gen_grid

from benchmarks import _moist_surface as surface
from benchmarks import isodensity_orca as iso
from electrolites import moist
from electrolites._population import host
from electrolites.moist_radii import RadiiSet

DATA = Path(__file__).with_name('data')/'moist_lpb_orca7.json'
# The native deck takes reciprocal angstrom even with coordinates in bohr.
GEOMETRY = dict(cation=('H 0 0 0\nHe .1 .02 2.45', 1),
                anion=('F 0 0 0', -1),
                neutral=('O 0 0 .15\nH 0 1.43 -.92\nH .14 -1.4 -.89', 0))
MEDIUM = dict(cation=(78.355, .15, 298.15, .12743235277873247),
              anion=(40., .5, 309., .3198604936158615),
              neutral=(8., .05, 325., .22053786429210684))
UNITS = dict(energy='Eh', gradient='Eh/bohr', coordinates='bohr', kappa='bohr^-1',
             input_kappa='angstrom^-1', ionic_strength='mol/L', temperature='K',
             surface='atomic units')
STEPS = dict(eps=.01, kappa=.001, ionic_strength=.01, temperature=2.,
             sqrt_ionic_strength=.003)
OFFSETS = (-2, -1, 1, 2)
FORWARD = (0, 1, 2, 3, 4)
CONTROLS = dict(default='Ionic_Strength .15', rounded='Kappa .127', override='Kappa .2',
                both='Ionic_Strength .15 Kappa .2', reverse='Kappa .2 Ionic_Strength .15',
                ignored='Kappa .2 Temperature 400', zero='Kappa 0 Ionic_Strength .15')
GLOBAL = {
    'solvent': ' %solvent Ionic_Strength .15 Temperature 298.15 end',
    'over-salt': ' %solvent Ionic_Strength .05 Temperature 298.15 end\n %lpb Ionic_Strength .15 end',
    'over-temp': ' %solvent Ionic_Strength .15 Temperature 310 end\n %lpb Temperature 298.15 end',
    'over-both': ' %lpb Ionic_Strength .15 Temperature 298.15 end\n'
                 ' %solvent Ionic_Strength .05 Temperature 310 end',
    'over-kappa': ' %solvent Ionic_Strength .15 Temperature 308 end\n %lpb Kappa .2 end',
}
GRIDS = {f'{case}/{n}/{mode}': n for case in MEDIUM for n in (50, 170, 302, 590)
         for mode in ('kappa0', 'ief')}
MISSING = 'LPB needs the ionic strength'
INVALID = 'LPB needs IONIC_STRENGTH >= 0 and TEMPERATURE > 0'
REJECTED = dict(missing=('', MISSING), temperature=('Temperature 300', MISSING),
                negative=('Ionic_Strength -.001', INVALID),
                cold=('Ionic_Strength .15 Temperature 0', INVALID),
                invalid=('Kappa -.005', 'KAPPA in the LPB subblock of %moist must not be negative'),
                conflict=('Kappa .2 Ionic_Strength -.1',
                          'IONIC_STRENGTH in the LPB subblock of %moist must not be negative'),
                frozen=('Kappa 0 Temperature 0',
                        'TEMPERATURE in the LPB subblock of %moist must be positive'))


def scans():
    for case, (eps, strength, temp, kappa) in MEDIUM.items():
        salt = dict(eps=eps, ionic_strength=strength, temperature=temp)
        direct = dict(eps=eps, kappa=kappa)
        for mode, params in [('salt', salt), ('direct', direct)]:
            prefix = case+'/'+mode
            yield prefix, params
            for key, val in params.items():
                step = STEPS[key]*(val if key in ('eps', 'ionic_strength') else 1.)
                for k in OFFSETS:
                    yield f'{prefix}/{key}{k:+d}', {**params, key: val+k*step}
        yield case+'/ief', dict(eps=eps)
        for k in FORWARD:
            yield f'{case}/kappa{k}', dict(eps=eps, kappa=k*STEPS['kappa'])
            yield f'{case}/sqrt{k}', dict(eps=eps, temperature=temp,
                                        ionic_strength=(k*STEPS['sqrt_ionic_strength'])**2)


SCANS = dict(scans())
CENTERS = tuple(f'{case}/{mode}' for case in MEDIUM
                for mode in ('salt', 'direct', 'sqrt0', 'kappa0', 'ief'))


def settings(name):
    if name in GRIDS:
        case, _, mode = name.split('/')
        return SCANS[case+'/'+mode]
    if name in SCANS:
        return SCANS[name]
    return dict(eps=MEDIUM['cation'][0])


def deck(name):
    if name in GLOBAL:
        return deck('default').replace(' %lpb Ionic_Strength .15 end', GLOBAL[name])
    case = name.partition('/')[0]
    xyz, charge = GEOMETRY.get(case, GEOMETRY['cation'])
    values = settings(name)
    if name in CONTROLS:
        params = CONTROLS[name]
    elif name in REJECTED:
        params = REJECTED[name][0]
    else:
        params = ' '.join(f'{key} {x:.15g}' for key, x in values.items() if key != 'eps')
    method = 'IEFPCM' if name.endswith('/ief') else 'LPB'
    inp = f'! HF Bohrs def2-SVP VeryTightSCF NoSOSCF EnGrad NoAutoStart {method}(water) SVDW-DROP\n'
    inp += f"%maxcore 1300\n%moist\n Epsilon {values['eps']:.15g}\n Num_Leb {GRIDS.get(name, 110)}\n"
    inp += ' %drop WLeb_Prune 0 end\n %pcm Solver dense end\n'
    if params:
        inp += f' %lpb {params} end\n'
    return (inp+'end\n%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG 1e-9 '
            'TolX 1e-9 TolErr 1e-10 MaxIter 250 TolRMSP 1e-10 TolMaxP 1e-9 DirectResetFreq 1 end\n'
            f'* xyz {charge} 1\n{xyz}\n*\n')


def folder_for(folder, key):
    return folder/(key+'/center' if key.endswith(('/salt', '/direct')) else key)


def _measure(folder, name, exe):
    path = folder_for(folder, name)
    inp = deck(name)
    if name in REJECTED:
        if exe:
            try:
                iso.run(exe, path, inp)
            except subprocess.CalledProcessError:
                pass
        out = (path/'case.out').read_text()
        msg = REJECTED[name][1]
        if (inp != (path/'case.inp').read_text() or 'Program Version 7.0.0' not in out
                or 'Error (ORCA/MOIST): '+msg not in out or 'ORCA TERMINATED NORMALLY' in out):
            raise ValueError(f'unexpected rejection at {path}')
        return name, dict(input=inp, message=msg)
    out = iso._prepare(path, inp, exe)
    method = 'IEF-PCM' if name.endswith('/ief') else 'LPB'
    echo = re.findall(r'^\| *\d+> (.*)$', out, re.M)
    eps = settings(name)['eps']
    points = GRIDS.get(name, 110)
    if (echo[:-1] != inp.splitlines() or 'v1.2.1-alpha (ba52c8c)' not in out
            or f'Components used: SVDW-DROP CAVITY, {method}' not in out
            or not re.search(r'ESP integrals +\.\.\. +point\s*$', out, re.M)
            or not re.search(rf'Number of Leb\. points +\.\.\. +{points}\b', out)
            or not re.search(r'Solver +\.\.\. +1 Dense', out)
            or not re.search(r'Main tolerance +\.\.\. +1.00E-13', out)
            or not re.search(r'Epsilon +\.\.\. +'+re.escape(f'{eps:.6f}'), out)):
        raise ValueError(f'unexpected native model at {path}')
    raw = [x for x in (path/'case.engrad').read_text().splitlines()
           if x.strip() and not x.lstrip().startswith('#')]
    energy = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-\d.]+)', out)[-1])
    xyz, _ = GEOMETRY.get(name.partition('/')[0], GEOMETRY['cation'])
    coords = [[{'H': 1, 'He': 2, 'O': 8, 'F': 9}[line[0]], *map(float, line[1:])]
              for line in (s.split() for s in xyz.splitlines())]
    n = len(coords)
    if (len(raw) != 2+4*n or int(raw[0]) != n or abs(energy-float(raw[1])) > 1.e-9
            or not np.array_equal(np.array([x.split() for x in raw[2+3*n:]], float), coords)):
        raise ValueError(f'inconsistent EnGrad at {path}')
    row = dict(input=inp, energy=energy, gradient=list(map(float, raw[2:2+3*n])))
    if method == 'LPB':
        row['kappa'] = float(re.search(r'Kappa +\.\.\. +([-\d.]+) +bohr\^-1', out)[1])
    if name in CENTERS:
        suffix = method.lower().replace('-', '')
        header = (path/f'case.{suffix}').read_text().splitlines()
        if ('MOIST radii (GAUSS)' not in header[3] or f'{method} energy' not in header[14]
                or abs(float(header[7].split()[0])-eps) > 1.e-8):
            raise ValueError(f'unexpected {method} surface at {path}')
        size = int(header[1].split()[0])
        row.update(points=size, surface={suffix: surface._surface(path, suffix, size)})
    return name, row


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        jobs = dict(pool.map(lambda name: _measure(folder, name, exe),
                             (*SCANS, *GRIDS, *CONTROLS, *GLOBAL, *REJECTED)))
    return dict(program='ORCA 7.0.0', moist='1.2.1-alpha (ba52c8c)', units=UNITS,
                steps=STEPS, offsets=list(OFFSETS), forward=list(FORWARD), jobs=jobs)


def _kappa(name):
    args = settings(name)
    if name in GLOBAL:
        return _kappa('override' if name == 'over-kappa' else 'default')
    if name in CONTROLS:
        value = dict(default=MEDIUM['cation'][3], rounded=.127, zero=0.).get(name, .2)
        return value*nist.BOHR
    if 'kappa' in args:
        return args['kappa']*nist.BOHR
    eps, strength, temperature, value = MEDIUM[name.partition('/')[0]]
    factor = args['ionic_strength']/strength*eps/args['eps']*temperature/args['temperature']
    return value*nist.BOHR*np.sqrt(factor)


def _validate(data):
    jobs = data['jobs']
    if (data['program'] != 'ORCA 7.0.0' or data['moist'] != '1.2.1-alpha (ba52c8c)'
            or data['units'] != UNITS or data['steps'] != STEPS
            or data['offsets'] != list(OFFSETS) or data['forward'] != list(FORWARD)
            or set(jobs) != set(SCANS) | set(GRIDS) | set(CONTROLS) | set(GLOBAL) | set(REJECTED)):
        raise ValueError('inconsistent LPB data')
    for name, row in jobs.items():
        if row['input'] != deck(name):
            raise ValueError(f'changed LPB input for {name}')
        if name in REJECTED:
            if row != dict(input=deck(name), message=REJECTED[name][1]):
                raise ValueError(f'inconsistent LPB rejection for {name}')
            continue
        n = len(GEOMETRY.get(name.partition('/')[0], GEOMETRY['cation'])[0].splitlines())
        if (np.shape(row['gradient']) != (3*n,)
                or not np.isfinite([row['energy'], *row['gradient']]).all()):
            raise ValueError(f'invalid native EnGrad at {name}')
        if name.endswith('/ief'):
            if 'kappa' in row:
                raise ValueError('IEF-PCM has no screening parameter')
        elif not abs(row['kappa']-_kappa(name)) < 5.02e-7:
            raise ValueError(f'inconsistent screening length at {name}')
        if name in CENTERS:
            suffix = 'iefpcm' if name.endswith('/ief') else 'lpb'
            if set(row['surface']) != {suffix}:
                raise ValueError(f'inconsistent model at {name}')
            table = np.asarray(row['surface'][suffix])
            if (table.shape != (row['points'], 10) or row['points'] < 1
                    or not np.isfinite(table).all() or np.any(table[:, 3] < 0.)
                    or not np.isin(table[:, 8], np.arange(n)).all()):
                raise ValueError(f'invalid surface at {name}')
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def derivatives(jobs, name):
    """Fourth-order stencils on native self-consistent energies only."""
    case, mode = name.split('/')
    if mode == 'ief':
        return {}
    out = {}
    if mode in ('salt', 'direct'):
        for key, val in SCANS[name].items():
            step = STEPS[key]*(val if key in ('eps', 'ionic_strength') else 1.)
            if key == 'kappa':
                step *= nist.BOHR
            mm, m, p, pp = [jobs[f'{name}/{key}{k:+d}']['energy'] for k in OFFSETS]
            out[key] = (8.*(p-m)-pp+mm)/(12.*step)
    else:
        key = 'kappa' if mode == 'kappa0' else 'sqrt_ionic_strength'
        step = STEPS[key]*(nist.BOHR if key == 'kappa' else 1.)
        e = [jobs[f'{case}/{mode[:-1]}{k}']['energy'] for k in FORWARD]
        out[key] = np.dot([-25., 48., -36., 16., -3.], e)/(12.*step)
    return out


def reference(name, gpu=False):
    xyz, charge = GEOMETRY[name.partition('/')[0]]
    mol = gto.M(atom=xyz, unit='bohr', charge=charge, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    options = settings(name).copy()
    if 'kappa' in options:
        options['kappa'] *= nist.BOHR
    method = 'IEF-PCM' if name.endswith('/ief') else 'LPB'
    points = GRIDS.get(name, 110)
    order = next(k for k, n in gen_grid.LEBEDEV_ORDER.items() if n == points)
    wet = moist.attach(mf, method, **options, point_potential=True, lebedev_order=order,
                       scheme='ORCA7', wleb_prune=0, drop_tolerance=1.e-13,
                       radii_table=RadiiSet())
    wet.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=250)
    if not wet.converged:
        raise RuntimeError(f'SCF did not converge for {name}')
    return wet


def compare(name, data, gpu=False):
    from electrolites import moist_lpb
    wet = reference(name, gpu)
    row = data['jobs'][name]
    g = host(wet.nuc_grad_method().kernel()).ravel()
    result = dict(name=name, gpu=gpu, energy=float(wet.e_tot)-row['energy'],
                  gradient=float(abs(g-row['gradient']).max()))
    if name in GRIDS:
        return result
    result.update(surface.point_errors(wet, row))
    if not name.endswith('/ief'):
        values = moist_lpb.parameter_derivatives(wet)
        native = derivatives(data['jobs'], name)
        result.update(parameters=values, kappa=wet.with_solvent.kappa,
                      errors={k: values[k]-v for k, v in native.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--case', nargs='+', choices=(*CENTERS, *GRIDS))
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if (args.orca or args.save) and not args.folder:
        parser.error('--orca and --save require --folder')
    if args.orca and args.folder.exists() and any(args.folder.iterdir()):
        parser.error('use a fresh ORCA directory')
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        data = _validate(generate(args.folder, exe, args.workers))
        if args.save:
            text = json.dumps(data, separators=(',', ':'), allow_nan=False)
            args.data.write_text(text.replace('],[', '],\n[')+'\n')
    else:
        data = read(args.data)
    for name in args.case or (*CENTERS, *GRIDS):
        print(json.dumps(compare(name, data, args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
