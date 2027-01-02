"""Native ORCA and independent xTB point-charge calculations and energy stencils."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks import gfn_cosmo, gfn_ir_orca as ir

electric = ir.electric
BOHR = electric.gf.BOHR
DATA = Path(__file__).with_name('data')/'gfn_point_charges.json'
SITES = ((.41, -1.95, .43, .53), (-.31, 2.22, -1.4, -.76))
STEP = dict(qm=.002, mm=.002, charge=.001, hardness=.001)
INLINE = 'Error: Currently xTB is only available up to Radon and does not support point charges.'
MOIST = 'Error (ORCA/MOIST): external point charges (%pointcharges) are not available with moist'
CONTROL = '$embedding\n input=charges.pc\n gradient=pcgrad\n$end\n'
META = dict(orca=electric.META['program'], xtb=gfn_cosmo.gas.VERSION, step=STEP,
            units=dict(energy='Eh', gradient='Eh/bohr', dipole='e bohr', charge='e',
                       hardness='Eh', step_length='bohr', native='angstrom', external='bohr'))
NATIVE = {name: ir.SERIES[name].system for name in
          ('gfn1', 'gfn2', 'regular', 'hot', 'alpb1', 'alpb2', 'spin', 'metal',
           'sp2', 'joint', 'gost', 'cation', 'anion')}
NATIVE.update(regular1=electric.Series('GFN1', 'water', 'regular'),
              spin1=electric.Series('spGFN1', 'oh', 'gas', 1500),
              cation2=electric.Series('GFN2', 'ammonium', 'gas'),
              anion2=electric.Series('GFN2', 'formate', 'gas'),
              pv=electric.Series('GFN2', 'water', 'pv'))
EXTERNAL = {f'gfn{level}-{name}-{model}'+('-soft' if soft else ''):
            electric.Series(f'GFN{level}', name, model)
            for level in (1, 2) for model in ('gas', 'alpb', 'cosmo')
            for name in (['water', 'formate', 'ammonium', 'oh'] if model == 'gas' else ['water'])
            for soft in ([False, True] if name == 'water' else [False])}
EXTERNAL['gfn2-oh-gas-600'] = electric.Series('GFN2', 'oh', 'gas', 600)
SADDLE = 'xtb/gfn2-oh-gas'
NATIVE1 = ('orca/gfn1', 'orca/alpb1', 'orca/spin1', 'orca/regular1')
SERIES = {**{'orca/'+k: s for k, s in NATIVE.items()},
          **{'xtb/'+k: s for k, s in EXTERNAL.items()}}


def cases():
    for key, s in SERIES.items():
        yield key, 'file'
        if key.startswith('orca/'):
            if s.moist:
                continue
            for mode in ('zero', 'single', 'doeq', 'inline'):
                yield key, mode
        for field in STEP:
            if field == 'hardness' and not key.endswith('-soft'):
                continue
            for k in electric.pv.OFFSETS:
                yield key, f'{field}{k:+d}'


CASES = {f'{key}/{mode}': (key, mode) for key, mode in cases()}


def _system(key, mode):
    geometry = SERIES[key].geometry
    sites = np.array(SITES[:1] if mode == 'single' else SITES)
    sites[:, 1:] /= BOHR
    hard = np.array([.42, .31]) if key.endswith('-soft') else np.full(len(sites), 1000.)
    if mode[:-2] in STEP:
        field = mode[:-2]
        d = int(mode[-2:])*STEP[field]
        if field == 'qm':
            rows = geometry[2].split(';')
            a, x, y, z = rows[1].split()
            rows[1] = f'{a} {float(x)+d*BOHR:.15f} {y} {z}'
            geometry = (*geometry[:2], ';'.join(rows))
        elif field == 'mm':
            sites[0, 1] += d
        elif field == 'charge':
            sites[0, 0] += d
        else:
            hard[0] += d
    return geometry, sites, hard


def _pcfile(sites):
    return str(len(sites))+'\n'+''.join(' '.join(f'{x:.16g}' for x in row)+'\n' for row in sites)


def _decks(key, mode):
    s = SERIES[key]
    geometry, sites, hard = _system(key, mode)
    if key.startswith('xtb/'):
        atoms, xyz = electric.pv._coords(geometry)
        rows = ''.join(f'{x:.16g} {y:.16g} {z:.16g} {a.lower()}\n'
                       for a, (x, y, z) in zip(atoms, xyz))
        args = ['coord', '--gfn', str(s.base.gfn), '--chrg', str(geometry[0]),
                '--uhf', str(geometry[1]-1), '--iterations', '350', '--acc', '0.001',
                '--norestart', '--parallel', '1', '--json']
        if s.temperature != 300:
            args.extend(['--etemp', str(s.temperature)])
        if s.model != 'gas':
            args.extend(['--'+s.model, 'water'])
        args.extend(['--grad', '--input', 'control'])
        return dict(coord='$coord\n'+rows+'$end\n', control=CONTROL,
                    charges=_pcfile(np.column_stack((sites, hard))), args=args)
    inp = replace(s, tight=True).deck('zero')
    inp = inp.replace(s.geometry[2].replace(';', '\n'), geometry[2].replace(';', '\n'))
    sites[:, 1:] *= BOHR
    charges = None
    if mode == 'inline':
        inp = inp[:-2]+''.join('Q '+line+'\n' for line in _pcfile(sites).splitlines()[1:])+'*\n'
    elif mode != 'zero':
        charges = _pcfile(sites)
        inp = inp.replace('%scf', '%pointcharges "charges.pc"\n%scf')
        if mode == 'doeq':
            inp = inp.replace(' EnGrad ', ' EnGrad DoEQ ')
    return dict(input=inp, charges=charges)


DRIVER = {f'driver/gfn{level}/{mode}': (level, mode)
          for level in (1, 2) for mode in ('zero', 'file', 'single', 'doeq')}


def _driver_deck(level, mode):
    inp = electric.external_deck(level, False)
    charges = _decks(f'orca/gfn{level}', mode)['charges']
    if charges is not None:
        inp = inp.replace('* xyz', '%pointcharges "charges.pc"\n* xyz')
        if mode == 'doeq':
            inp = inp.replace(' EnGrad ', ' EnGrad DoEQ ')
    return dict(input=inp, charges=charges)


def _execute(path, key, mode, orca, xtb):
    return _invoke(path, _decks(key, mode), orca, xtb)


def _invoke(path, data, orca, xtb):
    path.mkdir(parents=True)
    if data['charges'] is not None:
        (path/'charges.pc').write_text(data['charges'])
    if 'input' in data:
        try:
            electric.gf._invoke(path, orca, data['input'])
        except subprocess.CalledProcessError as error:
            code = error.returncode
        else:
            code = 0
    else:
        for name in ('control', 'coord'):
            (path/name).write_text(data[name])
        with (path/'run.out').open('w') as out:
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1')
            result = subprocess.run([xtb, *data['args']], cwd=path, stdout=out,
                                    stderr=subprocess.STDOUT, timeout=120, env=env)
            code = result.returncode
    (path/'returncode').write_text(str(code)+'\n')
    return code


def _error(s, mode):
    if mode == 'inline':
        return INLINE
    if s.moist and s.model != 'cosmo':
        return MOIST


def _native(path, key, mode, data, code):
    s = SERIES[key]
    geometry, sites, _ = _system(key, mode)
    if mode == 'inline':
        # Aborts before echoing the native input.
        text = (path/'calc.out').read_text()
        if 'Program Version 7.0.0 ' not in text or (path/'calc.inp').read_text() != data['input']:
            raise ValueError(f'inconsistent inline calculation in {path}')
    else:
        text = electric._input(path, data['input'])
    error = _error(s, mode)
    pc = path/'calc.pcgrad'
    if error:
        if (code != 55 or error not in text or 'ORCA TERMINATED NORMALLY' in text
                or 'FINAL SINGLE POINT ENERGY' in text or pc.exists() or (path/'calc.engrad').exists()):
            raise ValueError(f'unexpected failure at {path}')
        return dict(error=error)
    special = s.model in ('gas', 'alpb')
    if (code or 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or ('Using special xTB SCF mixer' in text) != special
            or ('ALPB gradient' in text) != (s.model == 'alpb')
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(s.base.gfn)+r'-xTB\b', text)):
        raise ValueError(f'inconsistent native SCF at {path}')
    parsed = electric.gf._parse(path, text, s.name, geometry=geometry)
    mu = electric._triplet(text, r'Total Dipole Moment\s*:')
    origin = electric._triplet(text, r'Position of electric origin\s+\.\.\.(?!\s*\()')
    if np.max(abs(origin-np.array(s.origin)/BOHR)) > 6.e-7:
        raise ValueError(f'unexpected origin in {path}')
    n = 0 if mode == 'zero' else len(sites)
    counts = re.findall(r'Reading point charge file\s+\.\.\. ok \((\d+) point charges\)', text)
    hard = re.findall(r'Hardness in XTB for external charges\s+\.\.\. +(\S+)', text)
    if (counts != ([str(n)] if n else []) or list(map(float, hard)) != ([1000.] if n else [])
            or ('Point charge gradient' in text) != bool(n) or pc.exists() != bool(n)):
        raise ValueError(f'unexpected native embedding at {path}')
    if n and int(pc.read_text().splitlines()[0]) != n:
        raise ValueError(f'inconsistent pcgrad in {path}')
    grad = np.loadtxt(pc, skiprows=1, ndmin=2).tolist() if n else []
    return dict(energy=parsed['energy'], gradient=parsed['gradient'], sites=grad,
                charges=[r[0] for r in parsed['populations']], dipole=mu.tolist())


def _external(path, key, mode, data, code):
    s = SERIES[key]
    geometry, sites, _ = _system(key, mode)
    atoms, xyz = electric.pv._coords(geometry)
    text = (path/'run.out').read_text()
    info = json.loads((path/'xtbout.json').read_text())
    energy, = re.findall(r'\|\s+TOTAL ENERGY\s+([-\d.Ee+]+)\s+Eh\s*\|', text)
    energy = float(energy)
    solvent = re.findall(r'Solvation model:\s+(\S+)', text)
    total, = re.findall(r'sum of PC\s+(\S+)', text)
    if (code or (path/'control').read_text() != data['control']
            or (path/'coord').read_text() != data['coord']
            or not info['program call'].endswith(' '+' '.join(data['args']))
            or info['xtb version'] != META['xtb'] or info['method'] != f'GFN{s.base.gfn}-xTB'
            or info['number of unpaired electrons'] != geometry[1]-1
            or abs(info['total energy']-energy) > 5.1e-9
            or solvent != ([] if s.model == 'gas' else [s.model.upper()])
            or not re.search(r'PC potential\s+true\b', text)
            or not np.isclose(float(total), sites[:, 0].sum(), atol=6.e-8, rtol=0.)
            or re.findall(r'# point charges\s+(\d+)', text) != [str(len(sites))]
            or not re.search(rf'electronic temp\.\s+{s.temperature}\.0+\s+K\b', text)
            or not re.search(r'convergence criteria satisfied after\s+\d+ iterations?', text)
            or not re.search(r'(?m)^\s*normal termination of xtb\s*$', text)):
        raise ValueError(f'inconsistent external xTB run at {path}')
    grad = gfn_cosmo._gradient(path/'coord.engrad', xyz, atoms, energy)
    return dict(energy=energy, gradient=grad.tolist(), charges=info['partial charges'],
                occupations=info['fractional occupation'],
                sites=np.loadtxt(path/'pcgrad', ndmin=2).tolist())


def _record(folder, ref, orca, xtb):
    key, mode = CASES[ref]
    path = folder/ref
    if orca is not None:
        _execute(path, key, mode, orca, xtb)
    data = _decks(key, mode)
    pc = path/'charges.pc'
    if (pc.read_text() if pc.exists() else None) != data['charges']:
        raise ValueError(f'wrong point charge input at {path}')
    code = int((path/'returncode').read_text())
    parse = _native if key.startswith('orca/') else _external
    return ref, dict(deck=data, returncode=code, **parse(path, key, mode, data, code))


def _driver_record(folder, ref, orca):
    """The ORCA external driver hands a four-column file to legacy xTB."""
    level, mode = DRIVER[ref]
    deck, path = _driver_deck(level, mode), folder/ref
    if orca is not None:
        _invoke(path, deck, orca, None)
    text = electric._input(path, deck['input'])
    code = int((path/'returncode').read_text())
    command, = re.findall(r'program call\s+: (.+)', text)
    total, = re.findall(r'\|\s+TOTAL ENERGY\s+([-\d.Ee+]+)\s+Eh\s*\|', text)
    final, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)
    n = 0 if mode == 'zero' else 1 if mode == 'single' else 2
    pc, site_grad = path/'charges.pc', path/'calc.pcgrad'
    if (code or 'ORCA TERMINATED NORMALLY' not in text or META['xtb'] not in text
            or 'convergence criteria satisfied after' not in text
            or not re.search(rf'Hamiltonian\s+GFN{level}-xTB\b', text)
            or '--grad' not in command or '--tblite' in command or '--input' not in command
            or '--acc 0.200000' not in command or abs(float(final)-float(total)) > 1.e-10
            or (pc.read_text() if pc.exists() else None) != deck['charges']
            or re.findall(r'# point charges\s+(\d+)', text) != ([str(n)] if n else [])
            or site_grad.exists() != bool(n)
            or (n and int(site_grad.read_text().splitlines()[0]) != n)):
        raise ValueError(f'inconsistent ORCA to xTB driver at {path}')
    atoms, xyz = electric.pv._coords(NATIVE[f'gfn{level}'].geometry)
    grad = gfn_cosmo._gradient(path/'calc.engrad', xyz, atoms, float(final))
    sites = np.loadtxt(site_grad, skiprows=1, ndmin=2).tolist() if n else []
    return ref, dict(deck=deck, energy=float(final), gradient=grad.tolist(), sites=sites,
                     returncode=code)


def _validate(data):
    rows = data['rows']
    if data['meta'] != META or rows.keys() != CASES.keys() or data['driver'].keys() != DRIVER.keys():
        raise ValueError('inconsistent point-charge archive')
    for ref, (level, mode) in DRIVER.items():
        row = data['driver'][ref]
        n = 0 if mode == 'zero' else 1 if mode == 'single' else 2
        if mode == 'doeq':
            for field in ('energy', 'gradient', 'sites'):
                if row[field] != data['driver'][ref.replace('/doeq', '/file')][field]:
                    raise ValueError(f'unexpected external DoEQ contribution at {ref}')
        if (row['deck'] != _driver_deck(level, mode) or row['returncode']
                or np.shape(row['gradient']) != (3, 3)
                or np.shape(row['sites']) != ((n, 3) if n else (0,))
                or not np.isfinite(np.r_[row['energy'], np.ravel(row['gradient']),
                                         np.ravel(row['sites'])]).all()):
            raise ValueError(f'inconsistent ORCA driver data at {ref}')
    for ref, (key, mode) in CASES.items():
        row, s = rows[ref], SERIES[key]
        if row['deck'] != _decks(key, mode):
            raise ValueError(f'inconsistent embedding deck at {ref}')
        error = _error(s, mode)
        if error:
            if row != dict(deck=row['deck'], returncode=55, error=error):
                raise ValueError(f'inconsistent recorded failure at {ref}')
            continue
        n = len(electric.pv._coords(s.geometry)[0])
        m = 0 if mode == 'zero' else len(_system(key, mode)[1])
        if (row['returncode'] != 0 or 'error' in row or np.shape(row['gradient']) != (n, 3)
                or np.shape(row['charges']) != (n,) or abs(sum(row['charges'])-s.geometry[0]) > 1.e-5
                or np.shape(row['sites']) != ((m, 3) if m else (0,))
                or np.shape(row.get('dipole', [])) != ((3,) if key.startswith('orca/') else (0,))
                or not np.isfinite(np.r_[row['energy'], row['charges'], np.ravel(row['gradient']),
                                         np.ravel(row['sites']), row.get('dipole', [])]).all()):
            raise ValueError(f'inconsistent numerical data at {ref}')
        if key.startswith('xtb/'):
            occ = np.array(row['occupations'])
            if (occ.ndim != 1 or not len(occ) or not np.isfinite(occ).all()
                    or occ.min() < 0 or occ.max() > 2
                    or abs(occ.sum()-round(occ.sum())) > 1.e-6):
                raise ValueError(f'inconsistent xTB occupations at {ref}')
        if mode == 'doeq':
            for field in ('energy', 'gradient', 'sites', 'dipole', 'charges'):
                if np.max(abs(np.array(row[field])-rows[key+'/file'][field])) > 1.e-9:
                    raise ValueError(f'unexpected DoEQ contribution at {ref}')
    return data


def generate(folder, orca=None, xtb=None, workers=1):
    if (orca is None) != (xtb is None):
        raise ValueError('specify both executables or neither')
    if orca is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if next(folder.iterdir(), None) is not None:
            raise ValueError('use an empty directory for new calculations')
    with ThreadPoolExecutor(workers) as pool:
        rows = dict(pool.map(lambda ref: _record(folder, ref, orca, xtb), CASES))
        driver = dict(pool.map(lambda ref: _driver_record(folder, ref, orca), DRIVER))
    return _validate(dict(meta=META, rows=rows, driver=driver))


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def write(path, data):
    text = json.dumps(data, allow_nan=False, separators=(',', ':'))
    path.write_text(text.replace('},"', '},\n"')+'\n')


def stencil(data, key, field, output='energy', *, second=False):
    """Fourth-order native or external derivatives without a fitted reference."""
    rows = data['rows']
    center = np.array(rows[key+'/file'][output])
    a, b, c, d = (np.array(rows[key+f'/{field}{k:+d}'][output])-center
                  for k in electric.pv.OFFSETS)
    if second:
        return (-a+16*b+16*c-d)/(12*STEP[field]**2)
    return (a-8*b+8*c-d)/(12*STEP[field])


def solve(key, device='cpu', mode='file', **options):
    from electrolites.gfn import GFN, PointCharges
    s = SERIES[key]
    geometry, sites, hard = _system(key, mode)
    pc = None if mode == 'zero' else PointCharges(sites[:, 1:], sites[:, 0], hard)
    kw = (s.base.settings() if s.model != 'cosmo'
          else dict(model='xtb-cosmo', solvent='water'))
    kw.update(device=device, point_charges=pc, conv_tol=1.e-12,
              field_origin=np.array(s.origin)/BOHR)
    kw.update(options)
    return GFN(electric.pv.molecule(geometry), s.base.gfn, **kw).run()


def native_discrepancy(key, data, device='cpu'):
    """Check the GFN1 file gradients against fixed, zero-site shell charges.

    Reconstruct the shells and radial gradients in NumPy with no calls
    to the production embedding or its derivative kernels.
    """
    if key not in NATIVE1:
        raise ValueError('expected native GFN1, ALPB1, regular1 or spGFN1')
    zero = solve(key, device, mode='zero')
    basis, table = zero.basis, zero.params['element']
    density = zero.make_rdm1(spin_resolved=False)
    electrons = np.einsum('ij,ji->i', density, zero.get_ovlp())
    q = basis.refs-np.bincount(basis.shell, weights=electrons)
    eta = np.array([table[basis.symbols[a]]['gam']*table[basis.symbols[a]]['lgam'][j]
                    for a, j in zip(basis.atom, basis.slot)])
    rows = data['rows']
    base = rows[key+'/zero']
    peak = np.zeros(3)
    modes = ['file', 'single', 'doeq']+[f'{field}{k:+d}' for field in ('mm', 'charge')
                                      for k in electric.pv.OFFSETS]
    for mode in modes:
        ref = rows[key+'/'+mode]
        _, sites, hard = _system(key, mode)
        dr = zero.xyz[basis.atom, None]-sites[:, 1:]
        radius = .5*(1/eta[:, None]+1/hard)
        gamma = (np.sum(dr*dr, axis=-1)+radius**2)**(-.5)
        radial = (q[:, None]*sites[:, 0]*gamma**3)[..., None]*dr
        delta = np.zeros_like(zero.xyz)
        np.add.at(delta, basis.atom, -radial.sum(1))
        peak = np.maximum(peak, [abs(ref['energy']-base['energy']),
                                np.max(abs(ref['gradient']-delta-base['gradient'])),
                                np.max(abs(ref['sites']-radial.sum(0)))])
    return dict(energy_change=peak[0], qm_radial=peak[1], mm_radial=peak[2],
                energy_slope=stencil(data, key, 'mm'), pcgrad=rows[key+'/file']['sites'][0][0])


def compare(key, data, device='cpu'):
    """Compare against the explicit gradients and independent slopes."""
    row = data['rows'][key+'/file']
    if row.get('error'):
        return dict(name=key, error=row['error'])
    mf = solve(key, device, resolve_degeneracy=key != SADDLE)
    prop = mf.point_charge_properties()
    fields = ['mm', 'charge']+(['hardness'] if key.endswith('-soft') else [])
    dirs = np.zeros((len(fields), len(prop.gradient), 5))
    for i, col in enumerate([0, 3, 4][:len(fields)]):
        dirs[i, 0, col] = 1.
    grad = mf.gradient()
    result = dict(name=key, device=device, energy=mf.e_tot-row['energy'],
                  qm=np.max(abs(grad-row['gradient'])), mm=np.max(abs(prop.gradient-row['sites'])),
                  charges=np.max(abs(mf.charges-row['charges'])),
                  qm_slope=grad[1, 0]-stencil(data, key, 'qm'),
                  translation=np.max(abs(grad.sum(0)+prop.gradient.sum(0))))
    if 'occupations' in row:
        result['occupations'] = np.max(abs(mf.mo_occ-row['occupations']))
    if key == SADDLE:
        result.update(response='unstable equal occupations',
                      mm_slope=prop.gradient[0, 0]-stencil(data, key, 'mm'),
                      charge_slope=prop.potential[0]-stencil(data, key, 'charge'))
        return result
    tangent = mf.point_charge_response(coords=dirs[:, :, :3], charges=dirs[:, :, 3],
                                        hardness=dirs[:, :, 4])
    result.update(residual=tangent.residuals.max(), curvature=tangent.lowest_curvature)
    if key in NATIVE1:
        result['reference'] = 'ORCA GFN1 discrepancy'
        result['legacy'] = native_discrepancy(key, data, device)
    if 'dipole' in row:
        result['dipole'] = np.max(abs(mf.dipole()-row['dipole']))
    for i, field in enumerate(fields):
        out = dict(slope=tangent.d_energy[i]-stencil(data, key, field),
                   second=tangent.hessian[i, i]-stencil(data, key, field, second=True),
                   qm=np.max(abs(tangent.d_gradient[i]-stencil(data, key, field, 'gradient'))),
                   mm=np.max(abs(tangent.d_point_charge_gradient[i]-stencil(data, key, field, 'sites'))))
        if 'dipole' in row:
            out['dipole'] = np.max(abs(tangent.d_dipole[i]-stencil(data, key, field, 'dipole')))
        result[field+'_response'] = out
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--xtb', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.folder is None:
        if args.orca or args.xtb or args.write:
            parser.error('use --folder for execution and extraction')
        data = read()
        for key in SERIES:
            print(json.dumps(compare(key, data, args.device)))
    else:
        data = generate(args.folder, args.orca.resolve() if args.orca else None,
                        args.xtb.resolve() if args.xtb else None, args.workers)
        if args.write:
            write(args.write, data)
        elif data != read():
            raise ValueError('point charge results differ from stored controls')
        print(f"checked {len(data['rows'])+len(data['driver'])} calculations")


if __name__ == '__main__':
    main()
