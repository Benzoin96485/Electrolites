"""Native ORCA 7 GFN Raman spectra and independent field-dipole controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_ir_orca as ir
from benchmarks.vibrations import _CART, hessian_data

qf, electric = ir.qf, ir.electric
DATA = Path(__file__).with_name('data')/'gfn_raman_orca7.json'
WIDE = ('gfn2', 'regular', 'hot', 'alpb2', 'anion', 'metal')
DX = dict(reference=.0005, wide=.002)
STEPS = {name: (.0001 if name == 'metal' else .0005
                if name in ('sp1', 'sp2', 'spin') else .001) for name in ir.SERIES}
STENCIL = [f'{j:+d}{axis}{i:+d}' for j in (-1, 1) for axis in 'XYZ' for i in qf.OFFSETS]
CASES = {f'reference/{name}/{step}': (name, 'reference', step)
         for name in ir.SERIES for step in ['raman', 'polar', *STENCIL]}
CASES.update({f'wide/{name}/{step}': (name, 'wide', step)
              for name in WIDE for step in STENCIL})
# Recompute the eighteen polarizabilities behind each successful
# NumFreq stencil with one independent native single point per geometry.
EXPLICIT = dict(displaced=('gfn1', 'gfn2', 'regular', 'hot', 'alpb1', 'alpb2', 'metal'),
                tight=('regular', 'hot', 'metal'))
CASES.update({f'{group}/{name}/{i}{k:+d}': (name, group, f'{i}{k:+d}')
              for group, names in EXPLICIT.items() for name in names
              for i in range(3*len(electric.pv._coords(ir.SERIES[name].system.geometry)[0]))
              for k in (-1, 1)})
PROPINT = 'ORCA finished by error termination in PROPINT'
META = dict(program=qf.META['program'], moist=qf.META['moist'], origin=list(qf.ORIGIN),
            geometry_step=DX, field_steps=STEPS, wide_field_factor=2,
            polarizability_step=ir.STEPS['fine'],
            columns=['frequency', 'activity', 'depolarization', *qf.COMPONENTS[3:]],
            units=dict(energy='Eh', polarizability='bohr^3', derivative='bohr^2',
                       dipole='e bohr', frequency='cm^-1', activity='angstrom^4/amu',
                       origin='angstrom', geometry_step='bohr', field_steps='au'))


def direction(n):
    """A normalized non-translational Cartesian direction, fixed for all jobs."""
    u = np.sin(np.arange(1, 3*n+1)*1.7).reshape(n, 3)
    u -= u.mean(axis=0)
    return u/np.linalg.norm(u)


def _field(name, group):
    step = STEPS[name]*(2 if group == 'wide' else 1)
    return qf.Series(ir.SERIES[name].base, h=step, tight=True)


def _geometry(name, group, step):
    atoms, xyz = electric.pv._coords(ir.SERIES[name].system.geometry)
    if group in EXPLICIT:
        xyz.flat[int(step[:-2])] += int(step[-2:])*ir.STEPS['fine']
    else:
        xyz += int(step[:2])*DX[group]*direction(len(atoms))
    return atoms, xyz


def deck(name, group, step):
    s = ir.SERIES[name]
    if step == 'raman':
        return s.deck('fine').replace(' NumFreq ', ' NumFreq Raman ')
    if step == 'polar':
        return s.deck('fine').replace('Dipole true ', 'Dipole true Polar 1 ')
    if group in EXPLICIT:
        inp = qf.Series(s.base, tight=True).deck('zero').split('* xyz')[0]
        inp = inp.replace('Quadrupole true ', 'Polar 1 ')
    else:
        inp = _field(name, group).deck(step[2:]).split('* xyz')[0]
    if group in ('wide', 'tight'):
        inp = inp.replace('TolMaxP 1e-10 TolRMSP 1e-11',
                          'TolMaxP 1e-11 TolRMSP 1e-12 TolG 1e-11 TolX 1e-11 TolErr 1e-10')
    charge, mult, _ = s.system.geometry
    atoms, xyz = _geometry(name, group, step)
    body = '\n'.join(f'{a} {x:.14f} {y:.14f} {z:.14f}'
                     for a, (x, y, z) in zip(atoms, xyz*electric.gf.BOHR))
    return inp+f'* xyz {charge} {mult}\n'+body+'\n*\n'


def _failure(name, step):
    case = ir.SERIES[name].system
    if step not in ('raman', 'polar'):
        return None
    if case.moist:
        return electric.BLOCKED, 55
    if step == 'raman':
        return PROPINT, 11
    if case.base.spin:
        return electric.FAILED, 0
    return None


def _response(path, raw):
    residual = re.findall(r'\|\|err\|\|_max\s*=\s*(\S+).*?(\d+)/\s*(\d+) done', raw)
    if not residual or residual[-1][1:] != ('3', '3') or 'CP-SCF equations solved' not in raw:
        raise ValueError(f'incomplete native CP-SCF solution in {path}')
    text = raw.split('The raw Cartesian tensor (atomic units):\n')[1]
    printed = np.array([line.split() for line in text.splitlines()[:3]], float)
    prop = (path/'calc.property.txt').read_text()
    lines = prop.split('&rawCartesian ')[1].splitlines()[3:6]
    alpha = np.array([line.split()[1:] for line in lines], float)
    if (prop.count('&rawCartesian ') != 1 or alpha.shape != (3, 3)
            or [line.split()[0] for line in lines] != ['0', '1', '2']
            or not np.allclose(printed, alpha, atol=6.e-10, rtol=0.)):
        raise ValueError(f'inconsistent polarizability in {path}')
    return dict(alpha=alpha.tolist(), residual=float(residual[-1][0]))


def _polar(path, raw, inp, name, ref):
    """Verify that the common Cartesian Hessian and masses match the IR job."""
    atoms, xyz = electric.pv._coords(ir.SERIES[name].system.geometry)
    n = 3*len(atoms)
    points = re.findall(r'Calculating gradient on displaced geometry\s+(\d+)', raw)
    increment = re.findall(r'Numerical increment\s+\.\.\.\s+(\S+) bohr', raw)
    origin = electric._triplet(raw, r'Position of electric origin\s+\.\.\.(?!\s*\()')
    if (list(map(int, points)) != list(range(1, 2*n+1))
            or not re.search(r'Polarizability calculation\s+\.\.\. 1', raw)
            or not re.search(r'Central differences\s+\.\.\. used', raw)
            or not re.search(r'Translation invariance\s+\.\.\. not used', raw)
            or list(map(float, increment)) != [ir.STEPS['fine']]
            or abs(origin-np.array(qf.ORIGIN)/electric.gf.BOHR).max() > 6.e-7):
        raise ValueError(f'invalid native frequency or CP-SCF calculation at {name}')
    source = (path/'calc.hess').read_text()

    def rows(section):
        lines = source.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()
        if int(lines[0]) != (len(atoms) if section == 'atoms' else n):
            raise ValueError(f'invalid {section} length at {name}')
        return lines[1:]

    data = hessian_data(path, inp, rows)
    if (data['atoms'] != atoms or np.max(abs(xyz-data['bohr'])) > 1.e-9
            or data['mass'] != ref['mass'] or data['frequency'] != ref['frequency']
            or not np.allclose(np.concatenate(data['hessian_upper']),
                               np.concatenate(ref['hessian']), rtol=0., atol=1.e-10)):
        raise ValueError(f'mismatched native Hessian at {name}')

    def table(section, width):
        values = np.array([line.split() for line in rows(section)], float)
        if values.shape != (n, width) or not np.isfinite(values).all():
            raise ValueError(f'invalid {section} at {name}')
        return values

    apt = table('dipole_derivatives', 3)
    da = table('polarizability_derivatives', 6)
    mode = table('raman_spectrum', 9)
    active = np.flatnonzero(np.array(ref['frequency']) > 0.)
    lines = raw.split('\nRAMAN SPECTRUM')[1].split('The first frequency')[0]
    lines = [line.split() for line in lines.splitlines() if re.match(r'^\s*\d+:', line)]
    spec = np.array([line[1:] for line in lines], float)
    if (not np.allclose(apt, ref['dipole_derivative'], rtol=0., atol=1.e-9)
            or [line[0] for line in lines] != [f'{i}:' for i in active]
            or spec.shape != (len(active), 9)
            or not np.allclose(spec, mode[active], atol=5.1e-5, rtol=0.)
            or np.any(mode[np.array(ref['frequency']) <= 0., 1:])):
        raise ValueError(f'inconsistent spectrum at {name}')
    return dict(_response(path, raw), derivative=da.tolist(), spectrum=spec.tolist(),
                displacements=len(points))


def _record(folder, key, exe, references):
    name, group, step = CASES[key]
    path, inp = folder/key, deck(name, group, step)
    if exe is not None:
        electric._execute(path, exe, inp)
    code = int((path/'returncode').read_text())
    text = electric._input(path, inp)
    failed = _failure(name, step)
    if failed:
        message, status = failed
        if (code != status or message not in text or 'ORCA TERMINATED NORMALLY' in text
                or 'RAMAN SPECTRUM' in text or 'Calculating gradient on displaced geometry' in text
                or message == PROPINT and 'Exact two electron derivative integrals' not in text
                or message == electric.FAILED and 'ERROR: CopyBlock failed' not in text):
            raise ValueError(f'unexpected response failure at {key} (status {code})')
        return key, dict(input=inp, error=message, returncode=code)
    case = ir.SERIES[name].system
    special = case.model in ('gas', 'alpb')
    if (code or 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or ('Using special xTB SCF mixer' in text) != special
            or ('Setting regular ORCA SCF and ShellPairData' in text) != case.moist
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(case.base.gfn)+r'-xTB\b', text)):
        raise ValueError(f'bad native SCF at {key} (status {code})')
    if case.moist:
        label = {'iefpcm': 'IEF-PCM', 'joint': 'SLIC + PV + GOSTSHYP'}.get(
            case.model, case.model.upper())
        if 'Components used: SVDW-DROP CAVITY, '+label not in text or META['moist'] not in text:
            raise ValueError(f'unexpected MOIST model at {key}')
    if step == 'polar':
        row = _polar(path, text, inp, name, references[name+'/fine'])
    elif group in EXPLICIT:
        qf._fields(key, text, _field(name, group), 'zero')
        prop = (path/'calc.property.txt').read_text()
        nuclear = qf._array(prop, 'dipoleNucContrib', 3)
        row = dict(_response(path, text), nuclear=nuclear.tolist())
    else:
        qf._fields(key, text, _field(name, group), step[2:])
        moments = qf._properties(path, text)
        row = dict(energy=moments['energy'], dipole=moments['moments'][:3],
                   nuclear=moments['nuclear'][:3])
    return key, dict(input=inp, **row)


def _validate(data):
    refs = ir.read()['rows']
    if data['meta'] != META or data['rows'].keys() != CASES.keys():
        raise ValueError('inconsistent GFN Raman archive')
    cores = {'O': 6, 'H': 1, 'Fe': 8, 'Cl': 7, 'C': 4, 'N': 5}
    for key, (name, group, step) in CASES.items():
        row = data['rows'][key]
        inp = deck(name, group, step)
        if row['input'] != inp:
            raise ValueError(f'inconsistent Raman deck at {key}')
        failed = _failure(name, step)
        if failed:
            if row != dict(input=inp, error=failed[0], returncode=failed[1]):
                raise ValueError(f'inconsistent native failure at {key}')
            continue
        if step == 'polar' or group in EXPLICIT:
            alpha = np.array(row['alpha'])
            if (not 0. <= row['residual'] < 1.e-10 or alpha.shape != (3, 3)
                    or not np.isfinite(alpha).all()
                    or not np.allclose(alpha, alpha.T, atol=1.e-9, rtol=0.)):
                raise ValueError(f'invalid native polarizability at {key}')
        if step == 'polar':
            freq = np.array(refs[name+'/fine']['frequency'])
            pos = freq[freq > 0.]
            da, spec = np.array(row['derivative']), np.array(row['spectrum'])
            if (row['displacements'] != 2*len(freq)
                    or da.shape != (len(freq), 6) or spec.shape != (len(pos), 9)
                    or not np.isfinite(np.r_[da.ravel(), spec.ravel()]).all()
                    or not np.allclose(pos, spec[:, 0], atol=.006, rtol=0.)
                    or min(spec[:, 1]) < 0. or min(spec[:, 2]) < 0. or max(spec[:, 2]) > .75):
                raise ValueError(f'invalid Raman response at {key}')
        else:
            atoms, xyz = _geometry(name, group, step)
            nuclear = np.array([cores[a] for a in atoms])@(xyz-np.array(qf.ORIGIN)/electric.gf.BOHR)
            if (np.shape(row['nuclear']) != (3,) or not np.isfinite(row['nuclear']).all()
                    or np.max(abs(row['nuclear']-nuclear)) > 2.e-6):
                raise ValueError(f'invalid displaced nuclear dipole at {key}')
            if group not in EXPLICIT and (np.shape(row['dipole']) != (3,)
                    or not np.isfinite(np.r_[row['energy'], row['dipole']]).all()):
                raise ValueError(f'invalid displaced moments at {key}')
    return data


def generate(folder, exe=None, workers=1):
    if exe is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if next(folder.iterdir(), None) is not None:
            raise ValueError('use an empty folder for new native calculations')
    references = ir.read()['rows']
    with ThreadPoolExecutor(workers) as pool:
        rows = dict(pool.map(lambda k: _record(folder, k, exe, references), CASES))
    return _validate(dict(meta=META, rows=rows))


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def finite_fields(name, rows, group='reference'):
    """Return directional derivatives from a dipole Jacobian and energy curvatures."""
    h = _field(name, group).h
    values, energy = [], []
    for j in (-1, 1):
        columns, diag = [], []
        for axis in 'XYZ':
            stencil = [rows[f'{group}/{name}/{j:+d}{axis}{k:+d}'] for k in qf.OFFSETS]
            a, b, c, d = [np.array(row['dipole']) for row in stencil]
            columns.append((a-8*b+8*c-d)/(12*h))
            # The zero-field energy cancels between two field magnitudes.
            a, b, c, d = [row['energy'] for row in stencil]
            diag.append(((b-a)+(c-d))/(3*h*h))
        values.append(np.column_stack(columns))
        energy.append(np.array(diag))
    return tuple((v[1]-v[0])/(2*DX[group]) for v in (values, energy))


def displaced(name, rows, group):
    """Differentiate separately submitted native CP-SCF polarizabilities."""
    n = len(electric.pv._coords(ir.SERIES[name].system.geometry)[0])
    derivative = []
    for i in range(3*n):
        a, b = [np.array(rows[f'{group}/{name}/{i}{k:+d}']['alpha']) for k in (-1, 1)]
        derivative.append((b-a)/(2*ir.STEPS['fine']))
    return np.array(derivative).reshape(n, 3, 3, 3)


def _spectrum(mol, ref, row, derivative):
    """Use the same masses and Hessian, matching each mode's arbitrary sign."""
    from electrolites.vibrations import raman_modes
    modes = raman_modes(mol, ir._matrix(ref), derivative, mass=ref['mass'])
    positive = modes['frequency'] > 0.
    spec = np.array(row['spectrum'])
    tensor = modes['tensor'][positive][:, qf.I, qf.J]
    signs = np.where((tensor*spec[:, 3:]).sum(1) < 0., -1., 1.)
    return dict(tensor=abs(signs[:, None]*tensor-spec[:, 3:]).max(),
                activity=abs(modes['activity'][positive]-spec[:, 1]).max(),
                depolarization=abs(modes['depolarization'][positive]-spec[:, 2]).max())


def compare(name, data, device='cpu'):
    """Independent equilibrium field derivatives and native polarizability stencils."""
    from electrolites.gfn import GFN
    rows = data['rows']
    case = ir.SERIES[name].system
    mol = electric.pv.molecule(case.geometry)
    mf = GFN(mol, case.base.gfn, field_origin=np.array(qf.ORIGIN)/electric.gf.BOHR,
             device=device, conv_tol=1.e-12, **case.base.settings()).run()
    r = mf.raman_response(tol=1.e-11)
    u = direction(mol.natm)
    directional = np.einsum('ax,axij->ij', u, r.derivative)
    out = dict(name=name, device=device, translation=r.translation_error,
               residual=r.residuals.max(), curvature=r.lowest_curvature)
    for group in DX:
        if group == 'wide' and name not in WIDE:
            continue
        field, energy = finite_fields(name, rows, group)
        out[group] = dict(dipole=abs(directional-field).max(),
                          asymmetry=abs(field-field.T).max(),
                          energy=abs(directional.diagonal()-energy).max())
    row = rows[f'reference/{name}/polar']
    if 'error' in row:
        out['error'] = row['error']
        return out
    ref = ir.read()['rows'][name+'/fine']
    native = np.array(row['derivative']).reshape(mol.natm, 3, 6)[..., _CART]
    out['projection'] = _spectrum(mol, ref, row, native)
    for label in ['equilibrium']+(['frozen'] if case.model == 'alpb' else []):
        obj = r if label == 'equilibrium' else mf.raman_response(freeze_solvent=True)
        out[label] = dict(alpha=abs(obj.polarizability-row['alpha']).max(),
                          derivative=abs(obj.derivative-native).max(),
                          **_spectrum(mol, ref, row, obj.derivative))
        for group, names in EXPLICIT.items():
            if name in names:
                da = displaced(name, rows, group)
                out[label][group] = abs(obj.derivative-da).max()
                out[group] = abs(native-da).max()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--case', action='append', choices=ir.SERIES)
    args = parser.parse_args()
    if not args.folder and (args.orca or args.write):
        parser.error('--orca and --write require --folder')
    data = generate(args.folder, args.orca, args.workers) if args.folder else read()
    if args.write:
        payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
        args.write.write_text(payload.replace('},"', '},\n"')+'\n')
        return
    for key in args.case or ir.SERIES:
        print(json.dumps(compare(key, data, args.device), allow_nan=False))


if __name__ == '__main__':
    main()
