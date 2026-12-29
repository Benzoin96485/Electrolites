"""Static analytical ADFT Raman tensors vs response and finite-field controls.

    python -m benchmarks.adft_raman
    python -m benchmarks.adft_raman --full-fd
    python -m benchmarks.adft_raman --inputs NEW
    python -m benchmarks.adft_raman --extract NEW --output NEW.json
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import adft_hessian as hess
from benchmarks.adft import (DATA, PROPERTIES, _number, _read, field_derivatives,
                             molecule, variants)
from benchmarks.triplet_grad import _polish
from benchmarks.vibrations import _CART
from electrolites import multipole, vibrations

ARCHIVE = DATA.with_name('adft_raman_orca7.json')
DEFAULT, TIGHT = 'adft_raman', 'adft_raman_tight'
FIELDS, POLAR, BETA = 'adft_raman_fields', 'adft_raman_field_polar', 'adft_raman_beta'
CHECK = 'For ADFT we do not have analytic frequencies yet. Please choose NumFreq'
COLUMNS = ['cm^-1', 'activity (A^4/amu)', 'depolarization', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz']
AXES = ('x', 'y', 'z', 'xy', 'xz', 'yz')
STEPS = {FIELDS: .001, POLAR: .003}


def _six(tensor):
    return tensor[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def _tight(deck):
    return deck.replace('%method\n', '%method\n Z_Tol 1e-10\n')


def _fields(name, text, group):
    text = text.replace(' NumFreq\n%freq Increment 0.002 end\n', ' EnGrad\n')
    if group == POLAR:
        text = _tight(text).replace('%scf\n', '%elprop Polar 1 end\n%scf\n')
        text = text.replace('TolG 1e-9', 'TolG 2e-11\n TolX 2e-11')
        text = text.replace('TolMaxP 1e-9', 'TolMaxP 2e-11').replace('TolRMSP 1e-10', 'TolRMSP 1e-11')
        text = text.replace('%scf\n', '%scf\n ConvCheckMode 0\n')
    for axis in ('0', *AXES):
        points = [-1, 1, -2, 2]
        if group == FIELDS and name in ('h2', 'cation'):
            points += [-4, 4]
        for i in (points if axis != '0' else [0]):
            field = ','.join(str(int(x in axis)*i*STEPS[group]) for x in 'xyz')
            block = f' EField {field}\n EFieldOrigin 0,0,0\n'
            yield f'{name}_{axis}_{i}', text.replace(' TolE ', block+' TolE ')


def decks():
    base = json.loads(DATA.read_text())
    for key, step, text in hess.decks():
        name = key.rsplit('_', 1)[0]
        polar = text.replace('%scf\n', '%elprop Polar 1 end\n%scf\n')
        yield DEFAULT, key, polar
        yield TIGHT, key, _tight(polar)
        if step != hess.H:
            continue
        for group in STEPS:
            for label, deck in _fields(name, text, group):
                yield group, label, deck
        if name in PROPERTIES:
            deck = dict(variants(name, base[name]['input']))[name+'_nb']
            yield BETA, name, _tight(deck)
        if name in ('h2', 'water', 'cation'):
            yield 'adft_raman_probe', name+'_NumFreq', text.replace('NumFreq', 'NumFreq Raman')
        if name == 'h2':
            yield 'adft_raman_probe', 'h2_Freq', text.replace('NumFreq', 'Freq Raman')
        if name == 'water':
            yield 'adft_raman_alternate', 'order', text.replace('NumFreq', 'Raman NumFreq')


def _polar(raw):
    block = raw.split('The raw Cartesian tensor (atomic units):\n')[1]
    alpha = np.array([line.split() for line in block.splitlines()[:3]], float)
    if alpha.shape != (3, 3) or not np.allclose(alpha, alpha.T, rtol=0, atol=1e-9):
        raise ValueError('invalid polarizability')
    return _six(alpha).tolist()


def _response(raw):
    errors = re.findall(r'\|\|err\|\|_max\s*=\s*([.0-9e+-]+).+?(\d+)/\s*3 done', raw)
    if not errors or int(errors[-1][1]) != 3:
        raise ValueError('incomplete CP-SCF solution')
    return float(errors[-1][0])


def _spectrum(path, raw, deck, ref):
    """The independent NumFreq archive supplies the common Hessian and masses."""
    mol = molecule(deck)
    n = 3*mol.natm
    rigid = 5 if mol.natm == 2 else 6
    h = hess.read_hessian(path, deck, 'calc.hess')
    points = re.findall(r'Calculating gradient on displaced geometry\s+(\d+)', raw)
    if (list(map(int, points)) != list(range(1, ref['displacements']+1))
            or not re.search(r'Polarizability calculation\s+\.\.\. 1', raw)
            or not re.search(r'Central differences\s+\.\.\. used', raw)
            or float(re.search(r'Numerical increment\s+\.\.\. (\S+) bohr', raw)[1])
            != float(deck.split('Increment ')[1].split()[0])
            or h['mass'] != ref['mass']
            or not np.allclose(h['bohr'], mol.atom_coords(), rtol=0, atol=5e-9)
            or not np.allclose(np.concatenate(h['hessian_upper']),
                               np.concatenate(ref['hessian_upper']), rtol=0, atol=1e-9)):
        raise ValueError(f'inconsistent frequency reference in {path}')
    source = (path/'calc.hess').read_text()

    def table(section, width):
        lines = source.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()
        values = np.asarray([line.split() for line in lines[1:]], float)
        if int(lines[0]) != n or values.shape != (n, width):
            raise ValueError(f'invalid {section} in {path}')
        return values

    derivative = table('polarizability_derivatives', 6)
    # The output has two more decimal places than the .hess mode table.
    lines = raw.split('\nRAMAN SPECTRUM')[1].strip().splitlines()[4:4+n-rigid]
    rows = np.asarray([line.split()[1:] for line in lines], float)
    old = table('raman_spectrum', 9)
    if (np.any(old[:rigid]) or rows.shape != (n-rigid, 9)
            or not np.allclose(rows, old[rigid:], atol=5.1e-5, rtol=0)
            or [line.split()[0] for line in lines] != [f'{i}:' for i in range(rigid, n)]):
        raise ValueError(f'inconsistent Raman spectrum in {path}')
    return dict(alpha=_polar(raw), residual=_response(raw),
                derivative=derivative.tolist(), spectrum=rows.tolist())


def _energy_gradient(path, raw, text):
    n = len(text.split('* xyz ')[1].splitlines())-2
    lines = (path/'calc.engrad').read_text().splitlines()
    energy = _number(raw, 'Total Energy')
    field = np.fromstring(text.split(' EField ')[1].splitlines()[0], sep=',')
    if (int(lines[3]) != n or abs(float(lines[7])-energy) > 1e-10
            or (np.any(field) and not np.allclose(field, np.fromstring(
                raw.split('An Electric Field will be added:')[1].split('au')[0], sep=' ')))):
        raise ValueError(f'inconsistent finite-field inputs in {path}')
    return [energy, *map(float, lines[11:11+3*n])]


def extract(folder):
    cases, probes, beta_residuals = {}, {}, {}
    ref = json.loads(hess.ARCHIVE.read_text())['cases']
    for group, key, text in decks():
        path = folder/group/key
        if group in ('adft_raman_probe', 'adft_raman_alternate'):
            raw = (path/'calc.out').read_text()
            if ((path/'calc.inp').read_text() != text or 'Program Version 7.0.0' not in raw
                    or CHECK not in raw or 'ORCA TERMINATED NORMALLY' in raw):
                raise ValueError(f'unexpected input check in {path}')
            probes[key] = CHECK
            continue
        raw = _read(path, text)
        if group in (DEFAULT, TIGHT):
            row = _spectrum(path, raw, text, ref[key])
        elif group == BETA:
            parts = re.findall(r'\( ([xyz]) ([xyz]) ([xyz]) \):\s*([-+0-9.eE]+)', raw)
            if [v[:3] for v in parts] != [(i, j, k) for i in 'xyz' for j in 'xyz' for k in 'xyz']:
                raise ValueError(f'bad full beta tensor in {path}')
            row = [float(v[-1]) for v in parts]
            beta_residuals[key] = _response(raw)
        else:
            row = _energy_gradient(path, raw, text)
            if group == POLAR:
                grad = float(re.search(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', raw)[1])
                row.extend([*_polar(raw), _response(raw), grad])
        cases.setdefault(group, {})[key] = row
    return dict(version='ORCA 7.0.0', field_steps=STEPS, spectrum_columns=COLUMNS,
                cases=cases, input_checks=probes, beta_residuals=beta_residuals)


def spectrum(result):
    return np.column_stack((result['frequency'], result['activity'], result['depolarization'],
                            _six(result['tensor'])))


def aligned(row, target):
    ref = np.array(row['spectrum'], float)
    if ref.shape != target.shape or not np.isfinite(ref).all():
        raise ValueError('invalid Raman spectrum')
    flip = np.sum(ref[:, 3:]*target[:, 3:], axis=1) < 0
    ref[flip, 3:] *= -1
    return ref


def finite_field(rows, name, group, n, scale=1):
    """Return alpha from energies, d(alpha)/dR from gradients and beta from alpha."""
    count = n+1+(8 if group == POLAR else 0)

    def read(axis, i):
        row = np.asarray(rows[group][f'{name}_{axis}_{scale*i}'])
        if (row.shape != (count,) or not np.isfinite(row).all()
                or (group == POLAR and not (0 <= row[-2] < 1.1e-10 and row[-1] < 1.e-7))):
            raise ValueError(f'{name}: invalid field record')
        return row

    step = scale*STEPS[group]
    zero = read('0', 0)
    table = np.array([[read(axis, k)-zero for k in (-2, -1, 1, 2)] for axis in AXES])
    second = np.einsum('k,dki->id', [1., -16, -16, 1], table[:, :, :n+1])/(12*step**2)
    second[:, 3:] = .5*(second[:, 3:]-second[:, [0, 0, 1]]-second[:, [1, 2, 2]])
    first = None
    if group == POLAR:
        first = np.einsum('k,dki->di', [1., -8, 8, -1], table[:, :, n+1:n+7])/(12*step)
    return second, first


def collect(data):
    if (data['version'] != 'ORCA 7.0.0' or data['field_steps'] != STEPS
            or data['spectrum_columns'] != COLUMNS):
        raise ValueError('unexpected Raman controls or version')
    rows = data['cases']
    keys = {k: set() for k in (DEFAULT, TIGHT, BETA, *STEPS)}
    probes = {}
    for group, key, _ in decks():
        if group in keys:
            keys[group].add(key)
        else:
            probes[key] = CHECK
    if (keys != {k: set(r) for k, r in rows.items()} or probes != data['input_checks']
            or set(data['beta_residuals']) != set(PROPERTIES)):
        raise ValueError('incomplete Raman reference set')
    hdata = json.loads(hess.ARCHIVE.read_text())
    for name, model, fine, coarse, _ in hess.collect(hdata):
        mol = molecule(model['input'])
        n = mol.natm*3
        mass = hdata['cases'][f'{name}_{hess.H}']['mass']
        controls = []
        for group in (DEFAULT, TIGHT):
            for step, h in [(hess.H, fine), (2*hess.H, coarse)]:
                row = rows[group][f'{name}_{step}']
                d = np.array(row['derivative'])
                if (d.shape != (n, 6) or np.shape(row['alpha']) != (6,)
                        or not np.isfinite(row['alpha']).all()
                        or not 0 <= row['residual'] < (1.1e-10 if group == TIGHT else .00011)):
                    raise ValueError(f'{name}: invalid static response')
                modes = vibrations.raman_modes(mol, h[:, :n], d[:, _CART].reshape(-1, 3, 3, 3),
                                                mass=mass)
                calc = spectrum(modes)
                error = abs(aligned(row, calc)-calc)
                if not np.all(error <= [.0051, 3e-6, *[5.2e-7]*7]):
                    raise ValueError(f'{name}: inconsistent Raman spectrum')
                controls.append(row)
        fields = [finite_field(rows, name, group, n) for group in STEPS]
        if name in ('h2', 'cation'):
            fields.append(finite_field(rows, name, FIELDS, n, scale=2))
        if name in PROPERTIES:
            beta = np.array(rows[BETA][name]).reshape(3, 3, 3)
            # Preserve the measured permutation defect for unrestricted Hyperpol.
            if not (np.isfinite(beta).all() and 0 <= data['beta_residuals'][name] <= 1.1e-10):
                raise ValueError(f'{name}: invalid static hyperpolarizability')
        yield name, model, mass, controls, fields


def finite_difference(mf, direction, step=.001):
    """Differentiate the independently solved iterative static response."""
    mol = mf.mol
    sample = []
    for i in (-2, -1, 1, 2):
        other = mol.set_geom_(mol.atom_coords()+i*step*direction, unit='Bohr', inplace=False)
        trial = mf.copy().reset(other)
        trial.chkfile = None
        trial.fit_tol = 4e-14
        trial.kernel(dm0=mf.make_rdm1())
        if not trial.converged:
            raise RuntimeError('unconverged displaced ADFT')
        _polish(trial, tol=1.e-12)
        sample.append(multipole.polarizability(trial, velocity=False, tol=1e-12)['dipole_dipole'])
    return _six(np.einsum('q,qij->ij', [1., -8, 8, -1], sample)/(12*step))


def replay(data, backend='cpu', full=False):
    errors = []
    scf_error = max(row[-1] for row in data['cases'][POLAR].values())
    print(f'max finite-field last orbital gradient {scf_error:.6g}')
    for name, model, mass, controls, fields in collect(data):
        mf = hess.reference(model, backend)
        result = mf.raman(mass=mass)
        modes = spectrum(result)
        alpha, beta = result['polarizability'], result['hyperpolarizability']
        polar = multipole.polarizability(mf, velocity=False)['dipole_dipole']
        hyper = multipole.hyperpolarizability(mf)
        local = [abs(alpha-polar).max(), abs(beta-hyper).max()]
        d = _six(result['derivative'].reshape(-1, 3, 3))
        if full:
            directions = np.eye(len(d))
        else:
            vector = np.random.default_rng(115).standard_normal(len(d))
            directions = np.atleast_2d(vector/np.linalg.norm(vector))
        numeric = [finite_difference(mf, q.reshape(-1, 3)) for q in directions]
        local.append(abs(directions @ d-numeric).max())
        ref = np.vstack([_six(alpha), d])
        response, spectra = [], []
        for base in (0, 2):
            comp = []
            for row in controls[base:base+2]:
                comp.append(np.vstack([row['alpha'], row['derivative']]))
                error = abs(modes-aligned(row, modes))
                spectra.append([*error[:, :3].max(axis=0), error[:, 3:].max()])
            extrapolated = (4*comp[0]-comp[1])/3
            derivatives = [abs(d-v[1:]).max() for v in (*comp, extrapolated)]
            response.append([max(abs(ref[0]-v[0]).max() for v in comp), *derivatives])
        field = [[abs(ref[0]-a[0]).max(), abs(ref[1:]-a[1:]).max()] for a, _ in fields]
        first = fields[1][1]
        direction = _six(beta)
        change = np.vstack([direction, direction[[0, 0, 1]]+direction[[1, 2, 2]]])
        raw = abs(first-change)
        beta_fd = [raw[:3].max(), raw[3:].max()]
        if name in PROPERTIES:
            direct = np.array(data['cases'][BETA][name]).reshape(3, 3, 3)
            defect = max(abs(direct-direct.transpose(p)).max() for p in
                         [(0, 2, 1), (1, 0, 2), (2, 1, 0), (2, 0, 1), (1, 2, 0)])
            print(f'{name:8s} Hyperpol permutation defect {defect:.8g}',
                  f'max difference {abs(direct-beta).max():.8g}')
            values = (model['beta_zzz'], data['cases'][BETA][name][-1], field_derivatives(model)[1],
                      first[2, 2], beta[2, 2, 2])
            print(f'{name:8s} βzzz (default, tightened, energy FD, polar FD, local)',
                  *(f'{v:.8f}' for v in values))
            np.testing.assert_allclose(values[2], values[-1], atol=9e-5, rtol=0)
        print(f'{name:8s} α/β/dα local {np.array(local)}',
              f'ORCA (α, dα h, 2h, extrapolated) {np.array(response)}',
              f'field (α/dα)\n{np.array(field)} β {np.array(beta_fd)}')
        errors.append((local, response, spectra, field[:2], beta_fd))
    maxima = [np.max(section, axis=0) for section in zip(*errors)]
    for label, values in zip(('local', 'ORCA response', 'frequency/activity/depolarization/tensor',
                              'ORCA energy/gradient FD', 'ORCA α FD'), maxima):
        print(f'max {label}', values)
    if not np.all(maxima[0] <= [1e-10, 1e-9, 5e-8]):
        raise AssertionError('analytical vs iterative or finite-difference mismatch')
    if not np.all(maxima[1][1] <= [5e-8, 5e-5, 6e-5, 6e-5]):
        raise AssertionError('tight ORCA static or derivative mismatch')
    if not np.all(maxima[2] <= [[.020, .001, 2e-5, 5e-5], [.07, .0025, 4e-5, 1.2e-4]]*2):
        raise AssertionError('ORCA Raman modes mismatch')
    if not np.all(maxima[3] <= [[7e-7, .005], [5e-7, 2e-4]]):
        raise AssertionError('ORCA field energy or gradient mismatch')
    if not np.all(maxima[4] <= [2e-5, 1e-4]):
        raise AssertionError('ORCA polarizability field derivative mismatch')
    return maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--full-fd', action='store_true')
    parser.add_argument('--fit-backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    if bool(args.output) != bool(args.extract):
        parser.error('use --extract and --output together')
    if args.inputs:
        args.inputs.mkdir(parents=True)
        for group, key, text in decks():
            path = args.inputs/group/key
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(text)
    elif args.extract:
        data = extract(args.extract)
        list(collect(data))
        with args.output.open('x') as out:
            json.dump(data, out, allow_nan=False, separators=(',', ':'))
            out.write('\n')
    else:
        replay(json.loads(ARCHIVE.read_text()), args.fit_backend, args.full_fd)


if __name__ == '__main__':
    main()
