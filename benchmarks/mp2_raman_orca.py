"""Replay analytic MP2 Raman and hyperpolarizability against ORCA 7 controls."""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.mp2_vcd import WATER, PEROXIDE, reference
from benchmarks.vibrations import cartesian, hessian_data
from benchmarks.mp2_vcd_orca import SCF
from electrolites import mp2_raman, vibrations

DATA = Path(__file__).with_name('data')/'mp2_raman_orca7.json'
CO = """C -.05 .08 .11
O .03 -.10 2.316
H 1.862 .09 -1.031
H -1.777 -.03 -1.120"""
CASES = {'water': (WATER, 'cc-pVDZ', 0), 'water_fc': (WATER, 'cc-pVDZ', 1),
         'h2co': (CO, 'def2-SVP', 2), 'peroxide': (PEROXIDE, 'cc-pVDZ', 0)}
REJECT = '2nd derivative MP2 calculations with frozen core orbitals are not supported'
THIRD = 'MP2 analytic third derivatives for Raman are not implemented'
H = .0015


def deck(name, *, field=None, job='EnGrad', polar=None, step=None):
    xyz, basis, frozen = CASES[name]
    use_polar = not frozen if polar is None else polar
    core = 'FrozenCore' if frozen else 'NoFrozenCore'
    scf = SCF
    if field is not None:
        f = ','.join(f'{x:.9f}' for x in field)
        scf = scf.replace('%scf ', f'%scf EField {f} EFieldOrigin 0,0,0 ')
    rows = [f'! MP2 NoRI {core} ExtremeSCF NoSOSCF NoSym NoAutoStart {basis} {job} Bohrs',
            scf, '%mp2 Density relaxed end', '%method Z_Tol 1e-11 end',
            f'%elprop Polar {str(use_polar).lower()} Dipole true Origin 0,0,0 Tol 1e-11 end']
    if step is not None:
        rows.append(f'%freq Increment {step} end')
    return '\n'.join([*rows, '*xyz 0 1', xyz, '*', ''])


def fields():
    for a, b in combinations_with_replacement(range(3), 2):
        f = np.zeros(3)
        f[a] = f[b] = 1.
        yield a, b, f


def inputs():
    for case in CASES:
        yield case, deck(case)
        for x, y, axis in fields():
            for k in (-2, -1, 1, 2):
                yield f'{case}-{x}{y}-{k}', deck(case, field=axis*k*H)
    for k, field in [('zero', None), ('field', [.0012, -.0008, .0004])]:
        yield 'reject-'+k, deck('water_fc', field=field, job='SP', polar=True)
    yield 'reject-grad', deck('water_fc', field=[.0012, -.0008, .0004], polar=True)
    for case in ('water', 'peroxide'):
        for i in (1, 2):
            yield f'raman-{case}-{i}', deck(case, job='NumFreq Raman', step=.0025/i)
            yield f'num-{case}-{i}', deck(case, job='NumFreq', step=.0025/i)
    control = deck('water', job='Raman NumFreq', step=.0025)
    yield 'reverse', control
    yield 'hf', control.replace('MP2 NoRI', 'RHF NoRI').replace('%mp2 Density relaxed end\n', '')


def extract_field(path, text, case):
    """Select the relaxed MP2 contribution explicitly, even in a field."""
    nat = len(CASES[case][0].splitlines())
    data = [float(row) for row in (path/'calc.engrad').read_text().splitlines()
            if not row.startswith('#') and len(row.split()) == 1]
    if len(data) != 2+3*nat or data[0] != nat or not np.isfinite(data).all():
        raise ValueError(f'bad gradient in {path}')
    record = dict(energy=data[1], gradient=data[2:])
    for block in re.split(r'\nMethod +: ', text)[1:]:
        if block.split()[0] != 'MP2' or not re.search(r'\nLevel +: Relaxed density', block):
            continue
        dip = re.search(r'\nTotal Dipole Moment +:(.*)', block)
        if dip:
            record['dipole'] = [float(x) for x in dip[1].split()]
        if 'raw Cartesian tensor (atomic units):' in block:
            rows = block.split('raw Cartesian tensor (atomic units):')[1].splitlines()[1:4]
            record['alpha'] = [[float(x) for x in line.split()] for line in rows]
    if (np.shape(record.get('dipole')) != (3,)
            or np.shape(record.get('alpha')) != (() if CASES[case][2] else (3, 3))):
        raise ValueError(f'incomplete response in {path}')
    return record


def extract(root):
    out = {}
    for tag, text_in in inputs():
        path = Path(root)/tag
        text = (path/'calc.out').read_text()
        if (path/'calc.inp').read_text() != text_in or 'Program Version 7.0.0' not in text:
            raise ValueError(f'wrong version or deck in {path}')
        status = int((path/'status').read_text())
        normal = 'ORCA TERMINATED NORMALLY' in text
        reject = tag.startswith('reject-')
        wrong_job = tag.startswith('raman-') or tag == 'reverse'
        grad = (path/'calc.engrad').is_file()
        r = dict(input=text_in, status=status, normal=normal, engrad=grad)
        if reject or wrong_job:
            diagnostic = REJECT if reject else THIRD
            if (normal or status != (0 if reject else 25) or diagnostic not in text
                    or (path/'calc.hess').exists() or grad != (tag == 'reject-grad')):
                raise ValueError(f'wrong rejection in {path}')
            r.update(diagnostic=diagnostic)
        elif not normal or status != 0:
            raise ValueError(f'failed reference in {path}')
        elif tag.startswith('num-') or tag == 'hf':
            r.update(extract_modes(path, text, text_in))
        else:
            r.update(extract_field(path, text, tag.split('-')[0]))
        out[tag] = r
    return out


def derivatives(data, name, accessor):
    """Fourth-order central differences. Pair sums recover the off-diagonals."""
    d1, d2 = [], {}
    for x, y, _ in fields():
        a, b, c, d, e = [np.asarray(data[f'{name}-{x}{y}-{k}' if k else name][accessor])
                          for k in (-2, -1, 0, 1, 2)]
        if x == y:
            d1.append((a-8*b+8*d-e)/(12*H))
        d2[x, y] = (-a+16*b-30*c+16*d-e)/(12*H**2)
    m = np.empty(d2[0, 0].shape+(3, 3))
    for (x, y), value in d2.items():
        if x != y:
            value = .5*(value-d2[x, x]-d2[y, y])
        m[..., x, y] = m[..., y, x] = value
    return np.stack(d1, axis=-1), m


def compare_field(data, name, gpu=False):
    xyz, basis, frozen = CASES[name]
    mf = reference(xyz, basis)
    a = mp2_raman.tensors(mf.to_gpu() if gpu else mf, frozen=frozen)
    mu, alpha = derivatives(data, name, 'energy')
    alpha1, beta = derivatives(data, name, 'dipole')
    _, da = derivatives(data, name, 'gradient')
    d = a['derivative']
    zero = data[name]

    def err(x):
        return float(np.max(abs(x)))

    values = dict(energy=err(zero['energy']-mf.e_tot-a['e_corr']),
                  dipole=err(a['dipole']-zero['dipole']),
                  mu_energy=err(a['dipole']+mu), alpha_energy=err(a['alpha']+alpha),
                  alpha_dipole=err(a['alpha']-alpha1), beta_dipole=err(a['beta']-beta),
                  raman_field=err(d+da.reshape(d.shape)))
    if not frozen:
        beta1, _ = derivatives(data, name, 'alpha')
        values.update(alpha=err(a['alpha']-zero['alpha']), beta=err(a['beta']-beta1))
    return dict(name=name, gpu=gpu, **values)


def extract_modes(path, text, text_in):
    hess = (path/'calc.hess').read_text()

    def rows(key):
        return hess.split('$'+key+'\n')[1].split('\n\n')[0].splitlines()[1:]

    case = hessian_data(path, text_in, rows)
    n = 3*len(case['mass'])
    data = text.split('RAMAN SPECTRUM')[1].split('The first frequency')[0]
    values = [line.split() for line in data.splitlines() if re.match(r'^\s+\d+:', line)]
    derivative = [list(map(float, x.split())) for x in rows('polarizability_derivatives')]
    if ([int(x[0][:-1]) for x in values] != list(range(6, n))
            or np.shape(derivative) != (n, 6) or not np.isfinite(derivative).all()):
        raise ValueError(f'incomplete Raman data in {path}')
    return dict(**case, derivative=derivative, activity=[float(x[2]) for x in values],
                depolarization=[float(x[3]) for x in values])


def compare_modes(data, name, gpu=False):
    xyz, basis, frozen = CASES[name]
    mf = reference(xyz, basis, gpu=gpu)

    def err(x):
        return float(np.max(abs(x)))

    mass = data[f'num-{name}-1']['mass']
    a = mp2_raman.kernel(mf, frozen=frozen, mass=mass)
    for step in (1, 2):
        row = data[f'num-{name}-{step}']
        h = np.zeros((3*len(mass),)*2)
        h[np.triu_indices(len(h))] = np.concatenate(row['hessian_upper'])
        h += np.triu(h, 1).T
        printed = cartesian(row)
        fixed = vibrations.raman_modes(mf.mol, h, a['derivative'], mass=mass)
        raw = vibrations.raman_modes(mf.mol, h, printed, mass=mass)
        full = a
        yield dict(name=name, gpu=gpu, step=.0025/step,
                   derivative=err(a['derivative']-printed),
                   frequency=err(full['frequency']-row['frequency'][6:]),
                   activity=err(full['activity']-row['activity']),
                   depolarization=err(full['depolarization']-row['depolarization']),
                   fixed=err(fixed['activity']-row['activity']),
                   readback=err(raw['activity']-row['activity']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.write:
        for tag, text in inputs():
            path = args.write/tag
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(text)
        return
    data = extract(args.read) if args.read else json.loads(DATA.read_text())
    if args.save:
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    for name, (_, _, frozen) in CASES.items():
        print(json.dumps(compare_field(data, name, args.gpu)), flush=True)
        if not frozen:
            for row in compare_modes(data, name, args.gpu):
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
