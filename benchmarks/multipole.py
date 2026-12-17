"""ORCA 7 QField, static and frequency-dependent SCF response controls."""
import argparse
import json
from itertools import product
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data.nist import BOHR

from electrolites import multipole

DATA = Path(__file__).with_name('data')/'multipole_orca7.json'


def _vector(deck, keyword):
    match = re.search(r'^\s*'+keyword+r' +([^\n]+)', deck, re.M)
    return None if match is None else np.array(match[1].split(','), dtype=float)


def _tensor(output, title, shape, *, traceless=False):
    label = ('TRACELESS ' if traceless else '')+'POLARIZABILITY TENSOR ('+title+')'
    body = output.split(label)[1]
    lines = body.split('The raw Cartesian tensor (atomic units):')[1].splitlines()[1:]
    if shape == (3, 6):
        pairs = ('XX', 'YY', 'ZZ', 'XY', 'XZ', 'YZ')
        labels = [x+'-'+pair for x in 'XYZ' for pair in pairs]
        if [s.split(':')[0].replace(' ', '') for s in lines[:18]] != labels:
            raise ValueError('unexpected ORCA dipole-quadrupole component order')
        return np.array([s.split(':')[1] for s in lines[:18]], float).reshape(shape)
    values = np.array([s.split() for s in lines[:shape[0]]], float)
    if values.shape != shape:
        raise ValueError(f'invalid ORCA {title} tensor')
    return values


_BETA_STEP = .003
_BETA_CASES = ('nh2-tpss', 'nh2-tpssh')


def beta_fields(deck):
    """Independent field-only SCF inputs for second derivatives of the dipole."""
    deck = deck.replace(' Hyperpol true\n', '').replace(' Polar true\n', '')
    deck = deck.replace('2e-9', '2e-11').replace('1e-9', '1e-11').replace('TolE 1e-11', 'TolE 1e-13')
    for direction in ('0', 'x', 'y', 'z', 'xy', 'xz', 'yz'):
        for n in ((0,) if direction == '0' else (1, -1, 2, -2)):
            field = ','.join(f'{(i in direction)*_BETA_STEP*n:.6f}' for i in 'xyz')
            block = f'%scf\n EField {field}\n EFieldOrigin .12,-.31,.17\n'
            yield direction+str(n), deck.replace('%scf\n', block)


def _beta_fd(path, deck):
    mu = {}
    for suffix, inp in beta_fields(deck):
        folder = path.with_name(path.name+'-'+suffix)
        out = (folder/'calc.out').read_text()
        if (inp != (folder/'calc.inp').read_text() or
                not all(s in out for s in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                           'ORCA TERMINATED NORMALLY'))):
            raise ValueError(f'invalid finite-field reference in {folder}')
        prop = (folder/'calc.property.txt').read_text()
        lines = prop.split('&dipoleTotal ')[1].splitlines()[3:6]
        mu[suffix] = np.array([float(s.split()[1]) for s in lines])

    def second(axis):
        def diff(n):
            return (mu[axis+str(n)] + mu[axis+str(-n)] - 2*mu['00'])/(n*_BETA_STEP)**2
        return (4*diff(1)-diff(2))/3

    beta = np.empty((3, 3, 3))
    for i, axis in enumerate('xyz'):
        beta[:, i, i] = second(axis)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        total = second('xyz'[i]+'xyz'[j])
        beta[:, i, j] = beta[:, j, i] = (total-beta[:, i, i]-beta[:, j, j])/2
    return beta


def extract(folder, beta_dir=None):
    """Read one set of calc.inp and calc.out files per named directory."""
    cases = {}
    for path in sorted(folder.iterdir()):
        deck = (path/'calc.inp').read_text()
        out = (path/'calc.out').read_text()
        if not all(s in out for s in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                      'ORCA TERMINATED NORMALLY')):
            raise ValueError(f'incomplete reference in {path}')
        energy = float(out.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0])
        mu = out.rsplit('Total Dipole Moment    :', 1)[1].splitlines()[0].split()
        quad = out.rsplit('QUADRUPOLE MOMENT', 1)[1].split('  TOT ')[1].splitlines()[0].split()
        row = dict(input=deck, energy=energy, dipole=list(map(float, mu)),
                   quadrupole=list(map(float, quad[:6])))
        if 'Hyperpol true' in deck:
            block = out.split('STATIC HYPERPOLARIZABILITY TENSOR (dip/dip/dip)')[1]
            entries = re.findall(r'\( ([xyz]) ([xyz]) ([xyz]) \):\s*([-+\d.Ee]+)', block)
            if [x[:3] for x in entries] != list(product('xyz', repeat=3)):
                raise ValueError(f'unexpected beta component order in {path}')
            row['beta'] = np.array([x[3] for x in entries], float).reshape(3, 3, 3).tolist()
            if beta_dir and path.name in _BETA_CASES:
                row['beta_fd'] = _beta_fd(beta_dir/path.name, deck).tolist()
        elif ' Polar true' in deck:
            if 'CP-SCF equations solved' not in out and 'All 9 RPA Linear Equations CONVERGED' not in out:
                raise ValueError(f'missing CP-SCF solution in {path}')
            freq = re.search(r'Freq_([ri]) (\S+)', deck)
            row['frequency'] = float(freq[2]) if freq else 0.
            row['imaginary'] = bool(freq and freq[1] == 'i')
            if freq:
                axis, w = re.search(r'(real|imag) frequency\s*:\s*(\S+)', out).groups()
                if axis[0] != freq[1] or float(w) != row['frequency']:
                    raise ValueError(f'frequency mismatch in {path}')
            dd = _tensor(out, 'Dipole/Dipole', (3, 3))
            dq = _tensor(out, 'Dipole/Quadrupole', (3, 6))
            qq = _tensor(out, 'Quadrupole/Quadrupole', (6, 6))
            tdq = _tensor(out, 'Dipole/Quadrupole', (3, 6), traceless=True)
            tqq = _tensor(out, 'Quadrupole/Quadrupole', (6, 6), traceless=True)
            row.update(dipole_dipole=dd.tolist(), dipole_quadrupole=dq.tolist(),
                       quadrupole_quadrupole=qq.tolist(), traceless_dipole_quadrupole=tdq.tolist(),
                       traceless_quadrupole_quadrupole=tqq.tolist())
            if 'PolarVelocity true' in deck:
                row['velocity'] = _tensor(out, 'Velocity', (3, 3)).tolist()
        cases[path.name] = row
    if not cases:
        raise ValueError('empty ORCA reference directory')
    return dict(version='ORCA 7.0.0', units='atomic units', cases=cases)


def reference(row, gpu=False, level=4):
    deck = row['input']
    charge_spin, *atoms = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, charge_spin.split())
    mol = gto.M(atom=';'.join(atoms[:-1]), spin=mult-1, charge=charge, basis='def2-svp', verbose=0)
    method = deck.split()[1].lower()
    if method in ('rhf', 'uhf'):
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    else:
        xc = method.removeprefix('libxc(').removesuffix(')')
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    if gpu:
        mf = mf.to_gpu()
    q = _vector(deck, 'QField')
    if q is not None:
        mf = multipole.with_field(mf, q, efield=_vector(deck, 'EField'),
                                  origin=_vector(deck, 'EFieldOrigin')/BOHR)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('benchmark SCF failed to converge')
    return mf


def compare(name, row, gpu=False, level=4):
    start = perf_counter()
    mf = reference(row, gpu, level)
    scf_time = perf_counter()-start
    origin = _vector(row['input'], 'Origin')/BOHR
    result = multipole.moments(mf, origin=origin)
    errors = dict(energy=abs(float(mf.e_tot)-row['energy']))
    start = perf_counter()
    if 'beta' in row:
        beta = multipole.hyperpolarizability(mf, origin=origin)
        result.update(beta=beta, beta_fd=beta,
                      permutation=max(float(abs(beta-beta.swapaxes(0, i)).max()) for i in (1, 2)))
    elif 'frequency' in row:
        freq = row['frequency']*(1j if row['imaginary'] else 1)
        result.update(multipole.polarizability(mf, freq, origin=origin))
    elapsed = perf_counter()-start
    if result['backend'] != ('gpu' if gpu else 'cpu'):
        raise RuntimeError('unexpected backend')
    for key in row:
        if isinstance(row[key], list):
            errors[key] = float(abs(result[key]-row[key]).max())
    return dict(name=name, level=level, backend=result['backend'], errors=errors,
                scf_s=scf_time, response_s=elapsed, residual=result.get('residual'),
                velocity_residual=result.get('velocity_residual'),
                reciprocity=result.get('reciprocity_error'), permutation=result.get('permutation'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write-fields', type=Path, help='prepare the two open-shell dipole stencils')
    parser.add_argument('--beta-fields', type=Path, help='ORCA finite-field runs for open-shell TPSS and TPSSh')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--level', type=int, default=4)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.write_fields:
        cases = json.loads(args.data.read_text())['cases']
        for name in _BETA_CASES:
            for suffix, inp in beta_fields(cases[name]['input']):
                folder = args.write_fields/(name+'-'+suffix)
                folder.mkdir(parents=True, exist_ok=False)
                (folder/'calc.inp').write_text(inp)
    elif args.extract:
        data = json.dumps(extract(args.extract, args.beta_fields), indent=2, allow_nan=False)
        data = re.sub(r'\[\s*[-+0-9.eE,\s]+\]', lambda m: json.dumps(json.loads(m[0])), data)
        args.data.write_text(data+'\n')
    else:
        if args.gpu and args.fast_jk:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk')
        cases = json.loads(args.data.read_text())['cases']
        for name in args.names or cases:
            row = compare(name, cases[name], args.gpu, args.level)
            print('RESULT', json.dumps(row, allow_nan=False), flush=True)
