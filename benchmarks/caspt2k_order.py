"""Check all active permutations at two independent fixed CAS(4,4) references.

    python -m benchmarks.caspt2k_order
    python -m benchmarks.caspt2k_order --inputs FRESH_DIR
    python -m benchmarks.caspt2k_order --extract DIR --out FILE

Run calc.inp inside each seed directory before the 48+58 fixed-orbital
calculations. The optional --endpoints-611 repeats just the identity
and reversed orders with ORCA 6.1.1. See docs/M5_CASPT2K_ITUV.md.
"""
import argparse
import contextlib
import io
import itertools
import json
import re
from pathlib import Path

import numpy as np
from pyscf.tools import molden

from benchmarks.caspt2k_ituv import solve, summary
from benchmarks.caspt2k_reference import molecule, reference
from electrolites.caspt2_gpu import ORCA_NAMES

ARCHIVE = Path(__file__).with_name('data')/'caspt2k_order.json'
CASES = {
    'ch4': ('C 0 0 0; H .03 .05 1.115; H .97 -.1 -.42; H -.4 .808 -.725; H -.84 -1 -.192', 1, 3),
    'ch2': ('C 0 0 .12; H .061 .94 -.53; H -.041 -1.11 -.44', 3, 2),
}
ORDERS = tuple(''.join(p) for p in itertools.permutations('0123'))
METHODS = ('FIC_CASPT2K', 'FIC_CASPT2')


def jobs(name, endpoints=False):
    orders = ('0123', '3210') if endpoints else ORDERS
    for method, order in itertools.product(METHODS, orders):
        yield method, order, ''
    if name == 'ch2' and not endpoints:
        for option, order in itertools.product(('D4Step fly', 'D4Step efficient',
                                                'TReg 0.10', 'TReg 0.001', 'TReg 1e-6'),
                                               ('0123', '3210')):
            yield METHODS[0], order, option


def label(method, order, option):
    return '-'.join([method, *option.split()[1:], order])


def config(name):
    atom, mult, _ = CASES[name]
    return dict(atom=atom, basis='sto-3g', spin=mult-1, cas=[4, 4], nroots=1)


def swaps(order, start):
    """Exchange columns with signed quarter turns in the active space."""
    source, rotations = list('0123'), []
    for j, p in enumerate(order):
        i = source.index(p)
        if i != j:
            rotations.append(f'{{{j+start},{i+start},90}}')
            source[i], source[j] = source[j], source[i]
    return ' '.join(rotations)


def deck(name, method=None, order=None, option=''):
    atom, mult, ncore = CASES[name]
    hf = 'RHF' if mult == 1 else 'ROHF'
    head = f'! {hf} STO-3G NoSym VeryTightSCF NoRI NoFrozenCore'
    geometry = f'* xyz 0 {mult}\n'+atom.replace('; ', '\n')+'\n*\n'
    if method is None:
        return f'{head} NoAutoStart\n%scf TolE 1e-13 TolG 1e-10 MaxIter 200 end\n'+geometry
    rotations = swaps(order, ncore)
    rotline = f'%scf Rotate {rotations} end end\n' if rotations else ''
    extra = option+' ' if option else ''
    return f"""{head} NoIter Moread
%moinp "hf.gbw"
{rotline}%maxcore 1000
%casscf
 nel 4 norb 4 mult {mult} nroots 1
 maxiter 1
 ActOrbs unchanged
 PTMethod {method}
 PTSettings {extra}NThresh 1e-6 D4TPre 0 D3TPre 0 MaxIter 90 end
end
"""+geometry


def write(root, endpoints=False):
    for name in CASES:
        for job in [(), *jobs(name, endpoints)]:
            path = root/name/(label(*job) if job else 'seed')
            path.mkdir(parents=True, exist_ok=False)
            (path/'calc.inp').write_text(deck(name, *job))


def _read(path, text, version):
    log = (path/'calc.out').read_text()
    echo = ' '.join(re.findall(r'^\| *\d+> *(.*)', log.split('****END OF INPUT')[0], re.M))
    if (text != (path/'calc.inp').read_text() or echo.split() != text.split()
            or 'ORCA TERMINATED NORMALLY' not in log or 'Program Version '+version not in log):
        raise ValueError(f'incomplete or mismatched native record in {path}')
    with contextlib.redirect_stdout(io.StringIO()):
        mol, _, mo, *_ = molden.load(str(path/'calc.molden.input'), verbose=0)
    return log, mol, np.asarray(mo)


def _energies(log):
    def value(key):
        match, = re.findall(key+r'\s*(\S+)', log)
        return float(match)

    def parts(prefix):
        table = re.findall('^'+prefix+r'Class (V\w+)\s*:\s*dE\s*=\s*(\S+)', log, re.M)
        if len(table) != 8 or set(dict(table)) != set(ORCA_NAMES.values()):
            raise ValueError('incomplete class table')
        return {k: float(dict(table)[name]) for k, name in ORCA_NAMES.items()}

    diagonal, coupled = parts(''), parts(' +')
    corr = value('Total Energy Correction .*dE =')
    initial = value('Reference  Energy.*E0 =')
    if (not all(np.isfinite(x) for x in [*diagonal.values(), *coupled.values(), corr, initial])
            or abs(sum(diagonal.values())-value('CASPT2-D Energy =')) > 5.e-9
            or abs(sum(coupled.values())-corr) > 1.e-10
            or abs(initial+corr-value('FINAL SINGLE POINT ENERGY')) > 1.e-10):
        raise ValueError('inconsistent class, coupled or total energy')
    return dict(e_ref=initial, minimum=value('smallest energy denominator ITUV ='),
                diagonal=diagonal, coupled_A=coupled['A'], e2=corr)


def extract(root, endpoints=False):
    version = '6.1.1' if endpoints else '7.0.0'
    data = {}
    for name, (_, _, ncore) in CASES.items():
        path = root/name
        seed = path/'seed'
        log, src, mo = _read(seed, deck(name), version)
        mol = molecule(config(name))
        if ('SCF CONVERGED AFTER' not in log
                or not np.array_equal(src.atom_charges(), mol.atom_charges())
                or np.max(abs(src.atom_coords()-mol.atom_coords())) > 1.e-7):
            raise ValueError('wrong seed geometry or unconverged HF')
        hf = (seed/'calc.gbw').read_bytes()
        sc = mol.intor_symmetric('int1e_ovlp') @ mo
        stop = ncore + 4
        rows = {}
        for method, order, option in jobs(name, endpoints):
            key = label(method, order, option)
            folder = path/key
            log, _, out = _read(folder, deck(name, method, order, option), version)
            treg = float(option.split()[1]) if option.startswith('TReg') else .01
            values = [float(x) for x in re.findall(r'TReg=([\d.e+-]+)', log)]
            if (hf != (folder/'hf.gbw').read_bytes()
                    or 'Guess MOs are being read from file: hf.gbw' not in log
                    or log.count('CASPT2 calculation converged') != 1
                    or values != ([treg]*2 if method.endswith('K') else [])
                    or ('on the fly' in log) != (option == 'D4Step fly')):
                raise ValueError(f'wrong reference, settings or convergence in {folder}')
            # Check all inactive and active orbitals up to signs. Virtuals
            # can rotate freely within their orthogonal complement.
            idx = np.r_[np.arange(ncore), ncore+np.fromiter(order, int)]
            if np.max(abs(abs(out[:, :stop].T @ sc)-np.eye(mol.nao)[idx])) > 1.e-7:
                raise ValueError(f'orbitals did not follow the signed permutation in {folder}')
            rows[key] = _energies(log)
        data[name] = dict(columns=mo[:, :stop].tolist(), results=rows)
    return data


def replay(data, name, orders=ORDERS, backend='cpu'):
    """Compare the production and diagnostic equations with native permutations."""
    item = data[name]
    ncore = CASES[name][2]
    columns = np.asarray(item['columns'])
    if set(item['results']) != {label(*job) for job in jobs(name)}:
        raise ValueError(f'incomplete archive for {name}')
    for order in orders:
        idx = np.r_[np.arange(ncore), ncore+np.fromiter(order, int)]
        mc = reference(config(name), columns[:, idx])
        for method, key, choice in (('plain', METHODS[1], 'plain'),
                                    ('physical', METHODS[0], 'physical'),
                                    ('mixed', METHODS[0], 'lower')):
            record = item['results'][label(key, order, '')]
            pt = solve(mc, method=choice, backend=backend)
            d = np.array([pt.e_class_d[k]-record['diagonal'][k] for k in 'BCDEFGH'])
            if (abs(pt.e_ref-record['e_ref']) > 1.e-8 or np.max(abs(d)) > 1.e-8
                    or not np.all(np.isfinite(d))):
                raise ArithmeticError(f'failed reference or B-H check for {name} {order}')
            target = np.array([record['minimum'], record['diagonal']['A'],
                               record['e2'], record['coupled_A']])
            result = np.r_[summary(pt), pt.e_class['A']]
            yield order, method, result, target


def controls(data, backend='cpu'):
    """Change TReg or D4Step in the original and reversed CH2 orbital orders."""
    name = 'ch2'
    columns = np.asarray(data[name]['columns'])
    rows = data[name]['results']
    nc = CASES[name][2]
    for order in ('0123', '3210'):
        idx = np.r_[np.arange(nc), nc+np.fromiter(order, int)]
        mc = reference(config(name), columns[:, idx])
        for method, key, option in jobs(name):
            if key != order or not option:
                continue
            record = rows[label(method, order, option)]
            target = np.array([record['minimum'], record['diagonal']['A'], record['e2']])
            treg = float(option.split()[1]) if option.startswith('TReg') else .01
            mixed = solve(mc, method='lower', backend=backend, treg=treg)
            error = summary(mixed)-target
            if option.startswith('D4Step'):
                default = rows[label(method, order, '')]
                if abs(record['e2']-default['e2']) > 1.e-10:
                    raise ArithmeticError(f'D4Step changed the correction for {order}')
            if not np.all(abs(error) < [2.e-3, 3.e-8, 3.e-8]):
                raise ArithmeticError(f'control failed for {option} at {order}: {error}')
            yield order, option, target, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--inputs', type=Path)
    action.add_argument('--extract', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--endpoints-611', action='store_true')
    args = parser.parse_args()
    if args.inputs:
        write(args.inputs, args.endpoints_611)
        return
    if args.endpoints_611:
        if not args.extract or args.out:
            parser.error('--endpoints-611 requires --inputs or --extract, without --out')
        baseline = json.loads(ARCHIVE.read_text())
        data = extract(args.extract, True)
        for name, case in data.items():
            for key, state in case['results'].items():
                other = baseline[name]['results'][key]
                diff = [state[k]-other[k] for k in ('minimum', 'e2', 'coupled_A', 'e_ref')]
                diff += [state['diagonal'][k]-other['diagonal'][k] for k in 'ABCDEFGH']
                if not np.all(np.abs(diff) < 1.e-9):
                    raise ArithmeticError(f'versions disagree for {name} {key}')
                print(name, key, 'E2 change from 7.0.0', diff[1])
        return
    if args.extract:
        data = extract(args.extract)
        if args.out:
            args.out.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
            return
    else:
        data = json.loads(ARCHIVE.read_text())
    backend = 'gpu' if args.gpu else 'cpu'
    for name in CASES:
        rows = list(replay(data, name, backend=backend))
        print(name, 'ITUV minimum, A diagonal, coupled total, coupled A')
        for key in ('plain', 'physical', 'mixed'):
            x, y = map(np.array, zip(*[(a, b) for _, k, a, b in rows if k == key]))
            print(key, 'local range', np.ptp(x, axis=0), 'native range', np.ptp(y, axis=0),
                  'error', np.max(abs(x-y), axis=0), flush=True)
            if key != 'mixed' and np.max(np.ptp(x, axis=0)) > 1.e-9:
                raise ArithmeticError(f'{key} depends on the active order')
            if key != 'physical' and not np.all(abs(x-y) < 3.e-8):
                raise ArithmeticError(f'{key} failed the native comparison')
    for order, option, target, error in controls(data, backend):
        print(order, option, 'native', target, 'error', error)


if __name__ == '__main__':
    main()
