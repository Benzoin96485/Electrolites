"""EnGrad controls with and without the B and F polarization swap in ORCA 7.0.0.

    python -m benchmarks.composite_3c_gradient --run DIR --orca /path/to/orca
    python -m benchmarks.composite_3c_gradient --collect DIR --data rows.json
    python -m benchmarks.composite_3c_gradient [--gpu] [--published]
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto

from benchmarks.composite_3c import CASES, deck, orca_d, parse, solve

CASES_GRAD = {
    'HF-3c': ['lih', 'beh2', 'naf_mg', 'bf3_he_ne', 'znme2', 'geh4', 'ch3br'],
    'PBEh-3c': ['lih', 'beh2', 'bf3_he_ne'],
    'B3LYP-3c': ['bf3_he_ne'],
}
DATA = Path(__file__).with_name('data')/'composite_3c_gradient_orca7.json'


def _polarization(method, text):
    targets = ('Li', 'Be', 'Na', 'Mg') if method == 'HF-3c' else ('B', 'F')
    shell = 'P' if method == 'HF-3c' else 'D'
    result = {}
    for symbol, block in re.findall(r'NewGTO\s+(\w+)\s+(.*?)\s+end;', text, re.S):
        if symbol in targets:
            values = re.findall(rf'\b{shell}\s+1\s+1\s+([\d.]+)\s+', block)
            if not values:
                raise ValueError(f'missing {symbol} {shell} shell')
            result[symbol] = float(values[-1])
    return result


def read(folder, method, case):
    """Check atom order and coordinates as well as the reported total energy."""
    row = parse(folder/'calc.out')
    text = (folder/'calc.out').read_text()
    if not re.search(r'Program Version\s+7\.0\.0\b', text):
        raise ValueError(f'unexpected ORCA version in {folder}')
    numbers = [x for x in (folder/'calc.engrad').read_text().splitlines()
               if x.strip() and not x.lstrip().startswith('#')]
    n = int(numbers[0])
    atoms, _, _ = case
    xyz = gto.format_atom(atoms, unit='Angstrom')
    if n != len(xyz) or len(numbers) != 2 + 4*n:
        raise ValueError(f'invalid atom count in {folder}')
    np.testing.assert_allclose(float(numbers[1]), row['total'], rtol=0, atol=1e-10)
    coords = np.array([line.split() for line in numbers[2+3*n:]], dtype=float)
    np.testing.assert_equal(coords[:, 0], [gto.charge(a) for a, _ in xyz])
    np.testing.assert_allclose(coords[:, 1:], [x for _, x in xyz], rtol=0, atol=1e-6)
    grad = np.array(numbers[2:2+3*n], dtype=float).reshape(n, 3)
    if not np.isfinite(grad).all():
        raise ValueError(f'non-finite gradient in {folder}')
    return dict(**row, gradient=grad.tolist(), polarization=_polarization(method, text))


def collect(root, data, orca=None):
    rows = {}
    for method, names in CASES_GRAD.items():
        for name in names:
            key = f'{method}_{name}'
            folder = root/key
            case = CASES[method][name]
            inp = deck(method, *case).replace(' VeryTightSCF', ' EnGrad PrintBasis VeryTightSCF')
            if orca is not None:
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(inp)
                with (folder/'calc.out').open('w') as stream:
                    subprocess.run([orca.resolve(), 'calc.inp'], cwd=folder, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True)
            if (folder/'calc.inp').read_text() != inp:
                raise ValueError(f'input mismatch in {folder}')
            rows[key] = read(folder, method, case)
    out = {'program': 'ORCA 7.0.0', 'units': 'Eh, Eh/bohr, bohr^-2', 'rows': rows}
    data.write_text(json.dumps(out, indent=1, allow_nan=False)+'\n')


def compare(data=DATA, gpu=False, published=False, only=None):
    """Print signed energy differences and maximum absolute gradient differences."""
    print('case                       dE_scf     dE_gCP     dE_3c     |dgrad|     rms')
    for key, ref in json.loads(data.read_text())['rows'].items():
        if only and not re.search(only, key):
            continue
        method, name = key.split('_', 1)
        mf = solve(method, name, gpu=gpu, basis=None if published else orca_d(method))
        if mf.mol.nao != ref['nao']:
            raise ValueError(f'basis dimension mismatch in {key}')
        grad = mf.nuc_grad_method()
        if hasattr(mf, 'grids'):
            grad.grid_response = True
        g = grad.kernel()
        if hasattr(g, 'get'):
            g = g.get()
        delta = g - np.asarray(ref['gradient'])
        e = mf.components_3c()
        diffs = [e[k]-ref[k] for k in ('scf', 'gcp', 'total')]
        if not np.all(np.isfinite(diffs)) or not np.all(np.isfinite(delta)):
            raise ValueError(f'non-finite difference for {key}')
        print(f'{key:24s}', *(f'{x:10.3e}' for x in diffs),
              f'{np.max(abs(delta)):10.3e} {np.mean(delta**2)**.5:10.3e}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path)
    mode.add_argument('--collect', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--data', type=Path, default=DATA)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--published', action='store_true')
    cli.add_argument('--only')
    args = cli.parse_args()
    if args.run:
        if args.orca is None:
            cli.error('--run requires --orca')
        collect(args.run, args.data, args.orca)
    elif args.collect:
        collect(args.collect, args.data)
    else:
        compare(args.data, args.gpu, args.published, args.only)
