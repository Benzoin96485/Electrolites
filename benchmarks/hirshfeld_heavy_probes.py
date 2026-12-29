"""Held-out radial samples and ECP controls for the stockholder weights.

No samples from this file are used to generate hirshfeld_orca7.json.
The ECP controls use the default def2-SVP core assignment of ORCA 7.0.0.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf.data.elements import ELEMENTS

from electrolites._hirshfeld import ELEMENTS as SUPPORTED, radial_weights

RADII = np.array([.051, .129, .289, .534, .79, 1.34, 1.91, 2.29,
                  3.15, 4.38, 5.44, 6.21, 7.08, 8.74, 9.86, 11.22])
EXPONENTS = (160000, 640000)
DATA = Path(__file__).with_name('data') / 'hirshfeld_radial_checks.json'


def cores(z):
    if 37 <= z <= 54 or 58 <= z <= 71:
        return 28
    if 55 <= z <= 57:
        return 46
    if 72 <= z <= 86:
        return 60
    return 0


def deck(z, ne, exponent):
    symbol = ELEMENTS[z]
    lines = ['! UHF def2-SVP NoRI NoCOSX HCore NoIter NoAutoStart Hirshfeld Bohrs',
             '%method AngularGrid 2 IntAcc 4.5 end']
    if not ne:
        lines.append(f'%basis DelECP {symbol} end')
    lines.append(f'* xyz {1+len(RADII)*(z-ne)} 2')

    def point(sym, vec, a):
        coord = ' '.join(f'{x:.15g}' for x in vec)
        lines.append(f'{sym} {coord} NewGTO S 1 1 {a} 1.0 end')

    point('H', [0, 0, 0], exponent)
    point('H', [1., 1., .5], 30*exponent)
    for j, r in enumerate(RADII):
        theta = .37+j*np.pi*(3.-np.sqrt(5.))
        y = (j+.5)*2./len(RADII)-1.
        x = np.sqrt(1.-y*y)
        point(symbol, r*np.array([x*np.cos(theta), y, x*np.sin(theta)]), 30*exponent)
    return '\n'.join(lines+['*', ''])


def sample(folder, exe, z, ne, alpha):
    path = folder/f'{z}-{ne}-{alpha}'
    inp = deck(z, ne, alpha)
    fn = path/'test.inp'
    if fn.exists() and fn.read_text() != inp:
        raise ValueError(f'different input in {path}')
    log = path/'test.out'
    if exe and (not log.exists() or 'ORCA TERMINATED NORMALLY' not in log.read_text()):
        path.mkdir(parents=True, exist_ok=True)
        fn.write_text(inp)
        with log.open('w') as out:
            subprocess.run([exe, fn.name], cwd=path, stdout=out, stderr=subprocess.STDOUT,
                           check=True)
    if (fn.read_text() != inp or 'ORCA TERMINATED NORMALLY' not in log.read_text()
            or 'Program Version 7.0.0' not in log.read_text()):
        raise ValueError(f'incomplete probe in {path}')
    text = (path/'test.property.txt').read_text().split('$SCF_Hirshfeld_Population_Analysis')[1]

    def array(key):
        lines = text.split('&'+key+' ')[1].splitlines()[3:5+len(RADII)]
        return np.array([float(x.split()[1]) for x in lines])

    spin, charge = array('AtomicSpin'), array('AtomicCharges')
    if not .95 < spin.sum() < 1.05 or spin[1] <= 0:
        raise ValueError(f'invalid spin in {path}')
    zz = np.r_[1., 1., np.full(len(RADII), z-ne)]
    np.testing.assert_allclose(spin+charge, zz, rtol=0, atol=1e-10)
    return spin, charge


def extract(folder, exe=None, workers=1):
    tasks = [(z, ne, a) for z in range(37, 119) for ne in sorted({0, cores(z)}) for a in EXPONENTS]
    with ThreadPoolExecutor(workers) as pool:
        jobs = {k: pool.submit(sample, folder, exe, *k) for k in tasks}
        rows = {}
        for z in range(37, 119):
            paired = np.array([jobs[z, 0, a].result() for a in EXPONENTS])
            ratio = paired[:, 0, 2:]/paired[:, 0, 1:2]
            probe = (4*ratio[1]-ratio[0])/3
            row = dict(ratios=[float(f'{v:.11g}') for v in probe])
            ne = cores(z)
            if ne:
                valence = np.array([jobs[z, ne, a].result() for a in EXPONENTS])
                row['spin_diff'] = float(np.abs(valence[:, 0]-paired[:, 0]).max())
                row['charge_diff'] = float(np.abs(valence[:, 1, 2:]-paired[:, 1, 2:]+ne).max())
            rows[str(z)] = row
            print(ELEMENTS[z], row.get('spin_diff'), row.get('charge_diff'), flush=True)
    return rows


def compare(z, row):
    """Compare the pair fraction X/(X+H) before and after interpolation."""
    observed = np.array(row['ratios'])
    if z not in SUPPORTED:
        if np.any(observed):
            raise ValueError(f'unexpected profile for {ELEMENTS[z]}')
        return
    pair = radial_weights([z, 1], np)(np.stack((RADII, np.full_like(RADII, 1.5))))[0]
    return pair - observed/(1.+observed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.folder:
        result = extract(args.folder, args.orca.resolve() if args.orca else None, args.workers)
        args.data.write_text(json.dumps(result, indent=1, allow_nan=False)+'\n')
    elif args.orca:
        parser.error('--orca requires --folder')
    else:
        result = json.loads(args.data.read_text())
    for key, row in result.items():
        diff = compare(int(key), row)
        if diff is not None:
            print(ELEMENTS[int(key)], np.max(abs(diff[RADII <= 7.1])), np.max(abs(diff)))
