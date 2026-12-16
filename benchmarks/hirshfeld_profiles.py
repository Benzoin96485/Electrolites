"""Regenerate the dimensionless ORCA 7 Hirshfeld weight profiles.

See docs/M3_POPULATION.md for the probe, error sources and runtime model.
The default only reads completed calculations. Specify an absolute ORCA
executable path to run missing probes in separate scratch directories.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyscf.data.elements import ELEMENTS

RADII = np.geomspace(.098, 18.08, 192) - .08
GROUPS = 12
EXPONENTS = (250000, 1000000)


def deck(z, group, alpha):
    radii = RADII[group::GROUPS]
    lines = ['! HF def2-SVP NoRI NoCOSX HCore NoIter NoAutoStart Hirshfeld Bohrs',
             '%method AngularGrid 1 IntAcc 4.0 end',
             f'* xyz {1+len(radii)*z} 2']

    def point(symbol, x, y, z, a):
        lines.append(f'{symbol} {x:.14g} {y:.14g} {z:.14g} NewGTO S 1 1 {a} 1.0 end')

    # One occupied Gaussian. The reference and sampling centers have
    # much higher one-particle energies and negligible orbital overlap.
    point('H', 0, 0, 0, alpha)
    point('H', 0, 0, -1.5, 50*alpha)
    for i, r in enumerate(radii):
        phi = i * 2.39996322973
        u = ((i*.79209318+.5) % 1)*1.9 - .95
        t = r * np.sqrt(1-u*u)
        point(ELEMENTS[z], t*np.cos(phi), t*np.sin(phi), r*u, 50*alpha)
    return '\n'.join(lines+['*', ''])


def read(folder):
    out = (folder/'atom.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out:
        raise ValueError(f'expected completed ORCA 7.0.0 run in {folder}')
    text = (folder/'atom.property.txt').read_text()
    block = text.split('$SCF_Hirshfeld_Population_Analysis')[1]
    block = block.split('&AtomicSpin')[1].split('&Method')[0]
    p = np.array([float(s.split()[1]) for s in block.splitlines()[3:] if s.strip()])
    if len(p) != 2+len(RADII)//GROUPS or not .95 < p.sum() < 1.05 or p[1] <= 0:
        raise ValueError(f'invalid one-electron probe in {folder}')
    return p/p[1]


def sample(folder, exe, z, g, a):
    d = folder/f'{z:02d}-{g:02d}-{a}'
    inp = deck(z, g, a)
    if (d/'atom.inp').exists() and (d/'atom.inp').read_text() != inp:
        raise ValueError(f'different probe already present in {d}')
    if not (d/'atom.out').exists() or 'ORCA TERMINATED NORMALLY' not in (d/'atom.out').read_text():
        if not exe:
            raise ValueError(f'no usable result for {d}')
        d.mkdir(parents=True, exist_ok=True)
        (d/'atom.inp').write_text(inp)
        with (d/'atom.out').open('w') as output:
            subprocess.run([exe, 'atom.inp'], stdout=output, stderr=subprocess.STDOUT,
                           cwd=d, check=True)
    return read(d)


def profile(ratios):
    # The leading finite-width error is proportional to the variance
    # 1/(4 alpha). Cancel it using the two independently integrated probes.
    scale = EXPONENTS[1] / EXPONENTS[0]
    values = (scale*ratios[1] - ratios[0]) / (scale-1)
    # Some fitted tails turn negative or are screened to zero. Keep
    # only the connected, positive branch. No per-element rescaling.
    stop = np.flatnonzero(values <= 0)
    if stop.size:
        values = values[:stop[0]]
    if (len(values) < 4 or not np.all(np.isfinite(values))
            or not np.all(np.diff(values) < 0) or values[-1] > 2e-6):
        raise ValueError('invalid radial probe profile')
    return [float(f'{x:.11g}') for x in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    exe = args.orca.resolve() if args.orca else None
    profiles = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {(z, g, a): pool.submit(sample, args.folder, exe, z, g, a)
                for z in range(1, 37) for g in range(GROUPS) for a in EXPONENTS}
        for z in range(1, 37):
            ratios = np.empty((2, len(RADII)))
            for g in range(GROUPS):
                for ia, a in enumerate(EXPONENTS):
                    ratios[ia, g::GROUPS] = jobs[z, g, a].result()[2:]
            profiles[str(z)] = profile(ratios)
    result = dict(source='ORCA 7.0.0 one-electron spin population ratios',
                  reference='H at 1.5 bohr', r_min=.018, r_max=18., offset=.08,
                  count=len(RADII), ratios=profiles)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
