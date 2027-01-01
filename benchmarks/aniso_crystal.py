"""Replay Cartesian ORCA 7 axes and independently convert them to dummy sites.

python -m benchmarks.aniso_crystal
python -m benchmarks.aniso_crystal --collect DIR STEM

In DIR/off and DIR/on retain STEM.inp, .out, .CASSCF.anisofile for the
two runs. Collection prints a JSON record. The fractional reference uses
a reciprocal basis, since the native ABCC run failed before this output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import ITO, model, numbers, read_datafile
from electrolites import aniso

DATA = ITO.with_name('aniso_crystal_orca7.json')


def cartesian(path):
    """Read the last three columns (lab frame) of the g and D tables."""
    results = {}
    for line in path.read_text().splitlines():
        if re.match(r' [gD][XYZxyz] = +\S+ \| [XYZ][ma] \|', line):
            row = numbers(line)
            results.setdefault(line[1], []).append([row[0], *row[-3:]])
    if 'g' not in results or any(len(rows) != 3 for rows in results.values()):
        raise ValueError('expected one multiplet with complete Cartesian tables')
    return results


def collect(root, stem):
    """Check that the pair differs only in the two ABCC lines."""
    off, on = (Path(root) / flag / stem for flag in ('off', 'on'))
    text = on.with_suffix('.inp').read_text()
    control = re.sub(r'^ *ABCC_(?:abc|center) .*\n', '', text, flags=re.M)
    if control != off.with_suffix('.inp').read_text():
        raise ValueError('inputs differ outside the ABCC block')
    a, b = (p.with_suffix('.CASSCF.anisofile') for p in (off, on))
    if a.read_bytes() != b.read_bytes():
        raise ValueError('different electronic structure files')
    params = [list(map(float, re.search(rf'ABCC_{key} (.*)', text)[1].split(',')))
              for key in ('abc', 'center')]
    n = int(re.search(r'MLTP\s+(\d+)', text)[1])
    out = off.with_suffix('.out')
    if not re.search(r'SINGLE_ANISO ENDED +OK', out.read_text()):
        raise ValueError('control calculation did not finish')
    return dict(input=text, sha256=hashlib.sha256(a.read_bytes()).hexdigest(),
                cell=params[0], center=params[1], model=read_datafile(a, n),
                cartesian=cartesian(out))


def reciprocal(params):
    """Construct direct vectors by trigonometry, then their reciprocal rows."""
    a, b, c = params[:3]
    alpha, beta, gamma = np.radians(params[3:])
    x = c*np.cos(beta)
    y = (c*np.cos(alpha) - x*np.cos(gamma))/np.sin(gamma)
    u = np.array([a, 0., 0.])
    v = np.array([b*np.cos(gamma), b*np.sin(gamma), 0.])
    w = np.array([x, y, np.sqrt(c*c-x*x-y*y)])
    return np.array([np.cross(v, w), np.cross(w, u), np.cross(u, v)]) / (u @ np.cross(v, w))


def compare(record):
    """Maximum absolute errors, with site signs aligned only for resolved axes."""
    block = record['model']
    if block == ITO.name:
        block = json.loads(ITO.read_text())
    p = aniso.pseudospin(model(block), 0, len(block['energies_cm']))
    center = np.array(record['center'])
    inverse = reciprocal(record['cell'])
    errors = {}
    for key, rows in record['cartesian'].items():
        obj = p if key == 'g' else p.zfs()
        out = aniso.crystal_axes(obj, record['cell'], center)
        if not out.resolved.all():
            raise ValueError('the archived comparison needs resolved lines')
        i = np.argsort(out.values)
        table = np.array(sorted(rows))
        ref = table[:, 1:].T
        signs = np.sign(np.sum(out.cartesian[:, i] * ref, axis=0))
        if np.any(signs == 0):
            raise ValueError('orthogonal reference axes')
        sites = center[:, None] + inverse @ (ref * signs)
        errors[key] = {
            'main value': np.max(abs(out.values[i] - table[:, 0])),
            'Cartesian': np.max(abs(out.cartesian[:, i] - ref*signs)),
            'site from rounded Cartesian': np.max(abs(out.positive[:, i] - sites)),
            'site from full precision': np.max(abs(out.positive - center[:, None]
                                                   - inverse @ out.cartesian)),
        }
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', nargs=2, metavar=('DIR', 'STEM'))
    args = parser.parse_args()
    if args.collect:
        print(json.dumps(collect(*args.collect), indent=2))
        return
    for name, record in json.loads(DATA.read_text()).items():
        for key, errors in compare(record).items():
            print(name, key, ', '.join(f'{k} {v:.5g}' for k, v in errors.items()))


if __name__ == '__main__':
    main()
