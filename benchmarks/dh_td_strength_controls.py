"""Diagnostic ORCA 7.0.0 origin, rotation and grid variations for spectra.

The z-component diagnostic below is empirical. No production strength
uses it. Use --ops to test the same expression on independent OPS data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf.data.nist import ALPHA

from . import dh_td_strength_orca as archive
from electrolites import dh_td_strength


def inputs(cases):
    from scipy.spatial.transform import Rotation
    origins = ('0.0,0.0,0.0', '0.7,-0.9,0.6', '0.0,0.0,0.6', '0.0,0.6,0.0', '0.6,0.0,0.0')
    angles = ((90, 0, 0), (0, 90, 0), (0, 0, 90), (30, 45, 60), (60, 35, 95))
    for key in ('peroxide_rhf', 'weak_planar'):
        text = cases[key]['input']
        block, atoms = text.split('* xyz 0 1\n')
        for i, xyz in enumerate(origins):
            t = block + f'%elprop\n  Origin {xyz}\nend\n* xyz 0 1\n' + atoms
            yield key, f'o{i}', t
            if i < 2:
                yield key, f'p{i}', archive.parent(t)
        for i, angle in enumerate(angles):
            rotation = Rotation.from_euler('xyz', angle, degrees=True)
            geometry = ''
            for atom in atoms.splitlines()[:-1]:
                symbol, *p = atom.split()
                xyz = rotation.apply(list(map(float, p)))
                geometry += symbol + ' ' + ' '.join(f'{x:.12f}' for x in xyz) + '\n'
            yield key, f'r{i}', block + '* xyz 0 1\n' + geometry + '*\n'
    for key in ('rks_h2co_WB2PLYP_tda', 'rks_h2co_B2PLYP_td', 'rks_water_WB2PLYP_td',
                'uks_ch2_B2PLYP_td', 'peroxide_uks-tda'):
        for radial in (8, 9):
            for part in ('scf', 'td', 'both'):
                text = cases[key]['input']
                if part != 'td':
                    text = text.replace('  IntAcc 7', f'  IntAcc {radial}')
                if part != 'scf':
                    text = text.replace('  IntAccXC 7', f'  IntAccXC {radial}')
                yield key, f'{part}{radial}', text


def interference(target, result):
    """Compare only the signed interference. This removes the leading dipole."""
    e = result['energy']
    d, p = result['dipole'][:, 2], result['velocity'][:, 2]
    q = result['quadrupole_length'][:, 2, 2]
    difference = (np.subtract(target['f_second_velocity'], target['f_combined_velocity'])
                  - (result['f_second_velocity'] - result['f_combined_velocity']))
    diagnostic = 2*ALPHA**2*e*p*(2*d-q)/45
    return dict(difference=difference.tolist(), diagnostic=diagnostic.tolist(),
                remaining=(difference-diagnostic).tolist())


def ops_controls(names):
    from . import ops
    groups = {}
    for name in names or ops.CASES:
        spec = ops.CASES[name]
        key = spec['input'].split('* xyz ')[1], spec['xc']
        groups.setdefault(key, []).append(name)
    for group in groups.values():
        mf = ops.build_reference(ops.CASES[group[0]])
        for name in group:
            spec = ops.CASES[name]
            result = ops.calculate(mf, spec)
            yield dict(case=name, **interference(spec, result))


def controls(root, *, generate=False, names=()):
    cases = json.loads(archive.ARCHIVE.read_text())['cases']
    for key, suffix, text in inputs(cases):
        name = f'{key}_{suffix}'
        if names and name not in names:
            continue
        folder = root/name
        if generate:
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(text)
            continue
        y = archive.read(folder, text)
        kind = 'parent' if suffix.startswith('p') else 'corrected'
        reference = cases[key][kind]
        row = dict(case=name, changes=archive._errors(reference, y))
        if key in ('peroxide_rhf', 'weak_planar'):
            origin = 'mass'
            if '  Origin ' in text:
                coords = text.split('  Origin ')[1].splitlines()[0]
                origin = np.array(list(map(float, coords.split(','))))/archive.BOHR
            mf = archive.build(archive.molecule(text))
            td = archive.solve(mf, nroots=5)
            r = dh_td_strength.analyze(td, auxbasis=archive.AUX, origin=origin, semiclassical=True)
            if kind == 'parent':
                r = r['parent']
            # These RHF controls have five singlets followed by five dark triplets.
            singlets = {k: v[:5] for k, v in y.items() if isinstance(v, list)}
            row.update(**interference(singlets, r), errors=archive._errors(singlets, r),
                       orca=y['f_second_velocity'][:5], calculated=r['f_second_velocity'].tolist())
        yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument('--ops', action='store_true')
    dest.add_argument('--write', type=Path)
    dest.add_argument('--collect', type=Path)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    rows = ops_controls(args.cases) if args.ops else controls(
        args.write or args.collect, generate=bool(args.write), names=args.cases)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)
