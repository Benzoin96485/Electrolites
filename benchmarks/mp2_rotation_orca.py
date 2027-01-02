"""Spin-rotation and shielding controls for native HF and MP2 response requests."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from . import mp2_magnetizability_orca as base

DATA = Path(__file__).with_name('data')/'mp2_rotation_orca7.json'
MASS = [15.99491461957, 1.00782503223, 1.00782503223]


def inputs():
    for key, deck in base.inputs():
        if key.endswith('-london'):
            rows = 'Nuclei = all H {srot, shift}\n Nuclei = all O {srot, shift, ist=17}'
            yield key[:-7], deck.replace('Bohrs', 'Bohrs Mass2016').replace(
                'Magnetizability true', rows)


REJECT = 'Canonical MP2-level NMR chemical shifts with GIAOs are not available'


def extract(root):
    """Read each complete method block, keeping the leading SCF calculation."""
    from .magnetizability import _rows

    data = {}
    for name, deck in inputs():
        path = root/name
        text = (path/'calc.out').read_text()
        if (path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text:
            raise ValueError(f'input or version mismatch in {path}')
        code = int((path/'status').read_text())
        normal = 'ORCA TERMINATED NORMALLY' in text
        row = dict(input=deck, status=code, normal=normal)
        if name in ('mp2', 'all'):
            if code != 25 or normal or REJECT not in text:
                raise ValueError(f'expected conventional MP2 rejection in {path}')
            row['diagnostic'] = REJECT
        else:
            if code or not normal:
                raise ValueError(f'incomplete property request in {path}')
            row['energy'] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
            blocks = text.split('CHEMICAL SHIELDINGS (ppm)')[1:]
            keys = ['SCF'] if name.startswith('hf') else ['SCF', 'unrelaxed', 'MP2']
            if len(blocks) != len(keys):
                raise ValueError(f'unexpected number of property blocks in {path}')
            for method, section in zip(keys, blocks, strict=True):
                lines = section.splitlines()
                label = 'SCF' if method == 'SCF' else 'MP2'
                if re.search(r'Method\s+: (\w+)', section)[1] != label:
                    raise ValueError(f'wrong shielding method in {path}')
                if label == 'MP2':
                    level = 'Unrelaxed' if method == 'unrelaxed' else 'Relaxed'
                    if re.search(r'Level\s+: (\w+) density', section)[1] != level:
                        raise ValueError(f'wrong shielding level in {path}')
                out = {}
                for title, key in [('Total shielding tensor', 'shielding'),
                                   ('Nuclear contribution to the spin-r', 'nuclear'),
                                   ('Electronic contribution to the spin-r', 'electronic')]:
                    terms = {}
                    for i, line in enumerate(lines):
                        match = re.match(r'\s*Nucleus\s+(\d+)[A-Z]', line)
                        if match:
                            atom = int(match[1])
                        if line.startswith(title):
                            terms[atom] = _rows(lines, i+1)
                    if sorted(terms) != [0, 1, 2]:
                        raise ValueError(f'missing {key} in {path}')
                    out[key] = [terms[j] for j in range(3)]
                row[method] = out
        data[name] = row
    return data


def compare(data, *, gpu=False):
    """Measure both moment-first and transposed electronic conversion."""
    from pyscf import gto
    from electrolites import magnetizability as hf, mp2_rotation as rot
    from .mp2_ri_vcd import ri

    m = gto.M(atom=base.WATER, unit='Bohr', basis='def2-svp', verbose=0)
    result = {}
    inverse = hf._inertia(m, MASS)[2]
    for name, deck in inputs():
        row = data[name]
        if row['input'] != deck:
            raise ValueError(f'stale data for {name}')
        if not row['normal']:
            continue
        method = {'hfj': 'j', 'hfjk': 'jk', 'dedicated': 'jk'}.get(name, name)
        if method not in ('j', 'jk'):
            method = 'exact'
        mf = ri.solve(m, method=method)
        coeff = 0. if name.startswith('hf') else 1.
        opts = dict(frozen=0 if name == 'riall' else 1, auxbasis=ri.PAIR, c_os=coeff, c_ss=coeff)
        s = rot.spin_rotation(mf.to_gpu() if gpu else mf, mass=MASS, **opts)
        target = row['SCF' if name.startswith('hf') else 'MP2']
        # ORCA prints M = -C and puts the applied field first in shielding.
        # Probe the opposite contraction by undoing the inertia and transposing.
        el = s['electronic']
        other = (el @ np.linalg.inv(inverse)).swapaxes(1, 2) @ inverse
        err = el+target['electronic']
        result[name] = dict(
            energy=float(abs(mf.e_tot+s['e_corr']-row['energy'])),
            shielding=ri.maximum(s['shielding'].swapaxes(1, 2)-target['shielding']),
            scf=ri.maximum(s['shielding_scf'].swapaxes(1, 2)-row['SCF']['shielding']),
            nuclear=ri.maximum(s['nuclear']+target['nuclear']),
            electronic=ri.maximum(err),
            isotropic=ri.maximum(np.trace(err, axis1=1, axis2=2)/3),
            transposed=ri.maximum(other+target['electronic']))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--save', type=Path)
    args = p.parse_args()
    if (args.run or args.save) and not args.folder:
        p.error('--folder is required with --run or --save')
    if args.run:
        base.generate(args.folder, args.run, args.workers, cases=inputs)
    records = extract(args.folder) if args.folder else json.loads(DATA.read_text())
    errors = compare(records, gpu=args.gpu)
    if args.save:
        args.save.write_text(json.dumps(records, separators=(',', ':'), allow_nan=False)
                             .replace('},', '},\n')+'\n')
    print(json.dumps(errors, indent=2, allow_nan=False))
