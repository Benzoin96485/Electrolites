"""Solvated NMR and the effect of ghost spheres on NICS in ORCA 7.

    python -m benchmarks.nmr_pcm --write-inputs DIR
    python -m benchmarks.nmr_pcm --collect DIR
    python -m benchmarks.nmr_pcm water-hf nh2-pbe0 benzene-pbe0
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from benchmarks import nmr
from electrolites import td_point_potential
from electrolites import nmr as response

DATA = Path(__file__).with_name('data')/'nmr_pcm_orca7.json'


def deck(name):
    base = nmr.deck(name).replace('shift, ssall', 'shift')
    return base.replace(' Bohrs\n', ' Bohrs CPCM(Water)\n%cpcm num_leb 110 end\n')


def decks():
    for name in nmr.CASES:
        text = deck(name)
        yield name, text
        if name.startswith('benzene'):
            yield name+'-bare', re.sub(r'^H:.*\n', '', text, flags=re.M)
            yield name+'-center', re.sub(r'^H: 0.0 0.0 1\..*\n', '', text, flags=re.M)
            for radius in ('0.01', '0.0001'):
                args = f'AtomRadii(12,{radius}) AtomRadii(13,{radius})'
                yield name+'-'+radius, text.replace('num_leb 110', f'num_leb 110 {args}')


def folder(work, label):
    return work/('native' if label in nmr.CASES else 'controls')/label


def read(path, text):
    row = nmr.extract(path)
    out = (path/'calc.out').read_text()
    row['points'] = int(re.search(r'Cavity surface points\s+\.\.\.\s+(\d+)', out)[1])
    row['dielectric'] = float(re.search(r'CPCM Dielectric\s+:\s+(\S+)', out)[1])
    xyz = text.split('* xyz ', 1)[1].split('\n*', 1)[0]
    count = len(xyz.splitlines())-1
    if row['input'] != text or any(np.shape(row[k]) != (count, 3, 3) for k in ('dia', 'para')):
        raise ValueError(f'unexpected input or shielding count in {path}')
    return row


def solve(name, gpu=False, point=True):
    base = nmr.driver(name, gpu)
    if point:
        mf = td_point_potential.attach(base, width_table='jpcb2005', switch_cutoff=1.e-7)
    else:
        mf = base.PCM()
        mf.with_solvent.set(lebedev_order=17, eps=80.151)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-7, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'C-PCM SCF failed for {name}')
    return mf


def compare(name, cases, gpu=False, point=True):
    mf = solve(name, gpu, point)
    ref = cases[name]
    points = len(mf.with_solvent.surface['grid_coords'])
    result = dict(points=points, orca_points=ref['points'])
    if point and points != cases.get(name+'-bare', ref)['points']:
        raise ValueError(f'unexpected number of surface points for {name}')
    if not name.startswith('benzene'):
        result.update(nmr.compare(name, ref, mf=mf))
        return result
    # Compute each tensor without adding any atom or basis function. The
    # coordinates of the two probes are defined by the original NICS decks.
    positions = np.zeros((len(nmr.HEIGHTS), 3))
    positions[:, 2] = np.array(nmr.HEIGHTS)/.52917721092
    sites = np.concatenate((mf.mol.atom_coords(), positions))
    values = response.shielding(mf, points=sites)['total']
    ring = response.nics(mf, range(6), nmr.HEIGHTS)
    result['nics'] = dict(iso=ring['iso'].tolist(), zz=ring['zz'].tolist())
    result['point_error'] = float(abs(ring['tensor']+values[-2:]).max())
    for suffix in ('', '-bare', '-center', '-0.01', '-0.0001'):
        native = cases[name+suffix]
        tensor = np.add(native['dia'], native['para'])
        error = abs(values[:len(tensor)]-tensor)
        row = dict(points=native['points'], energy=float(mf.e_tot-native['energy']),
                   dielectric=float(mf.scf_summary['e_solvent']-native['dielectric']),
                   nuclei=float(error[:12].max()))
        if len(tensor) > 12:
            row.update(probes=float(error[12:].max()), zz=(-tensor[12:, 2, 2]).tolist())
        result[suffix[1:] or 'standard'] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--write-inputs', type=Path)
    g.add_argument('--collect', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--gaussian', action='store_true')
    p.add_argument('cases', nargs='*', help=', '.join(nmr.CASES))
    args = p.parse_args()
    if args.write_inputs:
        for label, text in decks():
            path = folder(args.write_inputs, label)
            path.mkdir(parents=True, exist_ok=True)
            (path/'calc.inp').write_text(text)
        return
    if args.collect:
        rows = {key: read(folder(args.collect, key), text) for key, text in decks()}
        DATA.write_text(json.dumps(dict(version='ORCA 7.0.0', cases=rows), indent=1)+'\n')
        return
    rows = json.loads(DATA.read_text())['cases']
    for name in args.cases or nmr.CASES:
        if name not in nmr.CASES:
            p.error(f'unknown case {name}')
        print(name, json.dumps(compare(name, rows, args.gpu, not args.gaussian)), flush=True)


if __name__ == '__main__':
    main()
