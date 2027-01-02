"""MP2 energy atomic polar tensors from ORCA 7 relaxed dipoles and field gradients."""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from electrolites import mp2_ir

from . import mp2_ri_raman_orca as raman
from . import mp2_scaled_motion_orca as scaled
from .mp2_density_motion import _weights
from .mp2_density_motion_orca import system
from .mp2_ri_motion import maximum, solve

DATA = Path(__file__).with_name('data')/'mp2_ir_orca7.json'
CASES = [(model, 'water_fc') for model in raman.MODELS]+[('ri', 'heh'), ('sos', 'co')]
STEP = .002


def inputs(model, key):
    if model == 'ri':
        mol, base = raman.ri.geometry(key, 'base', 0, method='jk', study=raman.study)
    else:
        mol, base = scaled.geometry(key, 'base', 0, method=model, study=raman.study)
    head, xyz = base.split('*xyz ')
    charge = xyz.splitlines()[0]
    for j in range(3*mol.natm):
        for k in (-2, -1, 1, 2):
            pos = mol.atom_coords().copy()
            pos[j//3, j%3] += k*STEP
            atoms = '\n'.join(mol.atom_symbol(i)+' '+' '.join(f'{x:.14f}' for x in r)
                              for i, r in enumerate(pos))
            yield f'{j}-{k}', f'{head}*xyz {charge}\n{atoms}\n*\n'


def _extract(path, expected):
    text = (path/'calc.out').read_text()
    if ((path/'calc.inp').read_text() != expected or 'Program Version 7.0.0' not in text
            or 'ORCA TERMINATED NORMALLY' not in text):
        raise ValueError(f'incorrect ORCA run {path}')
    printed = np.array([r.split() for r in re.findall(r'Total Dipole Moment\s+:([^\n]+)', text)],
                       dtype=float)
    props = (path/'calc.property.txt').read_text()
    row = {}
    for method, level, name in [('SCF', 'Relaxed', 'hf'), ('MP2', 'Unrelaxed', 'unrelaxed'),
                                ('MP2', 'Relaxed', 'relaxed')]:
        blocks = [b.split('$End')[0] for b in props.split('$'+method+'_Dipole_Moment\n')[1:]]
        block, = [b for b in blocks if f'"{method}"' in b and f'"{level} density"' in b]
        lines = block.split('&dipoleTotal ')[1].splitlines()[3:6]
        row[name] = [float(line.split()[1]) for line in lines]
    values = np.array(list(row.values()))
    if values.shape != (3, 3) or not np.isfinite(values).all():
        raise ValueError(f'missing native dipoles in {path}')
    np.testing.assert_allclose(printed, values, atol=5.1e-10, rtol=0.)
    return dict(input=expected, **row)


def runs(root, exe, workers):
    def run(args):
        case, name, expected = args
        path = root/case/name
        if exe:
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(expected)
            with (path/'calc.out').open('w') as stream:
                subprocess.run([str(exe.resolve()), 'calc.inp'], cwd=path, timeout=600,
                               check=True, stdout=stream, stderr=subprocess.STDOUT)
        return name, _extract(path, expected)

    records = {}
    with ThreadPoolExecutor(workers) as pool:
        for model, key in CASES:
            case = model+'-'+key
            records[case] = dict(pool.map(run, ((case, *item) for item in inputs(model, key))))
            print('checked', case, len(records[case]), flush=True)
    return records


def compare(records, model, key, gpu=False):
    method, auxbasis, os, ss = raman.MODELS[model]
    m, frozen, _ = system(key)
    decks = dict(inputs(model, key))
    if records.keys() != decks.keys():
        raise ValueError('incomplete dipole scan')
    for name, inp in decks.items():
        row = records[name]
        if row['input'] != inp or any(np.shape(row[k]) != (3,) or not np.isfinite(row[k]).all()
                                      for k in ('hf', 'relaxed', 'unrelaxed')):
            raise ValueError('invalid native record')
    mf = solve(m, method=method)
    result = mp2_ir.kernel(mf.to_gpu() if gpu else mf, frozen=frozen, auxbasis=auxbasis,
                           c_os=os, c_ss=ss)

    def derivative(label):
        values = np.array([[records[f'{j}-{k}'][label] for k in (-2, -1, 1, 2)]
                           for j in range(3*m.natm)])
        d = np.einsum('k,jkx->jx', [1., -8., 8., -1.], values)/(12*STEP)
        return d.reshape(m.natm, 3, 3)

    hf, relaxed, unrelaxed = [derivative(k) for k in ('hf', 'relaxed', 'unrelaxed')]
    ref = mp2_ir.modes(m, result['hessian'], relaxed)
    summary = dict(model=model, case=key, gpu=gpu, apt=maximum(result['apt']-relaxed),
                   hf=maximum(result['apt_hf']-hf), corr=maximum(result['apt_corr']-(relaxed-hf)),
                   unrelaxed=maximum(unrelaxed-relaxed), translation=result['translation_error'],
                   rotation=result['rotation_error'], intensity=maximum(
                       result['ir_intensity']-ref['ir_intensity']))
    if key == 'water_fc':
        # An independent differentiation order, on an existing gradient archive.
        data = json.loads(raman.DATA.read_text())[model]
        expected = dict(raman.inputs(model))
        apt = []
        for i in range(3):
            stencil = [f'field{i}-{k}' if k else 'zero' for k in range(-4, 5)]
            if any(expected[tag] != data[tag]['input'] for tag in stencil):
                raise ValueError('changed field gradients')
            g = np.array([data[tag]['gradient'] for tag in stencil])
            apt.append(-_weights(4, 1) @ (g-g[4])/raman.cubic.H)
        field = np.stack(apt, axis=1).reshape(m.natm, 3, 3)
        summary['field'] = maximum(field-result['apt'])
        if method == 'jk':
            from .mp2_ir import by_field
            probe = by_field(mf, frozen, auxbasis, os, ss, bare_exact=True)
            summary['field_probe'] = maximum(field-probe)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if (args.run or args.save) and not args.folder:
        p.error('specify a scratch --folder')
    if args.folder:
        records = runs(args.folder, args.run, args.workers)
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for model, key in CASES:
        result = compare(records[model+'-'+key], model, key, args.gpu)
        print(json.dumps(result, allow_nan=False), flush=True)
