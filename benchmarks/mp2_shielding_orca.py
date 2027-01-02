"""Compare relaxed common and London MP2 shielding with native program output."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from . import mp2_magnetizability_orca as base
from .mp2_magnetic import _table
from .mp2_rotation_orca import REJECT

DATA = Path(__file__).with_name('data')/'mp2_shielding_orca7.json'


def inputs():
    for key, deck in base.inputs():
        rows = 'Nuclei = all H {shift}\n Nuclei = all O {shift, ist=17}'
        yield key, deck.replace('Magnetizability true', rows)


CORE = 'Canonical MP2-level NMR chemical shifts with frozen core are currently not available'
ERRORS = {'mp2-common': CORE, 'mp2-london': REJECT, 'all-london': REJECT}


def extract(root):
    """Retain SCF and the final relaxed density, preserving native property order."""
    data = {}
    for key, deck in inputs():
        path = root/key
        raw = (path/'calc.out').read_text()
        code = int((path/'status').read_text())
        if (path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in raw:
            raise ValueError(f'wrong input or program in {path}')
        normal = 'ORCA TERMINATED NORMALLY' in raw
        row = dict(input=deck, status=code, normal=normal)
        if key in ERRORS:
            if code != 25 or normal or ERRORS[key] not in raw:
                raise ValueError(f'unexpected response to {key}')
            row['diagnostic'] = ERRORS[key]
        else:
            if not normal or code:
                raise ValueError(f'incomplete calculation in {path}')
            row['energy'] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', raw)[-1])
            prop = (path/'calc.property.txt').read_text()
            if key.endswith('-common'):
                pos = re.findall(r'Position of magnetic origin +\.\.\. +([-\d. ]+)\n', raw)[-1]
                row['origin'] = list(map(float, pos.split()))
            for name in (['SCF'] if key.startswith('hf') else ['SCF', 'MP2']):
                blocks = prop.split(f'${name}_Chemical_Shift')[1:]
                block = blocks[-1].split('$End')[0]
                if name == 'MP2' and '"Relaxed density"' not in block:
                    raise ValueError(f'missing relaxed result for {key}')
                order = re.findall(r'&NUC .*?\] (\d+) ', block)
                if sorted(order) != ['0', '1', '2']:
                    raise ValueError(f'wrong atom order for {key}')
                item = dict(atoms=list(map(int, order)))
                for label, part in [('SDSO', 'dia'), ('SPSO', 'para'), ('STot', 'total')]:
                    entries = [_table(x) for x in block.split('&'+label+' [')[1:]]
                    if np.shape(entries) != (3, 3, 3):
                        raise ValueError(f'missing {label} in {path}')
                    item[part] = entries
                row[name] = item
        data[key] = row
    return data


def compare(data, *, gpu=False):
    from pyscf import gto
    from electrolites import mp2_shielding
    from .mp2_ri_vcd import ri

    m = gto.M(atom=base.WATER, unit='Bohr', basis='def2-svp', verbose=0)
    result, refs = {}, {}
    for key, deck in inputs():
        row = data[key]
        if row['input'] != deck:
            raise ValueError(f'stale data for {key}')
        if not row['normal']:
            continue
        name, gauge = key.split('-')
        method = {'hfj': 'j', 'hfjk': 'jk', 'dedicated': 'jk'}.get(name, name)
        if method not in ('j', 'jk'):
            method = 'exact'
        if method not in refs:
            mf = ri.solve(m, method=method)
            refs[method] = mf.to_gpu() if gpu else mf
        weight = float(not name.startswith('hf'))
        opts = dict(frozen=0 if name.endswith('all') else 1, c_os=weight, c_ss=weight,
                    auxbasis=None if name == 'all' else ri.PAIR,
                    origin='nuclear' if gauge == 'common' else 'giao')
        x = mp2_shielding.kernel(refs[method], **opts)
        out = dict(energy=float(abs(x['e_tot']-row['energy'])))
        if x['origin'] is not None:
            out['origin'] = ri.maximum(x['origin']-row['origin'])
        for level, prefix in [('SCF', 'scf_'), ('MP2', '')]:
            if level not in row:
                continue
            ref = row[level]
            order = ref['atoms']
            d, p, t = (np.array(ref[k]) for k in ('dia', 'para', 'total'))
            dia, para = x[prefix+'dia'][order], x[prefix+'para'][order]
            out[prefix+'dia'] = ri.maximum(dia-d)
            out[prefix+'para'] = ri.maximum(para-p)
            out[prefix+'total'] = ri.maximum(dia+para-t)
            out[prefix+'sum'] = ri.maximum(d+p-t)
            out[prefix+'transposed_dia'] = ri.maximum(dia.swapaxes(1, 2)-d)
            out[prefix+'transposed_total'] = ri.maximum(dia.swapaxes(1, 2)+para-t)
        result[key] = out
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path)
    cli.add_argument('--folder', type=Path)
    cli.add_argument('--save', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    if (args.run or args.save) and not args.folder:
        cli.error('--folder is required with --run or --save')
    if args.run:
        base.generate(args.folder, args.run, args.workers, cases=inputs)
    records = extract(args.folder) if args.folder else json.loads(DATA.read_text())
    errors = compare(records, gpu=args.gpu)
    if args.save:
        args.save.write_text(json.dumps(records, separators=(',', ':'), allow_nan=False)
                             .replace('},', '},\n')+'\n')
    print(json.dumps(errors, indent=2, allow_nan=False))
