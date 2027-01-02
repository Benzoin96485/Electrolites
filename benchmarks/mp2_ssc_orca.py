"""Native nuclear spin-spin controls for closed-shell HF and MP2."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import mp2_magnetizability_orca as base
from . import nmr

DATA = Path(__file__).with_name('data')/'mp2_ssc_orca7.json'


def inputs():
    for name, deck in base.inputs():
        if name.endswith('-london'):
            flags = ('PrintReducedCoupling true\n Nuclei = all H {ssall}'
                     '\n Nuclei = all O {ssall, ist=17}')
            deck = deck.replace(base.WATER, nmr.WATER)
            yield name[:-7], deck.replace('Magnetizability true', flags)


REFERENCES = {'all': 'hf', **base.REFERENCES}
COUPLINGS = ('dso', 'pso', 'fc', 'sd', 'fc_sd')


def extract(root):
    """Check the frozen-core error even when the process returns success."""
    data = {}
    for name, deck in inputs():
        path = root/name
        raw = (path/'calc.out').read_text()
        if (path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in raw:
            raise ValueError(f'wrong program or input in {path}')
        normal = 'ORCA TERMINATED NORMALLY' in raw
        code = int((path/'status').read_text())
        row = dict(input=deck, normal=normal, status=code)
        if name == 'mp2':
            if normal or base.CORE_REJECT not in raw or 'NUCLEUS A = ' in raw:
                raise ValueError(f'missing diagnostic for {name}')
            row['diagnostic'] = base.CORE_REJECT
        else:
            parsed = nmr.extract(path)
            if code or len(parsed.get('K', [])) != 3:
                raise ValueError(f'incomplete property request in {path}')
            row.update(energy=parsed['energy'], K=parsed['K'])
        data[name] = row
    return data


def compare(data, *, gpu=False):
    from pyscf import gto
    from electrolites import mp2_ssc
    from .mp2_ri_vcd import ri

    for key, deck in inputs():
        if data[key]['input'] != deck:
            raise ValueError(f'stale data for {key}')
    m = gto.M(atom=nmr.WATER, basis='def2-svp', unit='Bohr', verbose=0)
    result = {}
    for method in ('exact', 'j', 'jk'):
        mf = ri.solve(m, method=method)
        ref = mf.to_gpu() if gpu else mf
        for key, which in REFERENCES.items():
            if which != REFERENCES[method]:
                continue
            row, control = data[key], data[which]
            pairs = [k['pair'] for k in row['K']]
            if pairs != [k['pair'] for k in control['K']]:
                raise ValueError('inconsistent pair order')
            opts = dict(frozen=0 if key.endswith('all') else 1,
                        auxbasis=None if key == 'all' else ri.PAIR)
            x = mp2_ssc.kernel(ref, pairs, **opts)
            out = dict(energy=float(abs(mf.e_tot+x['e_corr']-row['energy'])))
            diff = []
            for t in COUPLINGS:
                k = np.asarray([z[t] for z in row['K']])
                diff.append(k-[z[t] for z in control['K']])
                out[t] = ri.maximum(x['scf']['K'][t]-k)
                out[t+'_corr'] = ri.maximum(x['corr']['K'][t])
                if t == 'fc_sd':
                    out['fc_sd_plus_twice_native'] = ri.maximum(x['scf']['K'][t]+2*k)
            out['native_change'] = ri.maximum(np.asarray(diff))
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
