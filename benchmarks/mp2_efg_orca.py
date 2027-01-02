"""Independent ORCA 7.0.0 displaced-nucleus MP2 field gradients."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from . import mp2_magnetizability_orca as base
from .efg_hfc_grad import DIRECTION
from .mp2_magnetic import _table
from .mp2_rotation import MODELS, ri
from .nmr import WATER

DATA = Path(__file__).with_name('data')/'mp2_efg_orca7.json'
CASES = {'mp2': ('mp2', 1), 'all': ('mp2', 0), 'exact': ('ri-exact', 1),
         'j': ('ri-j', 1), 'jk': ('ri', 1), 'scs': ('scs', 1), 'sos': ('sos', 1)}
STEPS = (0., .01, -.01, .005, -.005)


def molecule():
    return gto.M(atom=WATER, unit='Bohr', basis='def2-svp', verbose=0)


def inputs():
    m = molecule()
    for name, (model, frozen) in CASES.items():
        _, _, os, ss = MODELS[model]
        kind = dict(scs='jk', sos='j').get(name, name)
        method = base.METHODS[kind]
        core = 'FrozenCore' if frozen else 'NoFrozenCore'
        scaled = f' DoSCS true PS {os:.15g} PT {ss:.15g}' if os != 1. else ''
        for n, step in enumerate(STEPS):
            xyz = m.atom_coords()+step*DIRECTION
            deck = [f'! {method} {core} ExtremeSCF NoSOSCF NoSym NoAutoStart def2-SVP Bohrs',
                    '%maxcore 1050', base.STRICT, '%method Z_Tol 1e-11 end',
                    f'%mp2 Density relaxed{scaled} end', '*xyz 0 1']
            deck.extend(f'{m.atom_symbol(i)} {x:.12f} {y:.12f} {z:.12f}'
                        for i, (x, y, z) in enumerate(xyz))
            deck.extend(['*', '%eprnmr', ' Nuclei = all O {fgrad, rho, ist=17}',
                         ' Nuclei = all H {fgrad, rho}', ' Tol 1e-10', 'end', ''])
            yield f'{name}-{n}', '\n'.join(deck)


def extract(root):
    """Save the last relaxed MP2 block for each displacement."""
    result = {}
    for name, deck in inputs():
        path = root/name
        text = (path/'calc.out').read_text()
        if ((path/'calc.inp').read_text() != deck or int((path/'status').read_text())
                or 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text):
            raise ValueError(f'incomplete calculation in {path}')
        prop = (path/'calc.property.txt').read_text()
        item = prop.split('$MP2_EFG_Tensor')[-1].split('$End')[0]
        if '"Relaxed density"' not in item:
            raise ValueError(f'missing relaxed MP2 result for {name}')
        atoms = re.findall(r'&NUC .*?\]\s+(\d+)', item)
        if atoms != ['0', '1', '2']:
            raise ValueError(f'unexpected atom order for {name}')
        v = [_table(block) for block in item.split('&V [')[1:]]
        q = [float(x) for x in re.findall(r'&QFAC .*?\]\s+(\S+)', item)]
        values = re.split(r'Level\s+: Relaxed density', text)[-1]

        def numbers(pattern):
            found = [float(x) for x in re.findall(pattern, values)]
            if len(found) != 3:
                raise ValueError(f'incomplete property {pattern} in {name}')
            return found

        rho = numbers(r'RHO\(0\)=\s*(\S+)')
        cq = numbers(r'e\*\*2qQ\s+=\s+(\S+) MHz')
        if np.shape(v) != (3, 3, 3) or len(q) != 3:
            raise ValueError(f'incomplete EFG record in {path}')
        result[name] = dict(input=deck, V=v, rho0=rho, Q=q, C_Q_MHz=cq)
    return result


def compare(data, *, gpu=False):
    from electrolites import efg_hfc, mp2_efg

    for name, deck in inputs():
        if deck != data[name]['input']:
            raise ValueError(f'stale data for {name}')
    result, refs = {}, {}
    for case, (model, frozen) in CASES.items():
        method, auxbasis, os, ss = MODELS[model]
        if method not in refs:
            mf = ri.solve(molecule(), method=method)
            refs[method] = mf.to_gpu() if gpu else mf
        rows = [data[f'{case}-{i}'] for i in range(len(STEPS))]
        quad = dict(enumerate(rows[0]['Q']))
        x = mp2_efg.gradients(refs[method], directions=DIRECTION, frozen=frozen,
                              auxbasis=auxbasis, c_os=os, c_ss=ss, quad_moments=quad)
        out = {}
        for key in ('V', 'rho0', 'C_Q_MHz'):
            y, p, q, u, v = (np.asarray(row[key]) for row in rows)
            first, second = (p-q)/(2*STEPS[1]), (u-v)/(2*STEPS[3])
            actual = np.asarray([row['d'+key][0] for row in x])
            out[key] = ri.maximum(np.asarray([row[key] for row in x])-y)
            out['d'+key] = ri.maximum(actual-(4*second-first)/3)
            out['step_'+key] = ri.maximum(actual-first)
        # Recover the factor from full-precision native EFG and signed Q.
        # Keep the rounded MHz output and a common conversion separately.
        vals = np.linalg.eigvalsh([row['V'] for row in rows])
        zz = np.take_along_axis(vals, np.argmax(abs(vals), axis=2)[..., None], axis=2)[..., 0]
        raw = zz*np.asarray([row['Q'] for row in rows])
        cq = np.asarray([row['C_Q_MHz'] for row in rows])
        implied = cq[:, 0]/raw[:, 0]
        out['implied_min'] = float(implied.min())
        out['implied_max'] = float(implied.max())
        out['native_factor'] = ri.maximum(cq-234.965*raw)
        y, p, q, u, v = raw*efg_hfc.AU_BARN_TO_MHZ
        ref = (4*(u-v)/(2*STEPS[3])-(p-q)/(2*STEPS[1]))/3
        out['same_factor'] = ri.maximum(np.asarray([z['C_Q_MHz'] for z in x])-y)
        out['same_factor_slope'] = ri.maximum(np.asarray([z['dC_Q_MHz'][0] for z in x])-ref)
        result[case] = out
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
