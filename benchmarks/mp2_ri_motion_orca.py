"""Matched RI-MP2 density, field and vibrational controls with separate J/K fits."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from . import mp2_density_motion_orca as nuclear
from . import mp2_spatial_raman_orca as raman

DATA = Path(__file__).with_name('data')/'mp2_ri_motion_orca7.json'
PAIR = 'def2-svp-ri'
METHODS = {'exact': 'NoRI', 'jk': 'RIJK def2/JK', 'j': 'RIJONX def2/J'}
SYSTEMS = {'exact': ('water_fc', 'heh'), 'jk': ('water_fc', 'co'), 'j': ('water_fc', 'h2co')}


def solve(mol, *, method, seed=None, hcore=None):
    from pyscf import scf

    from .mp2_vcd import TightDIIS

    mf = scf.RHF(mol)
    if method in ('j', 'jk'):
        mf = mf.density_fit('def2-universal-'+method+'fit', only_dfj=method == 'j')
    elif method != 'exact':
        raise ValueError(method)
    mf.DIIS = TightDIIS
    mf.direct_scf = False
    mf.chkfile = None
    if hcore is not None:
        mf.get_hcore = lambda *args: hcore
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-14, 1.e-11, 150
    mf.kernel(dm0=seed)
    del mf.DIIS
    if not mf.converged:
        raise RuntimeError('unconverged RHF')
    return mf


def geometry(key, kind, k, *, method, study):
    mol, deck = study.geometry(key, kind, k)
    return mol, deck.replace('MP2 NoRI', f'RI-MP2 {METHODS[method]} def2-SVP/C')


def cases():
    for method, names in SYSTEMS.items():
        yield method, 'motion', nuclear, names
        yield method, 'raman', raman, names[:1]


def runs(folder, exe, workers, *, groups=cases, make_input=geometry):
    results = {}
    for method, label, study, names in groups():
        sub = folder/f'{method}-{label}'
        options = dict(stencil=study.steps,
                       make_input=partial(make_input, method=method, study=study))
        if exe is not None:
            nuclear.generate(sub, exe.resolve(), workers, cases=names, **options)
        with ThreadPoolExecutor(workers) as pool:
            data = pool.map(partial(nuclear.extract, sub, **options), names)
            results[f'{method}-{label}'] = dict(zip(names, data, strict=True))
        print('checked', method, label, names, flush=True)
    return results


def compare(key, records, method, study, gpu=False, corr=False):
    return study.compare(key, records, gpu, corr, auxbasis=PAIR,
                         solver=partial(solve, method=method),
                         make_input=partial(geometry, method=method, study=study))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--correlation-only', action='store_true')
    args = p.parse_args()
    if (args.run or args.save) and not args.folder:
        p.error('specify a scratch --folder')
    if args.folder:
        records = runs(args.folder, args.run, args.workers)
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for method, label, study, names in cases():
        for name in names:
            record = records[f'{method}-{label}'][name]
            result = compare(name, record, method, study, args.gpu, args.correlation_only)
            print(json.dumps(dict(method=method, group=label, **result), allow_nan=False), flush=True)
