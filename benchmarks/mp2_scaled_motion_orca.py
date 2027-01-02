"""Spin-resolved native MP2 density, field, Raman and hyper-Raman probes."""
import argparse
import json
from functools import partial
from pathlib import Path

from . import mp2_density_motion_orca as nuclear
from . import mp2_ri_motion_orca as ri
from . import mp2_spatial_raman_orca as raman

DATA = Path(__file__).with_name('data')/'mp2_scaled_motion_orca7.json'
MODELS = {
    # (SCF fit, MP2 fit, opposite-spin weight, same-spin weight)
    'canonical': ('exact', None, 1.2, 1/3),
    'scs': ('jk', ri.PAIR, 1.2, 1/3),
    'os': ('exact', ri.PAIR, 1., 0.),
    'ss': ('exact', ri.PAIR, 0., 1.),
    'sos': ('j', ri.PAIR, 1.3, 0.),
}


def cases():
    for method in MODELS:
        if method == 'sos':
            yield method, 'motion', nuclear, ('co',)
        else:
            yield method, 'motion', nuclear, ('water_fc',)
            yield method, 'raman', raman, ('water_fc',)


def geometry(key, kind, k, *, method, study):
    scf, auxbasis, os_weight, ss_weight = MODELS[method]
    if auxbasis is None:
        m, deck = study.geometry(key, kind, k)
    else:
        m, deck = ri.geometry(key, kind, k, method=scf, study=study)
    scale = f'DoSCS true PS {os_weight:.15g} PT {ss_weight:.15g}'
    return m, deck.replace('Density relaxed', 'Density relaxed '+scale)


def compare(key, records, method, study, gpu=False, corr=False):
    scf, auxbasis, c_os, c_ss = MODELS[method]
    return study.compare(key, records, gpu, corr, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss,
                         solver=partial(ri.solve, method=scf),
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
        records = ri.runs(args.folder, args.run, args.workers, groups=cases, make_input=geometry)
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for method, label, study, names in cases():
        for name in names:
            record = records[f'{method}-{label}'][name]
            result = compare(name, record, method, study, args.gpu, args.correlation_only)
            data = dict(method=method, group=label, **result)
            print(json.dumps(data, allow_nan=False), flush=True)
