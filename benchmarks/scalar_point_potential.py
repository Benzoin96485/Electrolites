"""Point solute C-PCM in scalar Hamiltonians. Compare independent displacements."""
import argparse
import json
from functools import partial

from benchmarks import scalar_pcm_grad as model
from electrolites import scalar_point_potential as point

CASES = {
    'nh2-x2c': {},
    'nh2-dkh2': dict(method='dkh2', xc='pbe0', surface='SWIG'),
    'h2o-dkh1': dict(method='dkh1', closed=True, xc='pbe0'),
    'h2o-nr': dict(method='nr', closed=True, finite=False, surface='SWIG'),
    'nh2-8+': dict(method='x2c', single=True, finite=False),
    'nh2-zora': dict(method='zora'),
}


def options(label, *, width_table='jcp2005', switch_cutoff=None):
    settings = CASES[label].copy()
    surface = settings.pop('surface', 'ISWIG')
    return dict(prepare=partial(point.attach, surface_discretization_method=surface,
                                lebedev_order=11, width_table=width_table,
                                switch_cutoff=switch_cutoff), **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--width-table', choices=('jcp2005', 'jpcb2005'), default='jcp2005')
    parser.add_argument('--switch-cutoff', type=float)
    args = parser.parse_args()
    for case in ([args.case] if args.case else CASES):
        opts = options(case, width_table=args.width_table, switch_cutoff=args.switch_cutoff)
        result = model.compare(gpu=args.gpu, **opts, gradient=point.scf_gradient)
        print(case, json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
