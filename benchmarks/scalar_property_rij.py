"""Reoptimize scalar RI-J properties at all sites on four displaced geometries."""
import argparse
import json

from benchmarks import scalar_pcm_grad as demo


CASES = {
    'x2c': dict(pcm=None),
    'dkh2': dict(method='dkh2', closed=True, pcm=None, xc='pbe0'),
    'dkh1-atom': dict(method='dkh1', atomic=True, closed=True, pcm=None),
    'dkh1-pcm': dict(method='dkh1', pcm='C-PCM', outer=True),
    'x2c-rsh': dict(xc='camb3lyp', direct_scf=True),
    'dkh2-pcm': dict(method='dkh2', pcm='IEF-PCM', finite=False, xc='pbe0'),
    'zora': dict(method='zora', pcm='SS(V)PE'),
    'fixed-grid': dict(pcm=None, xc='pbe0', h=.0002, grid_response=False),
    'x2c-uhf1': dict(single=True, pcm=None),
    'nr-uhf1': dict(method='nr', single=True, pcm='C-PCM'),
}


def check(label, gpu=False):
    return demo.compare(fit=True, only_dfj=True, steps=(1,), gpu=gpu, **CASES[label])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case', choices=CASES)
    args = parser.parse_args()
    if args.gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
    for name in ([args.case] if args.case else CASES):
        print(name, json.dumps(check(name, args.gpu)), flush=True)


if __name__ == '__main__':
    main()
