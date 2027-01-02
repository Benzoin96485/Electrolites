"""DKH SOC hyperfine in equilibrium PCM at displaced geometries."""
import argparse
import json

from benchmarks import dkh_hfc_grad as demo


CASES = {
    'cosmo': dict(pcm='COSMO', method='dkh1', finite=False),
    'ief': dict(pcm='IEF-PCM', xc='pbe0', surface='SWIG'),
    'ssvpe': dict(pcm='SS(V)PE', xc='camb3lyp', magnetization='point'),
    'cosmo-ri': dict(pcm='COSMO', xc='pbe0', fit=True),
    'ief-rij': dict(pcm='IEF-PCM', fit=True, only_dfj=True, outer=True),
    'ssvpe-rij': dict(pcm='SS(V)PE', fit=True, only_dfj=True, xc='pbe0', surface='SWIG'),
    'ief-cam': dict(pcm='IEF-PCM', xc='camb3lyp', fit=True),
    'fixed': dict(pcm='SS(V)PE', xc='pbe0', moving=False, h=.0005),
    'single': dict(pcm='IEF-PCM', single=True, fit=True, only_dfj=True),
}


def check(label, gpu=False):
    return demo.check(solvent='gaussian', gpu=gpu, steps=(1,), **CASES[label])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
    for label in ([args.case] if args.case else CASES):
        print(json.dumps(dict(case=label, **check(label, args.gpu))), flush=True)


if __name__ == '__main__':
    main()
