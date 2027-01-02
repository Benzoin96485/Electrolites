"""Reoptimized NH2 controls for DKH orbital, spin and mixed derivatives."""
import argparse
from functools import partial
import json

import numpy as np

from benchmarks import scalar_pcm_grad as sc
from electrolites import dkh_hfc, efg_hfc, scalar_point_potential


# Broad charge and magnetization profiles and a reduced c amplify the derivatives.
CASES = {
    'hf1': dict(method='dkh1', finite=False),
    'hf21': dict(order=1),
    'hf2': dict(magnetization=3.2),
    'lda': dict(xc='lda,vwn'),
    'pbe': dict(xc='pbe', finite=False),
    'pbe0': dict(xc='pbe0', magnetization='point'),
    'cam': dict(xc='camb3lyp'),
    'fixed': dict(xc='pbe0', moving=False, h=.0005),
    'cpcm': dict(solvent='gaussian'),
    'cpcm-sw': dict(xc='pbe', solvent='gaussian', surface='SWIG'),
    'cpcm-cam': dict(xc='camb3lyp', solvent='gaussian'),
    'point': dict(solvent='point'),
    'point-sw': dict(solvent='point', xc='pbe0', surface='SWIG'),
    'one-electron': dict(solvent='gaussian', single=True),
}
KEYS = ('A_spin', 'A_mixed', 'A_orb', 'A_model')


def solve(t=0., *, method='dkh2', xc='HF', finite=True, solvent=None, surface='ISWIG',
          gpu=False, fixed=None, single=False, fit=False, only_dfj=False, pcm='C-PCM',
          eps=80.151, outer=False):
    prepare = None
    if solvent == 'point':
        if pcm != 'C-PCM':
            raise ValueError('point sampling requires C-PCM')
        prepare = partial(scalar_point_potential.attach, lebedev_order=11, eps=eps,
                          surface_discretization_method=surface)
    return sc.solve(t, method=method, xc=xc, finite=finite, gpu=gpu, fixed=fixed,
                    pcm=pcm if solvent else None, surface=surface, eps=eps, outer=outer,
                    prepare=prepare, single=single, fit=fit, only_dfj=only_dfj,
                    direct_scf=(xc == 'camb3lyp' and (not gpu or not fit)))


def check(*, h=.001, moving=True, order=None, magnetization='charge', sites=(0, 2),
          steps=(2, 1), **options):
    mf = solve(**options)
    params = dict(atoms=sites, magnetization=magnetization, picture_change=order)
    a = dkh_hfc.gradients(mf, directions=sc.ref.DIRECTION, grid_response=moving,
                          conv_tol=1.e-12, **params)
    spin = efg_hfc.hfc_grad(mf, directions=sc.ref.DIRECTION, grid_response=moving,
                            tol=1.e-12, **params)
    diff = abs(a['dA_spin']-np.array([r['dA'] for r in spin])).max()
    values = {}
    out = dict(backend=a['backend'], spin_crosscheck=float(diff), residual=a['nuclear_residual'])
    for k in steps:
        for i in (-2*k, -k, k, 2*k):
            if i in values:
                continue
            other = solve(i*h, fixed=mf.grids if not moving else None, **options)
            path = 'soc' if abs(i) == 1 else 'nucorb'
            b = dkh_hfc.analyze(other, response=path, conv_tol=1.e-12, **params)
            values[i] = np.stack([b[key] for key in KEYS])
        fd = (values[-2*k]-8*values[-k]+8*values[k]-values[2*k])/(12*h*k)
        out[str(k)] = {key: float(abs(grad-a['d'+key][:, 0]).max())
                       for grad, key in zip(fd, KEYS)}
    return dict(**out, points=len(values))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('labels', nargs='*')
    args = parser.parse_args()
    for name in args.labels or CASES:
        print(json.dumps(dict(case=name, **check(gpu=args.gpu, **CASES[name]))), flush=True)
