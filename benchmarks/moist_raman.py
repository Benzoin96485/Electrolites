"""Check every Cartesian Raman derivative by reoptimizing displaced geometries."""
import argparse
import json

import numpy as np
from pyscf import gto

from benchmarks.moist_hessian import RADICAL, WATER, build
from electrolites import _equilibrium_hessian as scf
from electrolites import isodensity_hessian as iso
from electrolites import moist_electric

# Use conventional and fitted J/K, Gaussian and point ESP, and all three
# fixed-radius cavities. Each case uses 36 independent displaced SCFs.
CASES = {
    'slic': (1, dict(xc='pbe', fit=True, point=True, cavity='SWIG')),
    'mix': (0, {}),
    'lpb': (1, dict(xc='b3lyp', cavity='ISWIG')),
    'nle': (0, dict(xc='pbe0', fit=True, point=True, cavity='ISWIG')),
    'dpcm': (0, dict(fit=True)),
    'ssvpe': (0, dict(xc='tpss', fit=True, cavity='ISWIG')),
}


def check(name, gpu=False):
    spin, options = CASES[name]
    mol = gto.M(atom=RADICAL if spin else WATER, basis='sto-3g', spin=spin, verbose=0)

    def reference(m):
        return build(m, model=name, gpu=gpu, tolerance=1.e-10, **options)

    mf = reference(mol)
    result = moist_electric.raman_response(mf)
    overlap = []

    def displaced(m, index, multiplier):
        other = reference(m)
        overlap.append(scf._overlap(mf, other))
        change = iso._change(iso._surface(mf), iso._surface(other))
        if change:
            raise ValueError(f'{change} at coordinate {index}, step {multiplier:+d}')
        return moist_electric.polarizability(other)

    steps = (.0006, .0003)
    values = [scf._differentiate(mol, displaced, h, 2).reshape(3, 3, 3, 3) for h in steps]
    values.append((4.*values[1]-values[0])/3.)
    errors = {str(key): float(abs(value-result['derivative']).max())
              for key, value in zip((*steps, 'extrapolated'), values)}
    return dict(case=name, gpu=gpu, overlap=min(overlap), evaluations=len(overlap),
                translation=result['translation'], errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--select', choices=CASES, nargs='+')
    args = parser.parse_args()
    for key in args.select or CASES:
        print(json.dumps(check(key, args.gpu), allow_nan=False), flush=True)
