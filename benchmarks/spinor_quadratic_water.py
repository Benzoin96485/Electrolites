"""Compare the nonrelativistic limit against the HF rows of JCP 145, 044311."""
import argparse
import json
import time

import numpy as np
from pyscf import gto

from electrolites import x2c_spinor as sp
from electrolites._population import host
from .ccsd_quadratic_water import atoms, basis, parallel


def compare(gpu=False, speed=None, negative=True, small=False):
    # Symmetric M06/6-311G* reoptimization shared with the coupled-cluster check.
    yz = 1.450286023505892, 1.0876697305037901
    mol = gto.M(atom=atoms(*yz), basis='sto-3g' if small else basis(), unit='bohr', verbose=0)
    t = time.perf_counter()
    ref = sp.solve(mol, light_speed=speed, gpu=gpu, conv_tol_grad=5.e-9)
    print(json.dumps(dict(nao=mol.nao, gpu=gpu, c=ref._system.c,
                          energy=ref.e_tot, seconds=time.perf_counter()-t)), flush=True)
    rows = []
    for w, expected in ((0., -9.04), (9400/219474.6313632, -9.67)):
        t = time.perf_counter()
        r = ref.quadratic((w, w), negative=negative)
        beta = host(r.beta)
        value = float(parallel(beta.real))
        row = dict(w=w, negative=negative, dimension=r.dimension, parallel=value,
                   imaginary=float(np.max(abs(beta.imag))), residual=max(r.residual),
                   stationarity=r.stationarity, seconds=time.perf_counter()-t)
        if not small:
            row['nonrelativistic_HF'] = expected
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--speed', type=float)
    parser.add_argument('--freeze-negative', action='store_true')
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    compare(args.gpu, args.speed, not args.freeze_negative, args.small)
