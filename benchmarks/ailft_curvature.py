"""Resolve the inter-shell stability of an atomic Ni(II) RAS average.

Run python -m benchmarks.ailft_curvature [--gpu] [--relax]
"""
import argparse

import numpy as np
from scipy.linalg import expm

from .ailft_orbital import start
from electrolites import ailft_orbital


def generator(n, i, j):
    k = np.zeros((n, n))
    k[i, j], k[j, i] = 1., -1.
    return k


def run(state, backend, relax):
    mf, mo, indices, _ = state
    cols = {k: indices[k] for k in ('3s', '3p', '3d')}
    args = dict(roots='valence', core_holes=1, backend=backend)
    p = ailft_orbital.Problem(mf, mo, cols, 16, **args, active_rotation=False)
    reference = p.optimize(conv_tol_grad=1.e-8)
    x = reference.point
    print(backend, 'symmetry-preserving start', x.energy, x.grad_norm, 'fit RMS',
          reference.field.casci.matrix_rms)
    n = mo.shape[1]
    rotations = np.array([generator(n, d, i) for label in ('3s', '3p')
                          for i in cols[label] for d in cols['3d']])
    hessian = p.projected_hessian(rotations, x.rotation)
    values, v = np.linalg.eigh(hessian)
    print('inter-shell curvatures', values)
    ray = np.einsum('i,ipq->pq', v[:, 0], rotations)
    for k in (rotations[0], ray, generator(n, cols['3d'][1], cols['3d'][0])):
        analytic = p.curvature(k, x.rotation)
        print('fixed', analytic.fixed_ci, 'response', analytic.response, 'sum', analytic.second)
        for angle in (.004, .002, .001):
            e = [p.evaluate(x.rotation @ expm(t*k)).energy for t in (angle, -angle)]
            print('centered', angle, (sum(e)-2*x.energy)/angle**2)
    if relax:
        # An individual d orbital is a reproducible choice in the unstable
        # s-d subspace. Its orientation is inherited from the starting MOs.
        trial = x.mo_coeff @ expm(.001*rotations[0])
        out = ailft_orbital.Problem(mf, trial, cols, 16, **args).optimize()
        print('released', out.point.energy, out.point.grad_norm, 'minimum projection',
              min(out.point.average.valence_overlap.values()),
              'fit RMS', out.field.casci.matrix_rms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--relax', action='store_true')
    args = parser.parse_args()
    state = start('Ni2+')
    run(state, 'cpu', args.relax)
    if args.gpu:
        run(state, 'gpu', args.relax)


if __name__ == '__main__':
    main()
