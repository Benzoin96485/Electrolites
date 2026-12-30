"""State-average and orbital optimization benchmark for docs/M4_AILFT_ORBITAL.md.

python -m benchmarks.ailft_orbital [--gpu] [--extended]
"""
import argparse
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from scipy.linalg import expm

from .ailft import reference
from electrolites import ailft, ailft_shells, ailft_orbital


def start(name):
    if name == 'NiF2':
        mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
                    basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
        mf = scf.ROHF(mol).newton().run(conv_tol=1.e-12)
        if not mf.converged:
            raise RuntimeError('unconverged ROHF initial guess')
        mo = None
    else:
        mf, mo = reference(name)
    one = ailft.ailft(mf, 8, mo_coeff=mo, conv_tol=1.e-11)
    mo, cols, _ = ailft_shells.add_shell(mf, one, '2p')
    for lab in ['1s', '3s', '3p']:
        _, extra, _ = ailft_shells.add_shell(mf, one, lab)
        cols[lab] = extra[lab]
    return mf, mo, cols, one.e_average


def closed(mf, mo, cols):
    rest = [i for i in range(mo.shape[1]) if i not in np.concatenate(list(cols.values()))]
    return rest[:(mf.mol.nelectron-16)//2]


def run(name, state, backend, *, outer=False, trace=False, frozen=True, internal=True):
    mf, mo, indices, e0 = state
    labels = ('1s', '2p', '3d') if outer else ('3s', '3p', '3d')
    cols = {k: indices[k] for k in labels}
    roots = 'all' if trace else 'valence'
    fixed = closed(mf, mo, cols) if frozen else []
    start = perf_counter()
    p = ailft_orbital.Problem(mf, mo, cols, 16, roots=roots, core_holes=1,
                              frozen=fixed, backend=backend, active_rotation=internal)
    result = p.optimize(conv_tol_grad=1.e-6)
    x = result.point
    delta = x.energy-result.history[0][0]
    field = result.field
    errors = [abs(x.ecore+x.average.spin_energy[s] -
                  (field.ecore+field.casci.energies[s][:k].mean()))
              for s, k in x.average.counts.items()]
    print(name, ''.join(labels), backend, roots, 'fixed', len(fixed), 'internal', internal,
          'steps', len(result.history)-1, 'variables', len(p.pairs), 'E', x.energy,
          'dE', delta, '|g|', x.grad_norm, 'min projection', x.average.valence_overlap,
          'min metal', min(v[-1] for v in x.metal_overlap.values()),
          'rank', field.casci.rank, 'max energy replay error', max(errors),
          'd8 E', e0, 'seconds', round(perf_counter()-start, 2))
    if not internal:
        k = np.zeros((mo.shape[1],)*2)
        k[cols['3d'][0], cols['3s'][0]] = 1.
        k -= k.T
        for angle in (.01, .001):
            shifted = [p.evaluate(x.rotation @ expm(t*k)).energy for t in (angle, -angle)]
            print('s-d curvature', angle, (sum(shifted)-2*x.energy)/angle**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    for name in ('Ni2+', 'NiF2'):
        state = start(name)
        for backend in (('cpu', 'gpu') if args.gpu else ('cpu',)):
            if name == 'Ni2+':
                run(name, state, backend, trace=True, frozen=False)
                run(name, state, backend, internal=False, frozen=False)
            else:
                run(name, state, backend, outer=True, trace=True)
                run(name, state, backend, outer=True)
                run(name, state, backend)
                if args.extended:
                    run(name, state, backend, frozen=False)


if __name__ == '__main__':
    main()
