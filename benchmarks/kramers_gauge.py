"""Separate effective-charge and explicit-pair HFC on the ORCA NH2 orbitals.

python -m benchmarks.kramers_gauge [--backend gpu] [--atom 1]
"""
import argparse
from time import perf_counter

import numpy as np

from benchmarks.dcdcas import load, reference
from electrolites.dcdcas import dcdcas2
from electrolites.kramers import kramers_tensors


def nh2(atom, backend, grids):
    case = load()['NH2']
    mc, dm = reference(case)
    corrected = {s/2: n for s, n in case['roots']}
    calc = next(c for c in case['calculations'] if 'kramers' in c)
    res = dcdcas2(mc, list(corrected), dm_active=dm, **calc['options'])
    si = res.spin_orbit(corrected=corrected)
    print(f'NH2 CAS(5,5) {len(si.labels)} levels, atom {atom}, {backend}')
    opts = dict(atoms=[atom], origin=(0, 0, 0))
    z = si.mol.atom_charges()
    eff = kramers_tensors(si, **opts, gauge=np.where(z > 2, z*(.3+.05*z), z))
    eff_a = eff.hyperfine[atom].parts['gauge'] @ eff.g.matrix.T/2
    ref = calc['kramers']
    g = np.array(ref['g'][0]['orbital']) + ref['g'][0]['spin']
    # The stored ORCA 7 gauge product has the opposite axis convention.
    ref_a = (np.array(ref['hyperfine'][atom]['gauge']) @ g.T/2).T
    print('effective charges vs stored ORCA 7, max abs error (MHz)',
          abs(eff_a-ref_a).max())
    print('grid    max |A g^T/2| in MHz (bare, pair, sum, effective); '
          'max pair change (MHz); seconds')
    prev = None
    for grid in grids:
        t = perf_counter()
        out = kramers_tensors(si, **opts, gauge_2e=True, gauge_grid=grid, gauge_backend=backend)
        bare, pair = (out.hyperfine[atom].parts[name] @ out.g.matrix.T/2
                      for name in ('gauge', 'gauge_2e'))
        maxima = [abs(x).max() for x in (bare, pair, bare+pair, eff_a)]
        change = abs(pair-prev).max() if prev is not None else float('nan')
        print('%3dx%3d   ' % grid, *(f'{x:.9e}' for x in (*maxima, change)),
              f'{perf_counter()-t:.2f}')
        prev = pair
    print('Final pair A g^T/2 (MHz)')
    print(np.array2string(prev, precision=12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atom', type=int, choices=(0, 1, 2), default=1)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    nh2(args.atom, args.backend, [(32, 110), (70, 302), (150, 590), (180, 974)])
