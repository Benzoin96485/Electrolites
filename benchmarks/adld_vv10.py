"""Sensitivity of the PBE-NL atomic decomposition to the integration cells.

    python -m benchmarks.adld_vv10 --gpu --level 3
    python -m benchmarks.adld_vv10 --level 1 water

Hold the converged PBE density and the radial/angular grids fixed while
varying cell functions. Compare with the post-SCF ORCA data. The SCNL data
are an independent within-ORCA grid change.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf import dft, gto

from electrolites import adld

DATA = Path(__file__).parent/'data'
REF = json.loads((DATA/'adld_vv10_orca7.json').read_text())
GEOMETRIES = json.loads((DATA/'adld_orca7.json').read_text())['dft_d']


def cells(mol, level, scheme, gpu):
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    if scheme in ('plain', 'stratmann'):
        grid.radii_adjust = None
    if scheme == 'stratmann':
        grid.becke_scheme = dft.gen_grid.stratmann
    grid.build()
    if not gpu:
        return grid
    # Use exactly the same point order, weights and generating atom labels.
    import cupy
    return SimpleNamespace(mol=mol, **{k: cupy.asarray(getattr(grid, k))
                                       for k in ('coords', 'weights', 'atm_idx')})


def run(key, level, gpu):
    ref = REF['cases'][key]
    mol = gto.M(atom=GEOMETRIES[key]['geometry'], basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='pbe')
    mf.grids.level = 4
    mf.run(conv_tol=1e-11)
    if not mf.converged:
        raise ValueError('PBE SCF did not converge')
    print(key, 'ORCA SCNL, max grid change (Eh)',
          max(abs(np.asarray(ref['scnl_fine'])-ref['scnl'])), flush=True)
    for scheme in ('treutler', 'plain', 'stratmann'):
        grid = cells(mol, level, scheme, gpu)
        d = adld.nonlocal_vv10(mf, params=REF['params'], grids=grid)
        delta = d.atoms - ref['nl']
        print(json.dumps(dict(key=key, level=level, gpu=gpu, cells=scheme, total=d.energy,
                              constant=d.constant, points=d.details['grid_points'],
                              max_atom=float(max(abs(delta))), delta=float(delta.sum()))),
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('systems', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=1)
    args = parser.parse_args()
    for system in args.systems or REF['cases']:
        run(system, args.level, args.gpu)
