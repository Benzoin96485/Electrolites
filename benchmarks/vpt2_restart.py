"""Interrupted VPT2 sampling on the ORCA test geometries.

Run these commands in order with a fresh directory. Each starts fresh
electronic references. Add --gpu to all three for a separate GPU run.

python -m benchmarks.vpt2_restart /path/to/run --max-new-points 4
python -m benchmarks.vpt2_restart /path/to/run --max-new-points 3 --verify
python -m benchmarks.vpt2_restart /path/to/run --max-new-points 0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.vpt2 import DATA, reference
from electrolites import anharmonic as an


def differences(saved, direct):
    """Compare signed derivatives after independent mode diagonalizations."""
    sign = np.sign(np.einsum('ijk,ijk->i', saved['modes'], direct['modes']))
    np.testing.assert_allclose(saved['modes'], direct['modes']*sign[:, None, None],
                               atol=1.e-5, rtol=0.)
    errors = {}
    for key, order in [('cubic', 3), ('quartic', 4), ('dipole1', 1), ('dipole2', 2),
                       ('dipole3', 3)]:
        other = direct[key].copy()
        for axis in range(order):
            shape = [1]*other.ndim
            shape[axis] = len(sign)
            other *= sign.reshape(shape)
        errors[key] = float(abs(saved[key]-other).max())
    a, b = [an.vpt2(ff, window=0.) for ff in (saved, direct)]
    for key in ('energy', 'intensity', 'zpe', 'x'):
        errors[key] = float(np.max(abs(a[key]-b[key])))
    return errors


def run(name, row, directory, gpu, budget, verify):
    ref = reference(row, gpu=gpu)
    if gpu:
        import cupy as cp
        assert isinstance(ref.mo_coeff, cp.ndarray)
    path = directory/name
    try:
        ff = an.force_field(ref, checkpoint=path, max_new_points=budget)
    except an.ForceFieldIncomplete as stop:
        if verify or budget == 0:
            raise
        print(name, stop, flush=True)
        return
    print(name, ff['checkpoint'], flush=True)
    r = an.vpt2(ff, window=0.)
    print(name, 'fundamentals (cm^-1)', r['fundamentals'])
    delta = np.max(abs(r['fundamentals']-row['vpt2']['fundamentals']))
    print(name, 'max difference from ORCA 7 (cm^-1)', delta)
    if verify:
        fresh = an.force_field(ref)
        errors = differences(ff, fresh)
        print(name, 'max differences from uninterrupted force field', errors, flush=True)
        assert errors['energy'] < .01 and errors['intensity'] < .002
        again = an.force_field(ref, checkpoint=path, max_new_points=0)
        assert max(differences(ff, again).values()) == 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('case', nargs='*', default=['h2o', 'nh2'])
    parser.add_argument('--max-new-points', type=int)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--verify', action='store_true',
                        help='also run an uncached control and an all-cache replay')
    args = parser.parse_args()
    if not set(args.case) <= {'h2o', 'nh2'}:
        parser.error('choose h2o or nh2')
    data = json.loads(DATA.read_text())['cases']
    for name in args.case:
        run(name, data[name], args.directory, args.gpu, args.max_new_points, args.verify)


if __name__ == '__main__':
    main()
