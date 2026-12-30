"""UCIM dipole sums on synthetic, unequal transition spaces.

    python -m benchmarks.ucim_dipole --gpu
"""
import argparse
from time import perf_counter

import numpy as np

from electrolites.dlpno_ump2 import dipole_energy
from electrolites.ucim import _dipole_pairs


def compare(xp, n):
    rng = np.random.default_rng(54711)
    centers = rng.normal(size=(n, 3))*12
    near = np.linalg.norm(centers[:, None]-centers[None, :], axis=-1) <= 4
    data = {j: (rng.normal(size=(3, w)), rng.uniform(.3, 2., w))
            for j, w in enumerate(rng.integers(2, 21, size=n))}
    device = {j: (xp.asarray(d), xp.asarray(e), 0.) for j, (d, e) in data.items()}
    direct = np.zeros((n, n))
    start = perf_counter()
    for i, j in zip(*np.where(np.triu(~near, k=1))):
        e, _, gaps = dipole_energy(*device[i], *device[j], xp.asarray(centers[i]-centers[j]))
        if not bool(xp.isfinite(e)) or float(gaps.min()) <= 0.:
            raise ValueError('invalid test input')
        direct[i, j] = direct[j, i] = float(e)
    mid = perf_counter()
    batch, unsafe = _dipole_pairs(xp, centers, near, data)
    end = perf_counter()
    if unsafe.any():
        raise AssertionError('unexpected forced neighbours')
    np.testing.assert_allclose(batch, direct, atol=1e-16, rtol=2e-14)
    print(f'{xp.__name__} n={n} pairs={(~near).sum()//2} '
          f'direct_s={mid-start:.5f} batched_s={end-mid:.5f} '
          f'max_abs={abs(batch-direct).max():.3g}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--count', type=int, default=112)
    args = p.parse_args()
    if args.count < 2:
        p.error('count must be at least 2')
    for xp in ([np, __import__('cupy')] if args.gpu else [np]):
        compare(xp, 8)
        compare(xp, args.count)
        compare(xp, args.count)


if __name__ == '__main__':
    main()
