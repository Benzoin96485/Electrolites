"""Compare the CI-ct potential response with direct complex spin sums."""
import numpy as np

from benchmarks.ct_mcpdft_partials import _scalar
from electrolites._ct_hvp import kernel
from electrolites._population import host


def compare(device='cpu'):
    from mpmath import mp
    if device == 'gpu':
        import cupy as xp
    else:
        xp = np
    n, sigma, ratio = np.array([
        (1.e-7, 1.e-15, .24), (.013, 0., 1.), (.4, .12, 1.e-24),
        (.4, 0., 1.e-24), (.4, 1.e-19, 1.e-18), (.4, 1.e-9, 1.e-18),
        (.4, 1.e-5, 1.e-18), (.4, 0., 1.e-14), (.4, 1.e-7, 1.e-12),
        (.28, .19, .1), (.7, 0., .72), (.3, .03, 1.-1.e-12),
        (.3, .03, 1.), (.3, .03, 1.+1.e-12), (.1, 1., 1.5),
        (2., .1, 2.), (2., 30., 4.), (10., 3., 10.),
    ]).T
    pi = ratio*n**2/4
    q = np.array([n, sigma, pi])
    dq = np.array([.12*n, .07*sigma+.03*n**(8/3), -.11*pi])
    for kind in ('LDA', 'PBE'):
        parts = kernel(xp.asarray(q), xp.asarray(dq), kind)
        device_values = np.vstack([host(x) for x in parts])
        with mp.workdps(70):
            for i, r in enumerate(ratio):
                point = tuple(map(mp.mpf, q[:, i]))
                shift = tuple(map(mp.mpf, dq[:, i]))

                def energy(step, t=0, axis=-1):
                    x, s, z = [a + step*b + t*(k == axis)
                               for k, (a, b) in enumerate(zip(point, shift))]
                    return sum(_scalar(mp, x, s, 4*z/x**2, kind, p) for p in [0, 1])

                def grad(step, axis):
                    return mp.diff(lambda t: energy(step, t, axis), 0.)

                exact = np.array([energy(0.), mp.diff(energy, 0.),
                                  *(grad(0., k) for k in range(3)),
                                  *(mp.diff(lambda s: grad(s, k), 0.) for k in range(3))], float)
                err = abs(device_values[:, i]-exact) / np.maximum(1., abs(exact))
                yield kind, r, err


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    for kind, r, err in compare('gpu' if p.parse_args().gpu else 'cpu'):
        print(kind, r, err[:2].max(), err[2:5].max(), err[5:].max())
