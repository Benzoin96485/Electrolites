"""Time repeated mode-contracted Raman calculations, including data transfers."""

import argparse
from time import perf_counter

import numpy as np

from electrolites import magrelax as mr


def problem(n, modes):
    rng = np.random.default_rng(719)
    v = rng.normal(size=(modes, n, n)) + 1j*rng.normal(size=(modes, n, n))
    return mr.SpinPhononModel(np.arange(n)*7.3, np.linspace(4., 780., modes),
                              .014*(v + v.conj().transpose(0, 2, 1)))


def run(n, modes, intervals, gpu):
    temperatures = np.arange(1., 302., 10.)
    model = problem(n, modes)
    reference = None
    for backend in (("cpu", "gpu") if gpu else ("cpu",)):
        grid = mr.RamanGrid(1., 800., intervals, backend=backend)
        # Warm up libraries and compiled kernels. Returned matrices are on host.
        model.sweep(temperatures, raman=grid)
        times = []
        for _ in range(3):
            t0 = perf_counter()
            rows = model.sweep(temperatures, raman=grid)
            times.append(perf_counter()-t0)
        print(n, modes, intervals, backend, "median seconds", np.median(times), flush=True)
        result = np.stack([row.two_phonon.generator for row in rows])
        if reference is None:
            reference = result
        else:
            np.testing.assert_allclose(result, reference, atol=0, rtol=1e-11)
            print("max relative difference", np.max(abs((result-reference)/reference)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, default=8)
    parser.add_argument("--modes", type=int, default=96)
    parser.add_argument("--intervals", type=int, default=2000)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    run(args.levels, args.modes, args.intervals, args.gpu)
