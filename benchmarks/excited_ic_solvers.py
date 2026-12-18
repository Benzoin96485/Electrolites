"""Isolate numerical sensitivity of the external derivative and Hessian controls.

Run each comparison in a separate process. The temporary Krylov overrides
are local to the external reference calls and require single-threaded dispatch.
"""
import argparse
from functools import partial
import json
from unittest.mock import patch

from pyscf import lib

from benchmarks.excited_ic import water
from electrolites import nonradiative as nr
from electrolites._population import host

THRESHOLDS = (1e-13, 1e-18, 1e-24)


def gradients(td, state):
    """Absolute Cartesian errors for the initial and final PySCF gradients."""
    ref = nr.ic_from_td(td, state, final=1)
    results = {}
    for threshold in THRESHOLDS:
        driver = td.Gradients()
        driver.cphf_conv_tol = 1e-11
        with patch.object(lib, 'krylov', partial(lib.krylov, lindep=threshold)):
            results[threshold] = [float(abs(ref[key]-driver.kernel(state=root)).max())
                                  for key, root in [('initial_gradient', state), ('final_gradient', 1)]]
    return results


def couplings(td):
    """Change only the cutoff in GPU4PySCF's CPHF solver for the NAC comparison."""
    from gpu4pyscf.nac.tdrhf import NAC
    from gpu4pyscf.scf import cphf

    raw = nr.nacme(td, 2, final=1, etf=False)
    etf = nr.nacme(td, 2, final=1)
    other = td.copy()
    other.e = host(td.e)
    original = cphf.krylov
    results = {}
    for threshold in THRESHOLDS:
        residuals = []

        def solve(op, b, *args, **kwargs):
            z = original(op, b, *args, lindep=threshold, **kwargs)
            residuals.append(float(abs(b-z-op(z)).max()))
            return z

        driver = NAC(other)
        driver.cphf_conv_tol = 1e-10
        with patch.object(cphf, 'krylov', solve):
            _, a, _, b = driver.kernel(states=(1, 2))
        results[threshold] = dict(residual=residuals, raw=float(abs(a-raw).max()),
                                  etf=float(abs(b-etf).max()))
    return results


def curvatures(td):
    """Hold electronic amplitudes fixed and change the ground Hessian solve."""
    results = {}
    mf = td._scf.copy()
    for label in ('native', 'tight', 'refined'):
        if label == 'tight':
            mf.conv_tol_cpscf = 1e-11
        h = mf.Hessian().kernel() if label != 'refined' else None
        r = nr.ic_from_td(td, 3, final=1, hessian=h, gamma=100., sigma=60., temperature=400.)
        results[label] = dict(rate=r['rate'], e00=r['e00'], freq=r['frequency'].tolist())
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', choices=('gradients', 'couplings', 'curvatures'))
    args = parser.parse_args()
    if args.control == 'gradients':
        for name, state in [('rhf-tda-s', 2), ('rhf-tda-t', 3)]:
            print(json.dumps({'name': name, **gradients(water(name), state)}))
    elif args.control == 'couplings':
        for name in ('rhf-tda-s', 'rhf-td-s'):
            print(json.dumps({'name': name, **couplings(water(name, gpu=True))}))
    else:
        for name in ('pbe0-tda-t', 'pbe0-td-t'):
            print(json.dumps(dict(name=name, cpu=curvatures(water(name)),
                                  gpu=curvatures(water(name, gpu=True)))))
