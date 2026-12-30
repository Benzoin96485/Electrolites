"""Compare Worth's four-mode pyrazine outputs from QUANTICS v1.2, including phase.

    python -m benchmarks.ic_dynamics_quantics --gpu pyr4 pyr4tight pyr4more --exact pyr4exact

Supply the name directories containing the text files log, output and auto.
The external program and input decks are documented in M3_IC_DYNAMICS.md.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy import constants

from electrolites import nonradiative as nr
from .ic_dynamics import FREQ, LEVELS, pyrazine

# v1.2 source/lib/utilities/keyunitsmod.f90, ufs and uev.
QUANTICS_RAD = 41.34137333656/27.21138386
SI_RAD = constants.e*1.e-15/constants.hbar
TIME = .5*np.arange(241)


def read(directory, *, exact=False):
    """Eight decimals of population, signed complex autocorrelation."""
    path = Path(directory)
    log = (path/'log').read_text()
    if 'Program terminated normally.' not in log:
        raise ValueError(f'unfinished QUANTICS run in {path}')
    if exact and 'Numerically exact calculation' not in log:
        raise ValueError(f'--exact requires a full primitive-space propagation in {path}')
    data = (path/'output').read_text()
    t = np.array(re.findall(r'Time\s*=\s*([\d.]+)\s+fs', data), float)
    s2 = np.array(re.findall(r'state\s*=\s*2\s+pop\.:\s*([\d.]+)', data), float)
    auto = np.loadtxt(path/'auto', ndmin=2)
    # QUANTICS can exploit time reversal and store C(2t). Keep only
    # the 0-120 fs interval common to both propagation methods.
    auto = auto[auto[:, 0] <= TIME[-1]]
    grid = np.arange(0, len(TIME), 1 if len(auto) == len(TIME) else 2)
    if (not np.array_equal(t, TIME) or t.shape != s2.shape or auto.shape[1] < 3
            or not np.isfinite(auto).all() or not np.array_equal(auto[:, 0], TIME[grid])):
        raise ValueError(f'expected the complete pyrazine grid in {path}')
    return s2, auto[:, 1]+1j*auto[:, 2], grid


def propagate(backend, unit):
    # Match the known time and energy constants by changing the time
    # coordinate. The model itself is the unmodified SI parameterization.
    x = nr.ic_dynamics(**pyrazine(LEVELS['published']), time_fs=TIME*(unit/SI_RAD), backend=backend)
    auto = x['autocorrelation']*np.exp(-.5j*unit*TIME*FREQ.sum())
    return x['population'][:, 1], auto


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='*', type=Path)
    p.add_argument('--exact', type=Path, help='full primitive product run, checked separately')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if not args.names and not args.exact:
        p.error('supply at least one name directory')
    backend = 'gpu' if args.gpu else 'cpu'
    matched = propagate(backend, QUANTICS_RAD)
    si = propagate(backend, SI_RAD)
    for path in [*args.names, *([args.exact] if args.exact else [])]:
        s2, auto, grid = read(path, exact=path == args.exact)
        row = dict(directory=str(path), s2_120=float(s2[-1]), auto_samples=len(grid),
                   s2_error=float(max(abs(s2-matched[0]))),
                   auto_error=float(max(abs(auto-matched[1][grid]))),
                   si_s2_error=float(max(abs(s2-si[0]))),
                   si_auto_error=float(max(abs(auto-si[1][grid]))))
        print(json.dumps(row, allow_nan=False))
        if path == args.exact and (row['s2_error'] > 1.e-8 or row['auto_error'] > 1.e-9):
            raise RuntimeError('check primitive basis, integration and unit constants')


if __name__ == '__main__':
    main()
