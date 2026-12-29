"""Reoptimize singlet and triplet TDA grids and compare analytic XC Hessians."""
import argparse
from contextlib import contextmanager
import json
from time import perf_counter
from uuid import uuid4

import numpy as np
from pyscf import gto
from pyscf.dft import libxc

from .tda_cpcm import ATOMS, METHODS, differences, reference
from .tda_hessian import flat
from .triplet_grad import solve
from electrolites import tda_hessian


@contextmanager
def functional(xc, threshold):
    """If requested, use a separate Libxc definition for every derivative order."""
    if threshold is None:
        yield xc
        return
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('expected a positive density threshold')
    name = 'elxc'+uuid4().hex
    # PySCF 2.13 needs one range parameter per component, even for omega=0.
    omega = (libxc.rsh_coeff(xc)[0],)*len(libxc.parse_xc(xc)[1])
    libxc.register_custom_functional_(name, xc, omega=omega, density_threshold=threshold)
    try:
        yield name
    finally:
        libxc.unregister_custom_functional_(name)


def check(xc, *, singlet=True, environment='vacuum', level=1, threshold=None,
          fd=None, step=.002, basis='def2-svp', system='water'):
    """Compare full gradient differences or all mixed partials from energies."""
    if environment not in ('vacuum', 'optical', 'equilibrium') or system not in ('water', 'lih'):
        raise ValueError('unknown solvent regime or molecule')
    if fd not in (None, 'full', 'direction', 'energy') or not np.isfinite(step) or step <= 0:
        raise ValueError('choose a supported difference test and a positive displacement')
    mol = gto.M(atom=ATOMS[system], basis=basis, verbose=0)
    xc = METHODS.get(xc, xc)

    def build(m):
        if environment == 'vacuum':
            return solve(m, code, True, level=level, dense=True, polish=True, singlet=singlet)
        return reference(m, code, 's' if singlet else 't', environment == 'equilibrium', level=level)

    with functional(xc, threshold) as code:
        td = build(mol)
        start = perf_counter()
        result = tda_hessian.analyze(td)
        elapsed = perf_counter()-start
        h, g = flat(result['hessian']), result['gradient']
        result.update(xc=xc, system=system, basis=basis, level=level, threshold=threshold,
                      hessian=h.tolist(), gradient=g.tolist(), hessian_seconds=elapsed,
                      translation=float(abs(result['hessian'].sum(axis=0)).max()),
                      environment=environment, libxc=libxc.__version__)
        if fd:
            d = np.eye(len(h))
            if fd == 'direction':
                d = np.random.default_rng(701).normal(size=(1, len(h)))
                d /= np.linalg.norm(d)
            result.update(fd=fd, **differences(td, 1, build, d, result['energy'], h, g,
                                               (step, step/2), energy_only=fd == 'energy'))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xc', help='cam, tpss, tpssh, m11 or a PySCF XC expression')
    parser.add_argument('--triplet', action='store_false', dest='singlet')
    parser.add_argument('--environment', choices=['vacuum', 'optical', 'equilibrium'], default='vacuum')
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--fd', choices=['full', 'direction', 'energy'])
    parser.add_argument('--step', type=float, default=.002)
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--system', choices=['water', 'lih'], default='water')
    print(json.dumps(check(**vars(parser.parse_args())), allow_nan=False))
