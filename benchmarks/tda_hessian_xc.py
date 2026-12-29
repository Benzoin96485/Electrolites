"""Reoptimize singlet and triplet TDA grids and compare analytic XC Hessians."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from pyscf import gto
from pyscf.dft import libxc

from .tda_cpcm import ATOMS, METHODS, differences, reference
from .tda_hessian import flat
from .triplet_grad import solve
from electrolites import _td_grid, _tda_grid, tda_hessian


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


def _lxc_roundoff(mf, r, p, singlet, t, size):
    """Change only the LXC inputs by one floating-point step toward +infinity."""
    h = np.zeros((len(t), len(t)))
    point = None
    for center, coords, w, _, _ in _tda_grid._blocks(mf, size):
        a, a1, _ = _tda_grid._fields(mf.mol, r.kind, center, coords, 2)
        rho = _td_grid._density(a, r.ground, r.kind, np)
        q = _td_grid._density(a, .5*(p+p.T), r.kind, np)
        dr = _tda_grid._density1(a, a1+a @ t[:, None], r.ground, r.kind)
        lpp = [_tda_grid._kernels(mf, r.kind, x, q, singlet, False)[-1]
               for x in (rho, np.nextafter(rho, np.inf))]
        delta = np.einsum('xig,ijg,yjg,g->xyg', dr, lpp[1]-lpp[0], dr, w, optimize=True)
        h += delta.sum(axis=2)
        score = abs(delta).max(axis=(0, 1))
        i = score.argmax()
        if point is None or score[i] > point['change']:
            point = dict(change=float(score[i]), coords_bohr=coords[i].tolist(),
                         density=float(rho[0, i]), weight=float(w[i]))
    return dict(max_change=float(abs(h).max()), largest_point=point)


def check(xc, *, singlet=True, environment='vacuum', level=1, threshold=None,
          fd=None, step=.002, basis='def2-svp', system='water', lxc_roundoff=False):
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
        watch = (patch.object(_tda_grid, 'second', wraps=_tda_grid.second)
                 if lxc_roundoff else nullcontext())
        with watch as second:
            result = tda_hessian.analyze(td)
        elapsed = perf_counter()-start
        if lxc_roundoff:
            if not second.called or _tda_grid._slater(td._scf):
                raise ValueError('the roundoff probe requires explicit fourth XC derivatives')
            result['lxc_roundoff'] = _lxc_roundoff(*second.call_args.args)
            second.reset_mock()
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
    parser.add_argument('--lxc-roundoff', action='store_true',
                        help='probe sensitivity of the fourth XC contraction to a one-step input change')
    parser.add_argument('--fd', choices=['full', 'direction', 'energy'])
    parser.add_argument('--step', type=float, default=.002)
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--system', choices=['water', 'lih'], default='water')
    print(json.dumps(check(**vars(parser.parse_args())), allow_nan=False))
