"""Measure one CPU TDA Hessian and compare a displaced gradient on the same state."""
import argparse
import json
import resource
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
from pyscf import gto, lib

from .triplet_grad import solve
from electrolites import _td_response, _tda_grid, _tda_integrals, nonradiative, tda_hessian, triplet_grad

WATER = 'O 0 0 0; H 0.1 0.75 0.52; H 0 -0.78 0.6'
SYSTEMS = {
    'water': (WATER, 0),
    'li-water': ('Li 0.08 -0.04 -1.91; '+WATER, 1),
    'mg-water': ('Mg 0.08 -0.04 -2.08; '+WATER, 2),
}


def measure(name, xc, singlet, level, *, basis='def2-svp', max_memory=None,
            fd=True, save_tensors=None):
    atoms, charge = SYSTEMS[name]
    mol = gto.M(atom=atoms, charge=charge, basis=basis, verbose=0)
    times = {}

    def timed(module, key):
        func = getattr(module, key)

        def call(*args, **kwargs):
            start = perf_counter()
            value = func(*args, **kwargs)
            times[module.__name__+'.'+key] = perf_counter()-start
            return value

        return patch.object(module, key, call)

    def root(m):
        return solve(m, xc, True, level=level, polish=True, dense=True, singlet=singlet)

    start = perf_counter()
    td = root(mol)
    solved = perf_counter()
    pre_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    with ExitStack() as stack:
        for module, keys in ((_tda_integrals, ('first', 'second')), (_tda_grid, ('first', 'second')),
                             (_td_response, ('quadratic',)),
                             (tda_hessian, ('_rhf_matrices', '_orbitals', '_excitation')),
                             (triplet_grad, ('_contract',))):
            for key in keys:
                if hasattr(module, key):  # allow comparisons with the dense ERI implementation
                    stack.enter_context(timed(module, key))
        r = tda_hessian.analyze(td, max_memory=max_memory)
    end = perf_counter()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    result = dict(system=name, xc=xc, spin=r['spin'], grid=level, basis=basis, nao=mol.nao,
                  pairs=td.xy[0][0].size, threads=lib.num_threads(), total=end-start,
                  scf_tda=solved-start, hessian=end-solved, stages=times, pre_peak_mib=pre_peak,
                  peak_mib=peak, workspace_mb=r['workspace_mb'], separation=r['separation'],
                  translation=float(abs(r['hessian'].sum(axis=0)).max()),
                  cpscf_residual=r['cpscf_residual'], cptda_residual=r['cptda_residual'],
                  asymmetry=r['asymmetry'])
    if save_tensors:
        np.savez(save_tensors, hessian=r['hessian'], gradient=r['gradient'])
    if not fd:
        return result
    direction = np.random.default_rng(701).normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)
    value = np.einsum('abij,bj->ai', r['hessian'], direction)
    estimates, overlaps = [], []
    for step in (.001, .0005):
        gradients = []
        for sign in (1, -1):
            x = mol.atom_coords()+sign*step*direction
            moved = root(mol.set_geom_(x, unit='Bohr', inplace=False))
            tr = nonradiative.ic_transport(td, moved, 1, 2, etf=False)
            overlaps.append(float(tr['initial_singular_values'][0]))
            gradients.append(triplet_grad._contract(moved, _td_response.solve(moved, 1, tol=1.e-12))[0])
        estimates.append((gradients[0]-gradients[1])/(2*step))
    estimates.append((4*estimates[1]-estimates[0])/3)
    result.update(overlap=min(overlaps), errors=[float(abs(y-value).max()) for y in estimates])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=SYSTEMS)
    parser.add_argument('xc', help='rhf or a PySCF XC expression')
    parser.add_argument('--triplet', action='store_true')
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--max-memory', type=float, help='Hessian workspace limit in MB')
    parser.add_argument('--no-fd', action='store_true', help='omit displaced gradient checks')
    parser.add_argument('--save-tensors', help='save gradient and Hessian in a NumPy .npz archive')
    parser.add_argument('--level', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(measure(args.system, args.xc, not args.triplet, args.level,
                             basis=args.basis, max_memory=args.max_memory,
                             fd=not args.no_fd, save_tensors=args.save_tensors), allow_nan=False))
