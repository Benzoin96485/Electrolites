"""Determinant-space CCSDT-3, CCSDT-4, CCSDT and CISDT in packed spin blocks.

Run python -m benchmarks.projected_triples --gpu for the ORCA 7 archive.
The HF and integral setup in this benchmark uses the CPU in both cases.
"""
import argparse
from time import perf_counter

from .cc_triples import DATA, reference
from electrolites.projected_triples import ProjectedTriples


def compare(case, method, device='cpu'):
    mf = reference(case)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    model = ProjectedTriples(mf, method, frozen=DATA['frozen'], device=device)
    model.conv_tol_residual = 1.e-9
    plan = model.estimate()
    target = DATA['cases'][case]['energy'].get(method)
    print(case, method, device, 'amplitudes', plan.amplitudes, 'ket', plan.ket_size,
          'host MB', round(plan.host_mb, 1), 'CUDA MB', round(plan.device_mb, 1), flush=True)
    start = perf_counter()
    model.run()
    if not model.converged:
        raise RuntimeError('projected calculation did not converge')
    error = model.e_tot-target if target is not None else None
    print(case, method, model.e_tot, 'cycles', model.cycles, 'residual', model.residual_norm,
          's', round(perf_counter()-start, 3), 'error', error, flush=True)
    if error is not None and not abs(error) < 3.e-9:
        raise AssertionError(f'{case} {method} differs from ORCA by {error} Eh')
    return model.e_tot


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=tuple(DATA['cases']),
                        default=tuple(DATA['cases']))
    parser.add_argument('--methods', nargs='+', choices=('ccsdt-3', 'ccsdt-4', 'ccsdt', 'cisdt'),
                        default=('cisdt', 'ccsdt-4', 'ccsdt-3', 'ccsdt'))
    options = parser.parse_args()
    for name in options.cases:
        for key in options.methods:
            compare(name, key, 'cuda' if options.gpu else 'cpu')
