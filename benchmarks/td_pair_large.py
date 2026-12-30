"""Exercise the automatic 512-pair cutoff on nonrectangular molecular problems."""
import argparse
import json

import numpy as np

from benchmarks.td_window_large import problem
from electrolites import cis_d
from electrolites._population import host


def compare(uhf, gpu):
    mf, opts = problem(uhf, gpu)
    spaces = zip(opts['occupied'], opts['virtual']) if uhf else [
        (opts['occupied'], opts['virtual'])]
    shapes = [(len(i), len(a)) for i, a in spaces]
    nrect = sum(i*a for i, a in shapes)
    keep = np.arange(nrect) % 37 != 3

    def masks(selection):
        split = shapes[0][0]*shapes[0][1]
        first = selection[:split].reshape(shapes[0])
        return (first, selection[split:].reshape(shapes[1])) if uhf else first

    def flatten(x):
        return np.concatenate([host(b).ravel() for b in (x if uhf else [x])])

    for tda in (True, False):
        td = (mf.TDA() if tda else mf.TDHF()).set(nstates=4, conv_tol=1e-9, max_cycle=150)
        trial = cis_d.solve_window(td, pair_mask=masks(keep), **opts)
        assert trial.pair_count == keep.sum() > 512 and trial.solver_used == 'iterative'
        dense = cis_d.solve_window(td, pair_mask=masks(keep), solver='dense', **opts)
        np.testing.assert_allclose(trial.e, dense.e, rtol=0, atol=2e-9)
        # Independently read the nonzero positions in the public XY arrays.
        rows = np.stack([flatten(x)[keep] if tda else np.r_[flatten(x)[keep], flatten(y)[keep]]
                         for x, y in trial.xy])
        residual = host(trial.gen_vind()[0](rows))-trial.e[:, None]*rows
        norm = float(np.linalg.norm(residual, axis=1).max())
        assert norm < 1.01e-9
        errors = dict(bare=float(abs(trial.e-dense.e).max()), residual_norm=norm)
        if tda:
            a, b = [cis_d.analyze(root, auxbasis='def2-svp-ri') for root in (trial, dense)]
            errors['components'] = float(abs(a['components']-b['components']).max())
            assert errors['components'] < 2e-8
            # More than 512 orbital pairs exist before applying the mask.
            # Exactly 512 retained pairs must still trigger dense auto.
            smaller = keep & (np.cumsum(keep) <= 512)
            boundary = cis_d.solve_window(td, pair_mask=masks(smaller), **opts)
            assert boundary.pair_count == 512 and boundary.solver_used == 'dense'
            if not np.all(boundary.e >= dense.e-1e-9):
                raise AssertionError('nested TDA principal blocks violate the min-max bound')
        print(json.dumps(dict(uhf=uhf, tda=tda, gpu=gpu, rectangular=nrect,
                              selected=trial.pair_count, errors=errors), allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for spin in (False, True):
        compare(spin, args.gpu)
