"""Check the edges of local EOM root windows on linear HF and triplet NH."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib

from electrolites import local_ee_pair as ee, local_eom_pair as rhf, local_ueom_pair as uhf
from .local_eom_pair import AUX, BASIS, _ground, _max
from .local_eom_pair_dyson_orca import HF
from .local_uee_pair_external import _reference

DATA = Path(__file__).parent / 'data' / 'local_eom_multiplets.json'
OPTIONS = dict(method='davidson', tol=1e-9, max_cycle=160, max_space=80)
GAP = 1e-7
# Number of roots for adaptive selection, smallest incomplete window
# to test, and a larger complete window. Window boundaries are 1-based.
CASES = {
    'hf': {'S': (2, 4, 5), 'T': (2, 4, 5), 'IP': (2, 5, 6), 'EA': (5, 4, 5)},
    'nh': {'IPalpha': (2, 1, 2), 'IPbeta': (2, None, 2),
           'EAalpha': (3, 2, 3), 'EAbeta': (2, 1, 2)},
}


def _system(name):
    if name == 'nh':
        ref, _, info = _reference(name)
    else:
        ref = rhf.from_dlpno(_ground(HF, 1))
        info = dict(atom=HF, basis=BASIS, reference='rhf', spin=0,
                    selection=dict(T_CUT_PAIRS=.001, T_CUT_PNO=1e-5),
                    energy=round(ref.e_reference, 11))
    return ref, info


def _model(ref, label, **backend):
    if label in ('S', 'T'):
        p = ee.Problem(ref, mode='projected', triplet=label == 'T', batch_mb=128., **backend)
        return p, p.local_space(), p.full_space()
    sector, spin = label[:2], label[2:]
    p = (uhf if spin else rhf).Problem(ref, sector, mode='projected', **backend)
    if spin:
        return p, ref.local_space(spin, sector=sector), ref.full_space(spin, sector=sector)
    return p, ref.local_space(sector), ref.full_space(sector)


def _solve(p, space, n, **options):
    solve = p.solve if space.sector == 'EE' else p.solve_local
    return solve(space, n, **{**OPTIONS, **options})


def _refine(p, space, n, tie, *, steps=3, **options):
    ee_space = space.sector == 'EE'
    solve = p.refine if ee_space else p.refine_local
    return solve(space, n, target=1e-5, weight='amplitude', add=2, coverage=.9,
                 tie_tol=tie, max_steps=steps+int(not ee_space), **{**OPTIONS, **options})


def _dense(p, sp, n):
    """Compute all eigenvalues of an explicit local Jacobian in small batches."""
    dim = sp.size
    h = np.empty((dim, dim))
    for i in range(0, dim, 8):
        k = min(8, dim-i)
        h[:, i:i+k] = p.action(sp, np.eye(k, dim, k=i)).T
    values = np.linalg.eigvals(h)
    keep = values[np.argsort(values.real)[:n]]
    if _max(keep.imag) > 1e-9:
        raise RuntimeError('complex roots in explicit control')
    return keep.real


def _step(x, last=None):
    z = x.external
    np.testing.assert_allclose(x.energies+z.shift, np.diag(z.effective), atol=1e-11, rtol=0.)
    out = dict(dim=x.space.size, energy=x.energies.round(11).tolist(),
               spectrum=z.spectrum.real.round(11).tolist(), imag=_max(z.spectrum.imag),
               projected=_max(x.projected_residual), full=_max(x.full_residual))
    if x.pair_refined:
        out['pair_refined'] = True
    if x.window_separation is not None:
        out['edge'] = round(x.window_separation, 11)
    if last is not None:
        match = ee.track(last, x)
        out.update(order=match.order.tolist(), accepted=match.accepted.tolist(),
                   scores=match.scores.round(7).tolist())
        ids = range(len(x.energies))
        out['cosines'] = [round(float(last.subspace_cosines(x, ids, left=s)[-1]), 8)
                          for s in (False, True)]
    return out


def _case(ref, label, n, cut, count):
    p, sp, full = _model(ref, label)
    options = {} if label in ('S', 'T') else dict(method='auto')
    control = _dense(p, sp, count+1)
    out = dict(dense=control.round(11).tolist())
    if cut is not None:
        try:
            _solve(p, sp, cut, window_gap=GAP, **options)
        except RuntimeError as exc:
            if 'widen the window' not in str(exc):
                raise
            out['cut'] = cut
        else:
            raise RuntimeError('accepted incomplete window')
        np.testing.assert_allclose(control[cut-1], control[cut], atol=1e-8, rtol=0.)
        if label in ('S', 'T'):
            # A deliberate counterexample without the boundary check.
            out['unchecked'] = _step(_solve(p, sp, cut, estimate=True, **options))

    x = _solve(p, sp, count, estimate=True, window_gap=GAP, **options)
    out['checked'] = _step(x)
    out['warnings'] = list(x.external.warnings)
    out['discrepancy'] = _max(control[:-1]-x.energies)
    np.testing.assert_allclose(control[:-1], x.energies, atol=1e-8, rtol=0.)
    np.testing.assert_allclose(control[-1]-control[-2], x.window_separation, atol=1e-8, rtol=0.)
    if label == 'IPbeta':
        try:
            _solve(p, sp, count+1, estimate=True, **options)
        except RuntimeError as exc:
            if 'IP external gap' not in str(exc):
                raise
            out['denominator'] = str(exc)
        else:
            raise RuntimeError('invalid omitted denominator was accepted')

    limit = _solve(p, full, n, estimate=True, **options)
    out['limit'] = _step(limit)
    np.testing.assert_array_equal(limit.external.effective, np.diag(limit.energies))
    for key, tie in [('plain', None), ('tied', 1e-6)]:
        path = _refine(p, sp, n, tie, window_gap=GAP, **options)
        out[key] = [_step(y, path.steps[j-1] if j else None) for j, y in enumerate(path.steps)]
    return out


def run(threads=1):
    lib.num_threads(threads)
    result = dict(pyscf=pyscf.__version__, threads=threads, solver=OPTIONS, gap=GAP,
                  aux=AUX, add=2, coverage=.9, tie_tol=1e-6)
    for name, cases in CASES.items():
        ref, info = _system(name)
        result[name] = dict(reference=info)
        for label, args in cases.items():
            print('running', name, label, flush=True)
            result[name][label] = _case(ref, label, *args)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(opts.threads), indent=2, allow_nan=False)+'\n')
