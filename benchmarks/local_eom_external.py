"""RHF and QRO charged pair adaptation against complete fixed-T controls.

NH2 reuses recorded AO localization frames. All state assignments come
from computed left and right overlaps. No manual order changes are used.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom as rhf, local_ueom as uhf
from electrolites import local_eom_pair as pair, local_ueom_pair as upair
from .local_eom_pair import _ground, _max
from .local_eom_ri import BASIS, geometry
from .local_ueom import ATOM, AUX
from .local_ueom_pair import _solver
from .local_ueom_pair_scan import SCAN, PROTOCOLS


DATA = Path(__file__).parent / 'data' / 'local_eom_external.json'
CASES = ('nh2_631g', 'nh2_svp', 'water2')
SOLVE = dict(method='davidson', max_space=60, max_cycle=160)


def _alignment(old, current):
    assignment = rhf.track(old, current)
    score = old._local_score(current)
    direct = []
    for key in ('left', 'right'):
        x, y = (z.space.expand(getattr(z, key)) for z in (old, current))
        direct.append((x @ y.T)/np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)))
    np.testing.assert_allclose(score, np.sqrt(abs(direct[0]*direct[1])), atol=1e-11, rtol=0.)
    return dict(order=assignment.order.tolist(), scores=assignment.scores.round(8).tolist(),
                accepted=assignment.accepted.tolist(), matrix=score.round(8).ravel().tolist())


def _record(x, target, previous):
    z = x.external
    match = _alignment(x, target)
    delta = x.energies-target.energies[match['order']]
    item = dict(size=x.space.size, action=x.action_bytes, energy=x.energies.round(11).tolist(),
                shift=z.shift.round(11).tolist(), error=_max(delta), adjusted=_max(delta+z.shift),
                bound=_max(z.bound), right_norm=_max(z.right_norm), left_norm=_max(z.left_norm),
                gap=round(float(z.minimum_gap.min()), 9) if np.isfinite(z.minimum_gap).all() else None,
                residual=_max(x.full_residual), projected=_max(x.projected_residual),
                control=match, warnings=list(z.warnings))
    if previous is not None:
        item['previous'] = _alignment(previous, x)
    return item


def _channel(op, canonical, sp, full, old):
    method = 'dense' if full.size <= 450 else 'davidson'
    exact = canonical.solve(full, 4, **dict(SOLVE, method=method))
    trial = op.solve_local(full, 2, **SOLVE)
    np.testing.assert_allclose(trial.energies, exact.energies[:2], atol=1e-7, rtol=0.)
    # Express the independently computed full rows in the fixed LMO
    # coordinates. All virtual frames in the target span the full space.
    target = replace(trial, energies=exact.energies, right=full.compress(exact.right),
                     left=full.compress(exact.left), projected_residual=exact.projected_residual)
    result = dict(full=full.size, exact=exact.energies.round(11).tolist(), method=method,
                  control_residual=_max(exact.full_residual), full_action=trial.action_bytes)
    if old is not None:
        np.testing.assert_allclose(old.get('restored', old['selected'])['energy'],
                                   target.energies[:2], atol=1e-7, rtol=0.)
    for label, kw in [('uniform', {}), ('selected', dict(coverage=.9, weight='amplitude'))]:
        start = perf_counter()
        path = op.refine_local(sp, 2, target=.005, add=3, max_steps=12, estimate=True,
                               **SOLVE, **kw)
        elapsed = perf_counter()-start
        if not path.converged:
            raise RuntimeError('full residual target missed')
        steps = [_record(x, target, path.steps[k-1] if k else None)
                 for k, x in enumerate(path.steps)]
        if old is not None:
            np.testing.assert_allclose(steps[0]['energy'], old['selected']['energy'],
                                       atol=1e-7, rtol=0.)
        result[label] = dict(steps=steps, seconds=round(elapsed, 4), warnings=list(path.warnings))
        print(label, full.size, 'sizes', [x['size'] for x in steps],
              'errors', [x['error'] for x in steps],
              'assignments', [x['control']['order'] for x in steps], flush=True)
    return result


def _case(name):
    closed = name == 'water2'
    if closed:
        basis, frame, archive = BASIS, 'Boys', None
        d = _ground(geometry(2), 2)
        ref = pair.from_dlpno(d, missing='zero')
        bt = rhf.back_transform(d, missing='zero')
    else:
        basis, frame = ('6-31g', 'minimum') if name == 'nh2_631g' else (BASIS, 'stationary')
        recorded = json.loads(SCAN.read_text())['records'][basis]
        archive = recorded['rows']['coarse_'+frame]
        mf = scf.UHF(gto.M(atom=ATOM, basis=basis, spin=1, verbose=0)).run(conv_tol=1e-13)
        if not mf.converged:
            raise RuntimeError('unconverged UHF')
        d = _solver(mf, tight=True, ensure_minimum=frame == 'minimum',
                    c_lmo=np.array(recorded['frames'][frame]), **PROTOCOLS['coarse'])
        ref = upair.from_dlpno(d, missing='mp2')
        bt = uhf.back_transform(d, missing='mp2')
        np.testing.assert_allclose(ref.e_reference, archive['reference'], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(ref.e_reference, bt.e_reference, atol=1e-9, rtol=0.)
    out = dict(basis=basis, frame=frame, reference=round(ref.e_reference, 11))
    for sector in ('IP', 'EA'):
        op = (pair if closed else upair).Problem(ref, sector, mode='projected')
        canonical = (rhf if closed else uhf).Problem(bt, sector)
        for spin in ([None] if closed else ('alpha', 'beta')):
            key = sector if closed else sector+'_'+spin
            args = (sector,) if closed else (spin,)
            options = {} if closed else dict(sector=sector)
            sp = ref.local_space(*args, **options)
            full = ref.full_space(*args, **options)
            print(name, key, flush=True)
            out[key] = _channel(op, canonical, sp, full, None if closed else archive[key])
    return out


def _compare(x, y):
    if isinstance(x, dict):
        for k, value in x.items():
            if k not in ('seconds', 'action', 'full_action'):
                _compare(value, y[k])
    elif isinstance(x, list) and x and isinstance(x[0], dict):
        for a, b in zip(x, y, strict=True):
            _compare(a, b)
    elif x is None or isinstance(x, str) or (isinstance(x, list) and
                                              (not x or isinstance(x[0], str))):
        if x != y:
            raise ValueError(f'changed record {x!r} vs {y!r}')
    else:
        np.testing.assert_allclose(x, y, atol=1e-7, rtol=1e-5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--case', choices=CASES, nargs='+', default=CASES)
    args = parser.parse_args()
    data = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), aux=AUX)
    for name in args.case:
        data[name] = _case(name)
    if args.out:
        raw = json.dumps(data, indent=2, allow_nan=False)
        compact = re.sub(r'\[[^\[\]]*\]', lambda m: json.dumps(json.loads(m[0])), raw)
        args.out.write_text(compact+'\n')
    else:
        saved = json.loads(DATA.read_text())
        for name in args.case:
            _compare(data[name], saved[name])
