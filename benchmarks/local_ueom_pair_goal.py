"""Fixed-root observable selection with a common spin-determinant budget."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.testing import assert_allclose
import pyscf
from pyscf import lib

from electrolites import local_eom, local_uee_pair as ee
from electrolites import local_ueom_pair_dyson as dy, local_ueom_pair_goal as goal
from .local_uee_pair import _case
from .local_uee_pair_density import _canonical
from .local_uee_pair_external import _reference
from .local_ueom_pair_response import _controls, _roots, OPTIONS, SELECT, TAGS


DATA = Path(__file__).parent / 'data' / 'local_ueom_pair_goal.json'
CAPS = dict(small=800, triplet=440, qro=4500, rohf=4500)
POLICY = dict(**OPTIONS, **{**SELECT, 'tie_tol': 1e-8}, max_steps=8, warm_start=True)
WINDOW = 1e-7


def _number(x):
    return float(f'{x:.7g}')


def _bra(steps):
    return dict(dim=[x.space.size for x in steps], calls=sum(x.matvecs for x in steps),
                full=[_number(x.full_residual) for x in steps],
                projected=_number(max(x.projected_residual for x in steps)),
                cache=max(x.cache_bytes for x in steps))


def _target(path, exact, t):
    steps = path.steps
    final = steps[-1]
    if any(x.warnings for x in steps):
        raise RuntimeError('unexpected isolated-root warning')
    return dict(**_bra([x.bra for x in steps]), converged=path.converged,
                seconds=round(t, 4), gap=_number(final.selection_gap),
                dual_calls=sum(x.dual_calls for x in steps),
                dual_residual=_number(max(x.dual_residual for x in steps)),
                error=[_number(x.value-exact) for x in steps],
                shift=[_number(x.linear_shift) for x in steps],
                bound=[_number(x.linear_bound) for x in steps],
                gradient=_number(final.gradient_norm),
                weak_shift=_number(final.pair_shifts[~final.strong].sum()))


def _all(ref, bra, states):
    p = ee.Problem(ref, mode='projected')
    return [p.absorption(x, bra=bra).f if tag == 'EE' else dy.orbitals(bra, x).residue
            for tag, x in zip(TAGS, states, strict=True)]


def case(name):
    ref, bt, info = _case(name)
    states = _roots(ref, window_gap=WINDOW)
    target = _controls(bt, bt.cc, states)
    exact = [target[k].f if k == 'EE' else target[k].residue for k in TAGS]
    row = dict(reference=info, cap=CAPS[name], full_dim=ee.Space.from_reference(ref).full_size,
               values=np.concatenate(exact).round(13).tolist(),
               energy=np.concatenate([x.energies for x in states]).round(10).tolist(),
               eom_residual=np.concatenate([x.full_residual for x in states]).round(9).tolist(),
               window_gaps=[_number(x.window_separation) for x in states])
    for key in ('residual', 'amplitude'):
        start = perf_counter()
        path = dy.refine_lambda(ref, weight=key, keep_multiplets=True,
                                max_size=CAPS[name], **POLICY)
        construction = perf_counter()-start
        values = [np.concatenate(_all(ref, x, states)) for x in path.steps]
        t = perf_counter()-start-construction
        row[key] = dict(**_bra(path.steps), seconds=round(construction, 4),
                        fields=round(t, 4), converged=path.converged,
                        error=(np.stack(values)-np.concatenate(exact)).round(13).tolist())
        print(name, key, row[key]['dim'], flush=True)
    for tag, x, data in zip(TAGS, states, exact, strict=True):
        for i, target in enumerate(data):
            label = f'{tag}_{i+1}'
            w = np.eye(len(data))[i]
            start = perf_counter()
            path = goal.refine(ref, x, weights=w, max_size=CAPS[name], **POLICY)
            t = perf_counter()-start
            row[label] = _target(path, target, t)
            print(name, label, row[label]['dim'], 'error', row[label]['error'][-1], flush=True)
            assert max(row[label]['dim']) <= CAPS[name]
            if (name, label) in [('small', 'EA_beta_1'), ('triplet', 'EE_3'),
                                  ('qro', 'IP_beta_1')]:
                start = perf_counter()
                complete = goal.refine(ref, x, weights=w, **{**POLICY, 'max_steps': 24})
                row['complete'] = dict(label=label, **_target(complete, target,
                                                              perf_counter()-start))
                if not complete.converged or abs(complete.steps[-1].value-target) > 1e-8:
                    raise RuntimeError('full convergence or dense observable check failed')
                print(name, 'complete', row['complete']['dim'], flush=True)
    assert ref.cc.t2 is ref.cc.l2 is None
    return row


def _projection(a, b):
    if a.size != b.size:
        raise RuntimeError('dimension depends on the chosen root basis')
    return max(np.max(abs(q @ q.T-r @ r.T)) for k, xs in a.frames.items()
               for q, r in zip(xs, b.frames[k], strict=True))


def nh():
    ref, cc, info = _reference('nh')
    local_eom._lambda(cc, False)
    p = ee.Problem(ref, mode='projected')
    sp = p.local_space()
    x = p.solve(sp, 6, method='dense', left=True, check_full=True,
                tol=1e-9, window_gap=WINDOW)
    a, b = _canonical(cc, x)
    mu = -cc.mol.intor_symmetric('int1e_r', comp=3)
    ops = [c[:, m].T @ mu @ c[:, m] for c, m in zip(cc.mo_coeff, cc.get_frozen_mask())]
    f, g = [sum(np.einsum('xpq,kqp->kx', op, z) for op, z in zip(ops, dm)) for dm in (a, b)]
    exact = (2./3.)*x.energies*np.sum(f*g, axis=1)
    data = dict(reference=info, energy=x.energies.round(13).tolist(),
                residual=x.full_residual.round(9).tolist(), window_gap=_number(x.window_separation),
                strengths=exact.round(13).tolist(), dim=sp.size, full_dim=sp.full_size)
    for block in [(0, 1), (3, 4)]:
        w = np.zeros(6)
        w[list(block)] = 1.
        m = np.eye(6)
        m[np.ix_(block, block)] = [[1.5, -.8], [.1, .65]]
        y = replace(x, right=m @ x.right, left=np.linalg.solve(m.T, x.left))
        opts = dict(**{**POLICY, 'max_steps': 5, 'tol': 1e-11})
        paths = [goal.refine(ref, row, weights=w, **opts) for row in (x, y)]
        if not any('equal weights' in msg for msg in paths[0].warnings):
            raise RuntimeError('unresolved cluster was not reported')
        pairs = list(zip(paths[0].steps, paths[1].steps, strict=True))
        check = dict(**_bra([z.bra for z in paths[0].steps]), warnings=list(paths[0].warnings),
                     value=[round(z.value, 13) for z in paths[0].steps],
                     shift=[_number(z.linear_shift) for z in paths[0].steps],
                     exact=round(float(exact @ w), 13),
                     projection=[_number(_projection(u.bra.space, v.bra.space)) for u, v in pairs],
                     difference=_number(max(abs(u.value-v.value) for u, v in pairs)),
                     pair_difference=_number(max(np.max(abs(u.pair_shifts-v.pair_shifts))
                                                 for u, v in pairs)))
        assert_allclose(check['projection'], 0., atol=1e-8, rtol=0.)
        data[f'cluster_{block[0]+1}'] = check
        print('nh', block, check['dim'], check['projection'], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = [*CAPS, 'nh']
    parser.add_argument('--cases', nargs='+', choices=names, default=names)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    lib.num_threads(2)
    data = dict(pyscf=pyscf.__version__, threads=2, selection=POLICY, window_gap=WINDOW,
                labels=[f'{tag}_{i+1}' for tag in TAGS for i in range(3 if tag == 'EE' else 2)])
    for name in args.cases:
        data[name] = nh() if name == 'nh' else case(name)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
