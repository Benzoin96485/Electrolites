"""Open-shell fixed-T Lambda errors in spin-resolved residues and EE strengths."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf import lib

from electrolites import local_uee_pair as ee, local_ueom, local_ueom_pair as pair
from electrolites import local_ueom_pair_dyson as dy, local_ueom_pair_response as response
from .local_uee_pair import AUX, CASES, _case, _max
from .local_uee_pair_density import _canonical

DATA = Path(__file__).parent / 'data' / 'local_ueom_pair_response.json'
SELECT = dict(target=1e-8, add=3, coverage=.9, tie_tol=1e-10)
OPTIONS = dict(mode='projected', tol=1e-10)
EOM = dict(tol=1e-9, max_space=72, max_cycle=160)
TAGS = ('IP_alpha', 'IP_beta', 'EA_alpha', 'EA_beta', 'EE')


def _roots(ref, *, window_gap=None):
    states = []
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector, mode='projected')
        for spin in ('alpha', 'beta'):
            sp = ref.local_space(spin, sector=sector)
            states.append(p.solve_local(sp, 2, method='auto', check_full=True,
                                        window_gap=window_gap, **EOM))
    p = ee.Problem(ref, mode='projected')
    states.append(p.solve(p.local_space(), 3, left=True, check_full=True,
                          window_gap=window_gap, **EOM))
    return states


def _controls(control, cc, roots):
    """The same EOM vectors, PySCF full-tensor Lambda and unprojected field products."""
    target = {}
    for sector in ('IP', 'EA'):
        p = local_ueom.Problem(control, sector)
        for name, x in zip(TAGS, roots):
            if x.space.sector == sector:
                target[name] = p._properties(x.energies, x.space.expand(x.right),
                                             x.space.expand(x.left))
    y = roots[-1]
    a, b = _canonical(cc, y)
    mu = -cc.mol.intor_symmetric('int1e_r', comp=3)
    ops = [c[:, m].T @ mu @ c[:, m] for c, m in zip(cc.mo_coeff, cc.get_frozen_mask())]
    fwd, rev = [sum(np.einsum('xpq,kqp->kx', op, x) for op, x in zip(ops, dm))
                for dm in (a, b)]
    target['EE'] = response.Transition(-y.space.expand(y.right) @ cc.amplitudes_to_vector(
        cc.l1, cc.l2), a, b, fwd, rev, (2./3.)*y.energies*np.sum(fwd*rev, axis=1))
    return target


def _metric(y, exact, neutral=False):
    if neutral:
        v, ref = y.f, exact.f
        field = _max(np.subtract(y.dm_0k, exact.dm_0k))
        trace = _max(np.trace(np.asarray(y.dm_0k), axis1=-1, axis2=-2))
        fixed = _max(np.subtract(y.dm_k0, exact.dm_k0))
        extra = dict(trace=trace)
    else:
        v, ref = y.residue, exact.residue
        field = _max(np.subtract(y.ground_mo, exact.ground_mo))
        fixed = _max(np.subtract(y.charged_mo, exact.charged_mo))
        extra = dict(pole=_max(y.pole_strength-exact.pole_strength))
    if fixed > 1e-8 or extra.get('trace', 0.) > 1e-8:
        raise RuntimeError('fixed field or particle number changed')
    return dict(values=v.round(12).tolist(), error=_max(v-ref), field=field, fixed=fixed, **extra)


def _response(t, data, targets):
    out = dict(seconds=round(perf_counter()-t, 5), dim=data.bra.space.size,
               cache=data.cache_bytes, bra_calls=data.bra.matvecs, response_calls=data.matvecs,
               projected=_max(data.bra.projected_residual), full=_max(data.full_residual),
               response=_max(data.response_residual), external_norm=_max(data.external_dual_norm),
               induced_norm=_max(data.induced_dual_norm), warnings=list(data.warnings),
               minimum_gap=None if np.isinf(data.minimum_gap) else _max(data.minimum_gap))
    for tag, mask in [('strong', data.strong), ('weak', ~data.strong)]:
        out[tag] = dict(count=int(mask.sum()), residual=_max(np.linalg.norm(data.pair_residual[mask])),
                        norm=_max(np.linalg.norm(data.pair_norms[mask])))
    for name, change in zip(TAGS, data.shifts, strict=True):
        x = change.original
        if name == 'EE':
            y = change.external
        else:
            g = tuple(a+b for a, b in zip(x.ground_mo, change.external_mo))
            y = replace(x, ground_mo=g)
        out[name] = [_metric(z, targets[name], name == 'EE') for z in (x, y, change.corrected)]
    return out


def _errors(step, full, roots, targets, neutral):
    out = dict(dim=step.space.size, cache=step.cache_bytes, calls=step.matvecs,
               projected=_max(step.projected_residual), full=_max(step.full_residual),
               lambda_error=_max(step.space.expand(step.lam)-full))
    values, fields = [], []
    for tag, x in zip(TAGS, roots, strict=True):
        y = neutral.absorption(x, bra=step) if tag == 'EE' else dy.orbitals(step, x)
        numbers = _metric(y, targets[tag], tag == 'EE')
        values.append(numbers['error'])
        fields.append(numbers['field'])
    out.update(errors=values, fields=fields)
    return out


def case(name):
    ref, control, info = _case(name)
    cc = control if name == 'limit' else control.cc
    roots = _roots(ref)
    targets = _controls(control, cc, roots)
    exact = cc.amplitudes_to_vector(cc.l1, cc.l2)
    row = dict(reference=info, full_dim=len(exact), targets={})
    for tag, x in zip(TAGS, roots, strict=True):
        y = targets[tag]
        obs = y.f if tag == 'EE' else y.residue
        row['targets'][tag] = dict(dim=x.space.size, energy=x.energies.round(11).tolist(),
                                   residual=x.full_residual.round(9).tolist(),
                                   values=obs.round(12).tolist())
    print(name, 'reference', info['energy'], 'full', len(exact), flush=True)
    start = perf_counter()
    row['initial'] = _response(start, response.solve(ref, *roots, **OPTIONS), targets)
    if name == 'limit':
        return row
    neutral = ee.Problem(ref, mode='projected')
    for key in ('residual', 'amplitude', 'warm'):
        start = perf_counter()
        warm = key == 'warm'
        path = dy.refine_lambda(ref, **SELECT, **OPTIONS, warm_start=warm,
                                weight='amplitude' if warm else key, max_steps=18 if warm else 4)
        elapsed = perf_counter()-start
        steps = [_errors(x, exact, roots, targets, neutral) for x in path.steps]
        details = dict(steps=steps, converged=path.converged, seconds=round(elapsed, 4))
        print(name, key, [(v['dim'], v['full']) for v in steps], flush=True)
        if warm:
            if (not path.converged or steps[-1]['lambda_error'] > 1e-8
                    or max(steps[-1]['errors']+steps[-1]['fields']) > 1e-8):
                raise RuntimeError('incomplete or inconsistent full-space limit')
            for a, b in zip(row['amplitude']['steps'], steps):
                if a['dim'] != b['dim']:
                    raise RuntimeError('warm-start trajectory changed')
        else:
            start = perf_counter()
            result = response.estimate(path.steps[-1], *roots, **OPTIONS)
            details['last'] = _response(start, result, targets)
        row[key] = details
    if ref.cc.t2 is not None or ref.cc.l2 is not None:
        raise RuntimeError('the pair solver populated a global doubles array')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    lib.num_threads(2)
    data = dict(pyscf=pyscf.__version__, threads=2, auxiliary=AUX, selection=SELECT, eom=EOM,
                bra=OPTIONS, labels=TAGS)
    for tag in args.cases:
        data[tag] = case(tag)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
