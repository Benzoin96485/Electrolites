"""Water and dimer convergence of adaptive pair EE and external corrections.

Run with three CPU threads. A full back-transformed dimer solve and the
original full excitation archive for the monomer anchor the comparisons.
"""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom as le, local_eom_pair as pair, local_ee_pair as ee
from electrolites import bt_eom
from .local_eom_ri import BASIS, AUX, geometry
from .local_eom_pair import _ground, _max
from .local_steom_pair import _reference
from .local_steom import ATOM, values
from .local_ee_pair import DATA as FIXED


DATA = Path(__file__).parent / 'data' / 'local_ee_pair_refine.json'


def _record(x, exact, control, match):
    sp, z = x.space, x.external
    item = dict(size=sp.size, links=x.cache_bytes,
                root_bytes=x.right.nbytes+x.left.nbytes,
                ranks=int(np.sum(sp.domains.ranks)), full_residual=_max(x.full_residual),
                projected_residual=_max(x.projected_residual),
                energy=values(x.energies), shift=values(z.shift),
                error=_max(x.energies-exact), adjusted=_max(x.energies+z.shift-exact),
                norm_right=_max(z.right_norm), norm_left=_max(z.left_norm),
                bound=_max(z.bound), min_gap=None)
    if np.isfinite(z.minimum_gap).all():
        item['min_gap'] = round(float(np.min(z.minimum_gap)), 8)
    if x.absorption is not None:
        item['f'] = values(x.absorption.f)
    if match is not None:
        item.update(min_match=round(float(match.scores.min()), 8),
                    assignment=match.order.tolist(), accepted=bool(match.accepted.all()))
    if control is not None:
        # Diagnostic only. Compare to independently computed expanded roots
        # in the physical determinant inner product, including both spins.
        r = sp.compress(control)
        norm = np.sqrt(np.sum(x.right*sp.metric(x.right), axis=1))
        overlaps = np.abs(sp.metric(x.right) @ r.T)/norm[:, None]
        item['min_control_overlap'] = round(float(np.min(np.diag(overlaps))), 8)
        item['control_indices'] = np.argmax(overlaps, axis=1).tolist()
    return item


def _paths(ref, triplet, exact, expanded, n):
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    sp = p.local_space()
    target = .01 if n == 1 else .02
    output = dict(ref=round(ref.e_reference, 10), full=sp.full_size,
                  exact=values(exact), target=target)
    controls = None
    if expanded is not None:
        full_space = p.full_space()
        r = full_space.compress(expanded.right)
        norm = np.sqrt(np.sum(r*full_space.metric(r), axis=1))
        controls = expanded.right/norm[:, None]
    options = dict(add=5, target=target, estimate=True, tol=1e-8)
    if n == 1 and not triplet:
        options['properties'] = 'fixed_t'
    for label, kw in [('all', dict(max_steps=3)),
                      ('selected', dict(coverage=.91, weight='amplitude', max_steps=10))]:
        start = perf_counter()
        path = p.refine(sp, 4, **options, **kw)
        elapsed = perf_counter()-start
        if label == 'selected' and not path.converged:
            raise RuntimeError('adaptive full residual target was missed')
        matches = (None,)+path.matches
        steps = [_record(x, exact, controls, m) for x, m in zip(path.steps, matches)]
        output[label] = dict(converged=path.converged, seconds=round(elapsed, 3), steps=steps)
        for x in steps:
            print(n, triplet, label, x['size'], x['error'], x['adjusted'], x['full_residual'],
                  x.get('min_control_overlap'), x.get('assignment'), flush=True)
    return output


def run(spin):
    triplet = spin == 'T'
    original = json.loads(FIXED.read_text())['water']['EE1e-05_'+spin]
    mf = scf.RHF(gto.M(atom=ATOM, basis=BASIS, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('water SCF did not converge')
    ref = _reference(mf, 1e-5)
    if abs(ref.e_reference-original['reference']) > 1e-8:
        raise RuntimeError('water fixed-T reference changed')
    result = dict(water=_paths(ref, triplet, np.asarray(original['full']['energy']), None, 1))
    solver = _ground(geometry(2), 2)
    ref = pair.from_dlpno(solver, missing='zero')
    old = le.back_transform(solver, missing='zero')
    if abs(ref.e_reference-old.e_reference) > 1e-9:
        raise RuntimeError('different dimer T')
    full = bt_eom.kernel(old, 4, triplet=triplet, tol=1e-9)
    result['dimer'] = _paths(ref, triplet, full.energies, full, 2)
    return result


def _compare(x, y):
    if isinstance(x, dict):
        for k, value in x.items():
            if k not in ('seconds', 'links'):
                _compare(value, y[k])
    elif isinstance(x, list) and isinstance(x[0], dict):
        if len(x) != len(y):
            raise ValueError('number of adaptive solves changed')
        for a, b in zip(x, y):
            _compare(a, b)
    elif x is None:
        if y is not None:
            raise ValueError('unexpected finite external gap')
    else:
        np.testing.assert_allclose(x, y, atol=1e-7, rtol=1e-5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--spin', choices=('S', 'T'))
    args = parser.parse_args()
    data = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), basis=BASIS, aux=AUX)
    for spin in (args.spin,) if args.spin else ('S', 'T'):
        data[spin] = run(spin)
    if args.out:
        raw = json.dumps(data, indent=2, allow_nan=False)
        compact = re.sub(r'\[[^\[\]]*\]', lambda m: json.dumps(json.loads(m[0])), raw)
        args.out.write_text(compact+'\n')
    else:
        saved = json.loads(DATA.read_text())
        for spin in ('S', 'T'):
            if spin in data:
                _compare(data[spin], saved[spin])
