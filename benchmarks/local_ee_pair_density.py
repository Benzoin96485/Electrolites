"""Connected and physical bra equations on identical RHF singlet roots."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib

from electrolites import bt_eom as bt, local_eom as le, local_eom_pair as pair
from electrolites import local_ee_pair as ee, local_eom_pair_dyson as dy
from electrolites._local_ee_pair_density import _singles, _source
from .local_eom import ATOM
from .local_eom_pair import AUX, BASIS, _ground, _max
from .local_eom_pair_dyson_orca import HF

DATA = Path(__file__).parent / 'data' / 'local_ee_pair_density.json'
CASES = ('water', 'hf', 'limit')


def _error(p, sp, lam):
    """Absolute norms of both equations in the retained dual packing."""
    z = sp.metric(lam)
    a = p.action(sp, z, left=True)+_source(p._h, sp)
    b = a.copy()
    b[:sp.ns] += dy._disconnected(sp, z[None], _singles(p._h))[0]
    return [float(f'{np.linalg.norm(x):.6g}') for x in (a, b)]


def _record(cc, roots, result, space, exact):
    """Compare with independent canonical density contractions at fixed Lambda."""
    sp = roots.space
    right, left = sp.expand(roots.right), sp.expand(result.left)
    lam = space.expand(result.lam)
    ref = bt._moments(cc, roots.energies, right, left, lam)
    values = (result.r0, result.dm_0k, result.dm_k0, result.mu_0k, result.mu_k0, result.f)
    control = max(_max(a-b) for a, b in zip(ref, values))
    dense = bt._moments(cc, roots.energies, right, left, exact)
    trace = max(_max(x.trace(axis1=1, axis2=2)) for x in values[1:3])
    if max(trace, control) > 1e-9:
        raise RuntimeError('canonical field contractions disagree')
    return dict(bra=space.size, control=control, trace=trace, lam_error=_max(lam-exact),
                density_error=_max(result.dm_0k-dense[1]), f_error=_max(result.f-dense[-1]),
                f=result.f.round(13).tolist(), total=round(float(sum(result.f)), 13))


def case(name):
    atom = HF if name == 'hf' else ATOM
    solver = _ground(atom, 1, limit=0. if name == 'limit' else None)
    ref = pair.from_dlpno(solver)
    cc = le.back_transform(solver).cc
    cc.conv_tol_normt = 1e-11
    le._lambda(cc, False)
    exact = cc.amplitudes_to_vector(cc.l1, cc.l2)
    p = ee.Problem(ref, mode='projected', batch_mb=128.)
    domains = dict(full=p.full_space())
    if name != 'limit':
        domains['local'] = p.local_space()
    bras = {k: dy.solve_lambda(ref, sp, mode='projected', tol=1e-10, batch_mb=128.)
            for k, sp in domains.items()}
    out = dict(atom=atom, norm=_max(np.linalg.norm(_singles(p._h))), roots={})
    for key, sp in domains.items():
        roots = p.solve(sp, 2, properties='fixed_t', check_full=True,
                        max_cycle=160, tol=1e-9)
        old = roots.absorption
        row = dict(dim=sp.size, energies=roots.energies.round(11).tolist(),
                   projected=_max(roots.projected_residual), full=_max(roots.full_residual),
                   connected=_record(cc, roots, old, sp, exact),
                   connected_residuals=_error(p, sp, old.lam))
        for label, bra in bras.items():
            result = p.absorption(roots, bra=bra)
            item = _record(cc, roots, result, bra.space, exact)
            item.update(full=_max(bra.full_residual),
                        delta_f=_max(result.f-old.f),
                        delta_dm=_max(result.dm_0k-old.dm_0k),
                        delta_reverse=_max(result.dm_k0-old.dm_k0))
            if item['delta_reverse'] > 1e-12:
                raise RuntimeError('ground bra changed the reverse transition')
            if label == 'full' and max(item[k] for k in ('lam_error', 'density_error',
                                                          'f_error', 'full')) > 1e-8:
                raise RuntimeError('complete physical bra disagrees with PySCF')
            if key == label:
                item['delta_lambda'] = _max(result.lam-old.lam)
                row['physical_residuals'] = _error(p, sp, result.lam)
                again = p.absorption(roots, tol=1e-10, check_full=True)
                np.testing.assert_allclose(again.f, result.f, atol=1e-10, rtol=0.)
            row['physical_'+label] = item
        if max(row['connected_residuals'][0], row['physical_residuals'][1]) > 1e-9:
            raise RuntimeError('failed retained equations')
        out['roots'][key] = row
        print(name, key, 'singles', out['norm'], 'f', row['connected']['f'],
              'residuals', row['connected_residuals'], row['physical_residuals'], flush=True)
    if ref.cc.t2 is not None or ref.cc.l2 is not None:
        raise RuntimeError('the pair solver populated complete amplitude arrays')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), basis=BASIS, aux=AUX,
                frozen=1, rows={})
    for name in args.cases:
        result = case(name)
        data['rows'][name] = result
        if args.out:
            args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        else:
            old = json.loads(DATA.read_text())['rows'][name]['roots']
            for key, row in result['roots'].items():
                np.testing.assert_allclose(row['energies'], old[key]['energies'],
                                           atol=1e-8, rtol=0.)
                for field in ('connected', 'physical_full', 'physical_local'):
                    if field in row:
                        # A symmetry-related pair can rotate within the two-root span.
                        np.testing.assert_allclose(row[field]['total'], old[key][field]['total'],
                                                   atol=1e-8, rtol=0.)
