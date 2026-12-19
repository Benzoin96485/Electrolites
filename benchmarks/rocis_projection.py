"""Audit ORCA 7 DoPNO shifts, full-space projection and compact reconstruction."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from electrolites import rocis, rocis_convergence
from .rocis_pno import options, reference, solve
from .rocis_pno_orca import DATA


def series(rows):
    full = rows['full']
    key = reference(full['input'])
    mf = solve(key)
    mult = mf.mol.spin+1
    if not mf.converged or abs(mf.e_tot-full['scf']) > 5.e-4:
        raise ValueError('unmatched SCF reference')

    def gaps(row):
        roots = np.array([e for m, e in row['roots'] if m == mult])
        return roots[1:]-roots[0]

    def peak(x):
        return float(np.max(np.abs(x)))

    points = {k: row for k, row in rows.items() if k != 'full'}
    base = gaps(full)
    opts = options(full)
    selections = []
    for row in points.values():
        kw = options(row)
        selections.append(kw.pop('pno'))
        if (kw != opts or reference(row['input']) != key
                or abs(row['scf']-full['scf']) > 1.e-8
                or len(gaps(row)) != len(base)
                or selections[-1].atoms != selections[0].atoms):
            raise ValueError('inconsistent controls')
    result = rocis_convergence.analyze(mf, len(base), pno=selections[0],
                                       cutoffs=[p.cutoff for p in selections], **opts)
    out = {}
    for case, pno, point in zip(points, selections, result['points']):
        row = rows[case]
        obs = gaps(row)-base
        direct = replace(pno, project_dft=opts['dftcis'] is not None)
        compact = rocis.analyze(mf, len(base), pno=direct, **opts)
        info = point['pno']
        out[case] = dict(cutoff=pno.cutoff, before=row['before'], after=row['after'],
                         retained=info['retained'], roots=len(base), orca=obs.tolist(),
                         truncation=point['truncation'].tolist(),
                         rebuilding=point['rebuilding'].tolist(), total=point['total'].tolist(),
                         min_weight=float(min(point['retained_weight'][1:])),
                         shift_error=peak(point['total']-obs),
                         projection_error=peak(compact['energy']-point['projected']['energy']),
                         strength_error=peak(compact['f_length']-point['projected']['f_length']))
    return out


def audit(data, workers=1):
    groups = defaultdict(dict)
    for name, row in data.items():
        if (name.startswith('sweep1/') or
                (name.startswith('basis1/') and 'def2-TZVP' in row['input'])):
            label, suffix = name.rsplit('-', 1)
            groups[label][suffix] = row
    with get_context('spawn').Pool(workers) as pool:
        return dict(zip(groups, pool.map(series, groups.values(), chunksize=1)))


def _rotation(parent, reduced, n, rank):
    """Recover rotated virtuals from paired files in the same AO convention."""
    from scipy.linalg import polar
    no = len(parent)-n
    if (parent.shape != (len(parent), len(parent)) or parent.shape != reduced.shape
            or not 0 < rank <= n < len(parent)):
        raise ValueError('unexpected orbital dimensions')
    # ORCA can reorder the occupied columns, store tiny PNO populations
    # in the occupation field and zero discarded MO columns. Only read
    # the retained virtual columns. The AO order and phases cancel.
    x = np.linalg.solve(parent, reduced[:, no:no+rank])
    q, metric = polar(x[no:])
    if max(abs(x[:no]).max(), abs(metric-np.eye(rank)).max()) > 1.e-8:
        raise ValueError('expected an isometry into the input virtual space')
    return q


def replay(root, name, row):
    """Recompute PNOs and then substitute ORCA's virtuals at fixed SCF."""
    from pyscf.tools import molden
    from scipy.linalg import null_space
    from .rocis_pno_replay import imported_reference

    mf = imported_reference(root, name, row)
    path = root/name
    if 'ORCA TERMINATED NORMALLY' not in (path/'calc.out').read_text():
        raise ValueError('incomplete ORCA run')
    with redirect_stdout(sys.stderr):
        (a, _, c, *_), (b, _, d, *_) = [
            molden.load(str(path/(s+'.molden.input')), verbose=0)
            for s in ('calc', 'calc.rocispno')]
    if (a.ao_labels() != b.ao_labels() or not np.allclose(a.atom_coords(), b.atom_coords())
            or np.count_nonzero(mf.mo_occ == 0) != row['before']):
        raise ValueError('unexpected Molden files')
    q = _rotation(c, d, row['before'], row['after'])
    opts = options(row)
    opts['stationarity_tol'] = 1.e-5
    roots = np.array([e for m, e in row['roots'] if m == mf.mol.spin+1])
    gaps = roots[1:]-roots[0]
    local = rocis.analyze(mf, len(gaps), **opts)
    r = local['pno']['rotation']
    if r.shape != q.shape:
        raise ValueError('unequal PNO ranks')
    trial = mf.copy()
    trial.mo_coeff = mf.mo_coeff.copy()
    no = len(c)-len(q)
    trial.mo_coeff[:, no:] = mf.mo_coeff[:, no:] @ np.column_stack([q, null_space(q.T)])
    del opts['pno']
    opts['orbwin'] = (*opts['orbwin'][:3], no+q.shape[1]-1)
    exported = rocis.analyze(trial, len(gaps), **opts)
    return dict(rank=q.shape[1], residual=local['orbital_residual'],
                projector_distance=np.linalg.norm(q @ q.T-r @ r.T),
                recomputed=max(abs(local['energy']-gaps)),
                exported=max(abs(exported['energy']-gaps)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--orbitals', type=Path, help='replay paired ORCA Molden exports')
    args = parser.parse_args()
    cases = json.loads(DATA.read_text())
    if args.orbitals:
        names = [k for k, row in cases.items() if k.endswith('-0') and
                 (k.startswith('sweep1/nh2-') or
                  (k.startswith('basis1/') and 'def2-TZVP' in row['input']))]
        result = {k: replay(args.orbitals, k, cases[k]) for k in names}
    else:
        result = audit(cases, args.workers)
    print(json.dumps(result, indent=2, allow_nan=False))
