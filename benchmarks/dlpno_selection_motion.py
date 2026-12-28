"""Measure CC PNO motion under a nuclear displacement and test specific rank edits.

A pilot replays only the local MP2 calculation. Each pair's candidate spaces
are nested in the same retained MP2 space. The tail is the MP2 correction
introduced by the CC truncation, counted once per ordered pair. Its curvature
is a diagnostic only. Recompute the coupled energy to measure an intervention.

Example using an existing center selection (otherwise built at the center)::

    python benchmarks/dlpno_selection_motion.py center.xyz direction.txt \
        --anchor center.ref --steps .0002 .001 --check

The first step determines a single set of pair indices for all stencils.
Use --control for an independent low-speed comparison or --pair I J for
explicit edits. --preview estimates the new subspaces without displaced CC.
No rank choice is made by comparing final energies.
"""
import argparse
from dataclasses import dataclass
import json

import numpy as np
from pyscf import gto
from pyscf.data import elements

from electrolites.dlpno.selection import Selection, SelectionError, _Decisions, _json, _prepare

if __package__:
    from .dlpno_selection_curvature import CM2, _solver, curvature, direction, local, reference
else:
    from dlpno_selection_curvature import CM2, _solver, curvature, direction, local, reference


@dataclass(frozen=True)
class Pair:
    frame: np.ndarray
    occupations: np.ndarray
    tail: np.ndarray


@dataclass(frozen=True)
class Pilot:
    mol: object
    virtual: np.ndarray
    pairs: dict


def pair_spectrum(t, k, basis, diagonal):
    """Resolve the density and MP2 contraction before CC canonicalization."""
    tilde = 2 * t - t.T
    density = tilde @ t.T + tilde.T @ t
    if diagonal:
        density *= .5
    occupations, u = np.linalg.eigh(density)
    u = u[:, ::-1]
    products = (u.T @ k @ u) * (u.T @ tilde @ u)
    retained = np.diag(products.cumsum(axis=0).cumsum(axis=1))
    tail = (1 if diagonal else 2) * (retained[-1] - retained)
    frame = basis @ u
    if not np.allclose(frame.T @ frame, np.eye(len(t)), atol=1.e-7, rtol=0.):
        raise SelectionError('Pair is outside the orthonormal virtual space')
    # Preserve all leading column spans while removing roundoff in the metric.
    return Pair(np.linalg.qr(frame)[0], occupations[::-1], tail)


def pilot(mf, level, snapshot):
    """Use the same localizer, MP2 cutoffs and tracking as an energy replay."""
    base, _, _, _, choices = _prepare(_solver(mf, level), snapshot, 'project', .98)
    base._selection = _Decisions(choices, True)
    base.stop_after = 'mp2'
    if not np.isfinite(base.kernel()):
        raise FloatingPointError('Nonfinite local MP2 energy')
    virtual = mf.mo_coeff[:, mf.mol.nelectron // 2:]
    to_virtual = virtual.T @ mf.get_ovlp()
    pairs = {}
    for p, (i, j) in enumerate(base.pl.pairs):
        if i > j:
            continue
        basis = to_virtual @ base.orb.C_pao[:, base.pao[p]] @ base.X[p]
        pairs[int(i), int(j)] = pair_spectrum(base.T[p], base.K[p], basis, i == j)
    return Pilot(mf.mol, virtual, pairs)


def align(center, other):
    """Map the displaced RHF virtual frame into center coordinates by polar alignment."""
    if center.pairs.keys() != other.pairs.keys():
        raise SelectionError('Occupied pair lists differ')
    s = gto.intor_cross('int1e_ovlp', center.mol, other.mol)
    overlap = center.virtual.T @ s @ other.virtual
    if overlap.shape[0] != overlap.shape[1]:
        raise SelectionError('Virtual dimensions differ')
    u, sigma, vt = np.linalg.svd(overlap)
    if sigma.min() < .98:
        raise SelectionError('Virtual subspace overlap too small')
    return u @ vt, float(sigma.min())


def resolved(steps, frames, ranks, step, mass):
    """Measure rank boundaries using projectors in one orthonormal frame.

    Divide Frobenius norms by sqrt(2) so the distance between projectors is
    the Euclidean norm of the sines of their principal angles. The centered
    second difference also sees excursions with equal plus/minus projectors.
    """
    if not (0 < step < np.inf and 0 < mass < np.inf):
        raise ValueError('Expected positive finite step and mass')
    if len(steps) != 3 or len(frames) != 3:
        raise ValueError('Expected minus, center and plus')
    minus, center, plus = steps
    n = len(center.occupations)
    if any(q.frame.shape != center.frame.shape for q in steps):
        raise SelectionError('Pair dimensions differ on the stencil')
    q = [a @ p.frame for a, p in zip(frames, steps)]
    records = []
    for r in ranks:
        if not 1 <= r <= n:
            raise SelectionError(f'Rank {r} outside retained MP2 dimension {n}')
        gap = None
        if r < n:
            gap = float(center.occupations[r-1] - center.occupations[r])
            for item in steps:
                o = item.occupations
                if abs(o[r-1] - o[r]) <= 32*n*np.finfo(float).eps*max(abs(o)):
                    raise SelectionError(f'Rank {r} splits a degenerate PNO block')
        pm, p0, pp = (f[:, :r] @ f[:, :r].T for f in q)
        dm, dp = pm - p0, pp - p0
        tail = ((minus.tail[r-1] - center.tail[r-1]) +
                (plus.tail[r-1] - center.tail[r-1]))
        records.append(dict(rank=int(r), dimension=n, gap=gap,
                            speed_per_bohr=float(np.linalg.norm(dp-dm)/(2*np.sqrt(2)*step)),
                            bend_per_bohr2=float(np.linalg.norm(dp+dm)/(np.sqrt(2)*step**2)),
                            excursion=float(max(np.linalg.norm(dp), np.linalg.norm(dm))/np.sqrt(2)),
                            tail_cm2=float(tail * CM2 / (mass * step**2))))
    return records


def measure(samples, snapshot, step, mass, *, only=None):
    """One row per unique occupied pair at the specified, fixed CC rank."""
    minus, center, plus = samples
    left, a = align(center, minus)
    right, b = align(center, plus)
    frames = left, np.eye(left.shape[0]), right
    choices = snapshot._decode()['choices']
    rows = []
    for pair in sorted(center.pairs if only is None else only):
        rank = choices['pno_cc/%d,%d' % pair]
        spaces = [s.pairs[pair] for s in samples]
        row, = resolved(spaces, frames, [rank], step, mass)
        rows.append(dict(pair=pair, **row))
    return dict(min_virtual_overlap=min(a, b), pairs=rows)


def leaders(rows, quantity, tie=.001):
    """Keep near ties including symmetry partners, irrespective of pair order."""
    if quantity not in ('speed_per_bohr', 'bend_per_bohr2', 'tail_cm2'):
        raise ValueError('Unknown ranking statistic')
    if not 0 <= tie < 1:
        raise ValueError('Invalid relative tie tolerance')
    peak = max((abs(row[quantity]) for row in rows), default=0.)
    if peak == 0:
        return ()
    return tuple(sorted(row['pair'] for row in rows if abs(row[quantity]) >= peak*(1-tie)))


def controls(rows, selected, increment=1):
    """Match low-speed pairs without replacement by diagonal type, rank, then label."""
    by_pair = {row['pair']: row for row in rows}
    median = np.median([row['speed_per_bohr'] for row in rows])
    pool = {key for key, row in by_pair.items() if key not in selected
            and row['speed_per_bohr'] <= median and row['rank'] + increment <= row['dimension']}
    matched = []
    for i, j in sorted(selected):
        if not pool:
            raise SelectionError('Too few low-speed pairs for a matched control')
        rank = by_pair[i, j]['rank']

        def cost(key):
            return ((i == j) != (key[0] == key[1]), abs(by_pair[key]['rank'] - rank), key)

        choice = min(pool, key=cost)
        matched.append(choice)
        pool.remove(choice)
    return tuple(sorted(matched))


def increase(snapshot, pairs, increment):
    """Change only the specified CC ranks, subject to normal replay guards."""
    if type(increment) is not int or increment < 1:
        raise ValueError('Expected a positive integer rank increment')
    data = snapshot._decode()
    d = data['choices']
    seen = set()
    for i, j in pairs:
        if i > j or (i, j) in seen or 'pno_cc/%d,%d' % (i, j) not in d:
            raise ValueError(f'Expected unique ordered pair labels, got {(i, j)}')
        seen.add((i, j))
        key = 'pno_cc/%d,%d' % (i, j)
        new = d[key] + increment
        if new > d['pno_mp2/%d,%d' % (i, j)]:
            raise SelectionError(f'Insufficient retained MP2 space for pair {(i, j)}')
        d[key] = new
    return Selection(_json(data))


def study(mol, vector, masses, steps, level='normal', anchor=None, *,
          score='speed_per_bohr', pairs=None, increment=1, control=False, preview=False, check=False):
    """Select once at the first step, and keep the exact same edits at every step."""
    if len(masses) != mol.natm or not steps or not all(0 < h < np.inf for h in steps):
        raise ValueError('Expected matching masses and positive finite steps')
    if type(increment) is not int or increment < 1:
        raise ValueError('Expected a positive integer rank increment')
    if pairs is not None and control:
        raise ValueError('Specify either explicit pairs or matched controls')
    v, mass = direction(vector, masses)
    x = mol.atom_coords()
    mf = reference(mol)
    if anchor is None:
        _, result = local(mf, level)
        anchor = result.selection
    elif not np.allclose(anchor._decode()['xyz'], x, atol=1.e-9, rtol=0.):
        raise SelectionError('Use the anchor geometry as the center')
    middle = pilot(mf, level, anchor)
    selected = None
    preview = preview or check or pairs is not None or increment != 1
    for index, h in enumerate(steps):
        ends = [reference(mol.set_geom_(x + sign*h*v, unit='Bohr', inplace=False))
                for sign in (-1, 1)]
        samples = pilot(ends[0], level, anchor), middle, pilot(ends[1], level, anchor)
        record = measure(samples, anchor, h, mass)
        if selected is None:
            selected = (tuple(map(tuple, pairs)) if pairs is not None
                        else leaders(record['pairs'], score))
            if control:
                selected = controls(record['pairs'], selected, increment)
            if preview:
                if not selected:
                    raise ValueError('No pair selected for the rank edit')
                expanded = increase(anchor, selected, increment)
        record.update(step_bohr=h, effective_mass_u=mass, selected=selected,
                      selected_at_bohr=steps[0])
        if preview:
            after = measure(samples, expanded, h, mass, only=selected)
            record['edited_pairs'] = after['pairs']
            old = {r['pair']: r['tail_cm2'] for r in record['pairs']}
            record['change_tail_cm2'] = sum(r['tail_cm2'] - old[r['pair']]
                                            for r in after['pairs'])
        if check:
            if index == 0:
                branches = {'original': anchor, 'expanded': expanded}
                centers = {name: local(mf, level, snap)[0] for name, snap in branches.items()}
            values = {}
            for name, snap in branches.items():
                minus, plus = [local(point, level, snap)[0] for point in ends]
                values[name] = curvature(minus, centers[name], plus, h, mass)
            change = {k: v1 - values['original']['terms_cm2'][k]
                      for k, v1 in values['expanded']['terms_cm2'].items()}
            record.update(energies=values, change_cm2=sum(change.values()),
                          component_changes_cm2=change)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xyz', help='neutral closed-shell XYZ in angstrom')
    parser.add_argument('vector', help='N rows of three Cartesian components')
    parser.add_argument('--basis', default='cc-pvdz')
    parser.add_argument('--masses', type=float, nargs='+', help='isotope masses in u')
    parser.add_argument('--steps', type=float, nargs='+', default=[.0002, .001])
    parser.add_argument('--level', default='normal', choices=['loose', 'normal', 'tight', 'very_tight'])
    parser.add_argument('--anchor', help='selection from a matching center calculation')
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument('--score', choices=['speed_per_bohr', 'bend_per_bohr2', 'tail_cm2'],
                        default='speed_per_bohr')
    choose.add_argument('--pair', metavar=('I', 'J'), nargs=2, type=int, action='append',
                        help='zero-based pair (repeat for a group, implies --preview)')
    choose.add_argument('--control', action='store_true',
                        help='match the fastest group with low-speed pairs')
    parser.add_argument('--increment', type=int, default=1,
                        help='ranks per selected pair (nondefault values imply --preview)')
    parser.add_argument('--preview', action='store_true',
                        help='also measure the increased ranks without a displaced CC solve')
    parser.add_argument('--check', action='store_true', help='recompute both coupled energies')
    args = parser.parse_args()
    mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
    mass = args.masses or mol.atom_mass_list(mass_table=elements.COMMON_ISOTOPE_MASSES)
    anchor = Selection.load(args.anchor) if args.anchor else None
    pairs = None if args.pair is None else list(map(tuple, args.pair))
    for record in study(mol, np.loadtxt(args.vector, ndmin=2), mass, args.steps,
                        args.level, anchor, score=args.score, pairs=pairs,
                        increment=args.increment, control=args.control, preview=args.preview,
                        check=args.check):
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
