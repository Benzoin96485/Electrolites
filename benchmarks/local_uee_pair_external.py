"""Omitted-EE diagnostics on strong and weak spin pairs at fixed T."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.cc import eom_uccsd

from electrolites import local_uee_pair as ee, local_ueom, local_ueom_pair as upair
from electrolites._local_uee_pair_refine import assess
from .local_eom_pair import _max
from .local_uee_pair import AUX, CUTS, _case, _solver

DATA = Path(__file__).parent / 'data' / 'local_uee_pair_external.json'
CASES = ('small', 'triplet', 'nh', 'qro', 'rohf')
ADAPT = dict(add=3, max_steps=16, target=1e-4, coverage=.9)
NH = 'N 0 0 0; H 0 0 1.035'


def _reference(name):
    if name != 'nh':
        ref, bt, info = _case(name)
        return ref, bt.cc, info
    mol = gto.M(atom=NH, spin=2, basis='6-31g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('NH UHF failed')
    d = _solver(mf, 'qro', tight=True, ensure_minimum=True, **CUTS)
    ref = upair.from_dlpno(d)
    info = dict(name=name, atom=NH, spin=2, basis='6-31g', reference='qro',
                selection=CUTS, strong=int(ref.strong.sum()), energy=round(ref.e_reference, 11))
    return ref, local_ueom.back_transform(d).cc, info


def _pair_matrix(p, fock, occupied):
    """Projected Fock sums in the original virtual basis."""
    def f(s, i, q):
        u, x = occupied[s], fock[s]
        n = len(u)
        h = u[:, i] @ x[:n, :n] @ u[:, i]
        y = x[n:, n:]-h*np.eye(len(q))
        a = q @ q.T
        b = np.eye(len(q))-a
        return a @ y @ a+b @ y @ b

    s, t, i, j = p.key
    a, b = f(s, i, p.q), f(t, j, p.r)
    d = np.kron(a, np.eye(len(b)))+np.kron(np.eye(len(a)), b)
    if p.same:
        i, j = np.tril_indices(len(a), -1)
        r, c = i*len(a)+j, j*len(a)+i
        d = d[np.ix_(r, r)]-d[np.ix_(r, c)]
    return d


def _control(cc, x, limit, explicit):
    """Apply PySCF in canonical coordinates. Optionally build every column."""
    sp, full = x.space, limit.space
    op = eom_uccsd.EOMEESpinKeep(cc)
    imds = op.make_imds()

    def apply(rows):
        return np.stack([op.matvec(r, imds) for r in rows])

    r, dual = sp.expand(x.right), sp.expand(x.left)
    result = {}
    if explicit:
        matrix = apply(np.eye(full.size)).T
        values = np.linalg.eigvals(matrix)
        e = values[np.argsort(values.real)[:len(limit.energies)]]
        result['dense_roots'] = _max(e-limit.energies)
        y = r @ matrix.T
    else:
        y = apply(r)

    def outside(v, row):
        v = v-sp.expand(sp.compress(v))
        return full.compress(v)/np.linalg.norm(row, axis=1, keepdims=True)

    z = x.external
    right = outside(y, r)
    result['right'] = _max(np.linalg.norm(right, axis=1)-z.right_residual)
    if explicit:
        left = outside(dual @ matrix, dual)
        result['left'] = _max(np.linalg.norm(left, axis=1)-z.left_residual)
        # Each local complement is invariant under this projected Kronecker
        # sum. Solve in unsplit orbital coordinates for the omitted residual.
        m = np.diag(x.energies)
        scale = np.linalg.norm(dual, axis=1)[:, None]*np.linalg.norm(r, axis=1)[None, :]
        errors = []
        for k, (p, q) in enumerate(zip(sp.pairs, full.pairs)):
            if p.size == q.size:
                continue
            d = _pair_matrix(p, x._reference._fock, sp.occupied)
            a = np.stack([np.linalg.solve(e*np.eye(len(d))-d, row[q.sl])
                          for row, e in zip(right, x.energies)])
            term = scale*(left[:, q.sl] @ a.T)
            errors.append(_max(term.diagonal()-z.pair_shifts[:, k]))
            m += term
        result['pair'] = max(errors, default=0.)
        result['effective'] = _max(m-z.effective)
    if max(result.values()) > 1e-8:
        raise RuntimeError(f'independent matrix discrepancy {result}')
    return result


def _match(a, b):
    match = ee.track(a, b)
    return dict(order=match.order.tolist(), scores=match.scores.round(8).tolist(),
                accepted=match.accepted.tolist())


def _clusters(a, b):
    """Smallest principal cosine in each NH subspace, separately on each side."""
    result = []
    for lo, hi in ((0, 2), (2, 3), (3, 5), (5, 6)):
        result.append([round(float(a.subspace_cosines(b, range(lo, hi), left=side)[-1]), 9)
                       for side in (False, True)])
    return result


def _measure(p, x):
    """Extra host payload and time for complete residuals with or without estimates."""
    p.prepare(x.space)
    timings = {}
    for key in ('raw', 'estimate'):
        def call():
            if key == 'raw':
                return assess(p._direct, (x.right, x.left), energies=x.energies)[0]
            return p.estimate(x).shift

        times = []
        for _ in range(3):
            start = perf_counter()
            result = call()
            times.append(perf_counter()-start)
        np.testing.assert_allclose(result, x.full_residual if key == 'raw' else x.external.shift,
                                   atol=1e-11, rtol=0.)
        tracemalloc.start()
        try:
            call()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        timings[key] = dict(seconds=round(float(np.median(times)), 6), peak=peak)
    return timings


def _step(x, earlier=None):
    z = x.external
    diag = z.effective.diagonal()
    np.testing.assert_allclose(diag, x.energies+z.shift, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(np.maximum(z.right_residual, z.left_residual),
                               x.full_residual, atol=1e-9, rtol=0.)
    if np.any(abs(z.pair_shifts) > z.pair_bounds+1e-13):
        raise RuntimeError('diagonal pair bound violation')
    item = dict(dim=x.space.size, energy=x.energies.round(10).tolist(),
                shift=z.shift.round(10).tolist(), right=z.right_residual.round(9).tolist(),
                left=z.left_residual.round(9).tolist(), residual=_max(x.full_residual),
                projected=_max(x.projected_residual), cache=x.cache_bytes)
    if earlier is not None:
        item.update(_match(earlier, x))
    if len(x.energies) > 2 or earlier is None:
        item['spectrum'] = z.spectrum.real.round(10).tolist()
        item['max_imag'] = _max(z.spectrum.imag)
    return item


def _symmetry(p, path, options):
    """Keep the rank cap fixed while changing the coverage boundary tolerance."""
    from electrolites._local_uee_pair_external import FockModel
    from electrolites._local_uee_pair_refine import Select

    def report(steps):
        start = steps[0]
        rows = []
        for x in steps:
            # Compare spans. The ordering within a doublet is immaterial.
            index = ee.track(start, x).order
            levels = x.energies[index]
            gaps, groups = [], []
            for first in (0, 3):
                pair = np.arange(first, first+2)
                gaps.append(_max(np.diff(levels[pair])))
                groups.append(round(min(start.subspace_cosines(
                    x, pair, index[pair], left=side)[-1] for side in (False, True)), 8))
            rows.append(dict(dim=x.space.size, splits=gaps, cosines=groups,
                             residual=_max(x.full_residual)))
        return rows

    tol = 1e-8
    enlarged = p.refine(p.local_space(), weight='amplitude', tie_tol=tol,
                        **options, **ADAPT)
    base, tied = report(path.steps), report(enlarged.steps)
    if not enlarged.converged or max(max(r['splits']) for r in tied) > 1e-8:
        raise RuntimeError('the relaxed boundary split a symmetry multiplet')
    x = enlarged.steps[2]
    full, sp = p.full_space(), x.space
    sides = []
    for left, rows in ((False, x.right), (True, x.left)):
        r = full.project(sp, rows)
        y = p.action(full, r, left=left)-x.energies[:, None]*r
        sides.append(full._split(y/np.linalg.norm(rows, axis=1, keepdims=True))[1])
    model = FockModel(x, .01, amplitude=True)
    select = Select(sp, ADAPT['add'], ADAPT['coverage'], tie_tol=tol)
    for k, pair in enumerate(sp.pairs):
        samples = model.observe(k, pair, [z[pair.key] for z in sides])
        if samples is not None:
            select.observe(pair, samples)
    ranked = sorted(select.candidates)
    weights = np.array([-c[0] for c in ranked])
    j = np.searchsorted(np.cumsum(weights), ADAPT['coverage']*weights.sum())
    boundary = [dict(weight=float(-w), label=key, counts=counts)
                for w, key, counts in ranked[j:j+2]]
    if select.finish().size != tied[3]['dim']:
        raise RuntimeError('complete action and streamed adaptive domains differ')
    print('NH boundary', boundary, 'steps', base[3], tied[3], flush=True)
    return dict(tie_tol=tol, strict=base, tied=tied, boundary=boundary)


def case(name, *, all_dense=False):
    ref, cc, info = _reference(name)
    p = ee.Problem(ref, mode='projected', batch_mb=128.)
    local, full = p.local_space(), p.full_space()
    nroots = 6 if name == 'nh' else 2
    options = dict(nroots=nroots, tol=1e-9, max_cycle=160, max_space=90, estimate=True)
    limit = p.solve(full, **options)
    np.testing.assert_array_equal(limit.external.shift, 0.)
    info.update(full=full.size, limit=limit.energies.round(11).tolist(),
                limit_residual=_max(limit.full_residual))
    for weight in ('amplitude', 'residual'):
        start = perf_counter()
        path = p.refine(local, weight=weight, **ADAPT, **options)
        time = perf_counter()-start
        x = path.steps[0]
        if not path.converged or _max(path.steps[-1].energies-limit.energies) > 1e-6:
            raise RuntimeError('check residuals and root identity')
        steps = [_step(v, path.steps[i-1] if i else None) for i, v in enumerate(path.steps)]
        info[weight] = dict(steps=steps, warnings=list(path.warnings), seconds=round(time, 5))
        print(name, weight, [s['dim'] for s in steps], 'residual', steps[-1]['residual'],
              'seconds', round(time, 3), flush=True)
        if weight == 'amplitude':
            z = x.external
            info.update(min_gap=z.minimum_gap.round(9).tolist(),
                        right_norm=z.right_norm.round(9).tolist(),
                        left_norm=z.left_norm.round(9).tolist(),
                        strong_shifts=z.pair_shifts[:, z.strong].sum(axis=1).round(10).tolist(),
                        bound=z.bound.round(10).tolist(), strong_blocks=int(z.strong.sum()),
                        blocks=len(z.strong), local_to_full=_match(x, limit),
                        cost=_measure(p, x))
            if name == 'nh':
                info.update(subspaces=_clusters(x, limit), symmetry=_symmetry(p, path, options))
            info['matrix'] = _control(cc, x, limit, all_dense or full.size <= 1200)
            print(name, info['matrix'], flush=True)
    if ref.cc.t2 is not None:
        raise RuntimeError('materialized a complete ground T2')
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--all-dense', action='store_true')
    args = parser.parse_args()
    data = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), aux=AUX, frozen=1,
                options=ADAPT, rows={})
    for name in args.cases:
        result = case(name, all_dense=args.all_dense)
        data['rows'][name] = result
        if args.out:
            args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        else:
            old = json.loads(DATA.read_text())['rows'][name]
            np.testing.assert_allclose(result['limit'], old['limit'], atol=1e-8, rtol=0.)
            # Degenerate roots may rotate and change later selection steps.
            for weight in ('amplitude', 'residual'):
                a, b = (x[weight]['steps'][0] for x in (result, old))
                for key in ('energy', 'spectrum'):
                    np.testing.assert_allclose(a[key], b[key], atol=1e-8, rtol=0.)


if __name__ == '__main__':
    main()
