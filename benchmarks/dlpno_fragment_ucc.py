"""Compare high-spin multi-level CCSD adjoints to fresh displaced solutions."""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, TRIMER, topology
from benchmarks.dlpno_fragment_open import differences, problem as mp2_problem, solve


CASES = ('doublet', 'triplet', 'nh2', 'early', 'near', 'full')


def problem(case):
    if case in ('near', 'full'):
        # Almost axial H2...H separates virtual-block degeneracy from
        # a PNO selection boundary. The off-axis control is untruncated.
        atoms = ('H 0 0 0; H 0 0 .77; H .0001 0 2.83' if case == 'near'
                 else ';'.join(TRIMER.split(';')[:3]))
        mol = gto.M(atom=atoms, spin=1, basis='def2-svp', verbose=0)
        opts = dict(CONVERGENCE, auxbasis='def2-svp-ri', fragments=[[0, 1], [2]],
                    F_CUT=0., T_CUT_ITER=0., T_CUT_DO_UV=0., T_CUT_DO=0., T_CUT_MKN=0.,
                    T_CUT_MKN_PRE=0., T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0.,
                    T_CUT_PRE=0., T_CUT_DO_IJ=0., T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.,
                    T_CUT_TRACE=0., T_CUT_ENERGY=0., MIN_PNOS=1, T_CUT_PNO_DIAG_SCALE=1.,
                    T_CUT_PNO_MP2=0., T_CUT_PNO=0., pair_levels={})
        if case == 'near':
            opts['pair_levels'] = {(0, 0): dict(T_CUT_PNO=1e-5),
                                   (0, 1): dict(T_CUT_PNO=1e-6)}
        return mol, opts
    if case not in CASES:
        raise ValueError(case)
    mol, opts = mp2_problem('doublet' if case == 'early' else case)
    opts.update(T_CUT_PAIRS=0., T_CUT_PNO=1e-4, T_CUT_TRACE=0.,
                T_CUT_ENERGY=0., T_CUT_DO_UV=1e-7, T_CUT_PNO_MP2=1e-7,
                T_CUT_PNO_DIAG_SCALE=1.)
    opts['pair_levels'].update({
        (0, 0): dict(T_CUT_PNO=1e-5), (1, 1): dict(T_CUT_PNO=2e-4),
        (1, 2): dict(T_CUT_PAIRS=1., T_CUT_PNO=1e-5),
        (0, 1): dict(T_CUT_PNO=2e-6, T_CUT_PNO_MP2=1e-8, T_CUT_DO=0., T_CUT_MKN=0.)})
    if case == 'early':
        opts['pair_levels'][1, 2] = dict(T_CUT_PAIRS_MP2=.2)
    return mol, opts


def direction(mol, seed=344):
    vector = np.random.default_rng(seed).normal(size=(mol.natm, 3))
    return vector/np.linalg.norm(vector)


def _targets(plan):
    # Cross-check closure two ways and follow one nonzero entry per term.
    yield None, 'reference'
    yield None, None
    for pair in combinations_with_replacement(range(plan.nfrag), 2):
        yield pair, None
    for term, v in plan.pair_terms.items():
        yield None, term
        if np.any(v):
            where = np.unravel_index(np.argmax(abs(v)), v.shape)
            yield tuple(map(int, where)), term


def _values(s, targets):
    rows = dict(s.e)
    for pair, term in targets:
        if term == 'reference':
            rows[pair, term] = s.e['ref']
        else:
            terms = s.fragment_plan.pair_terms
            a = sum(terms.values()) if term is None else terms[term]
            rows[pair, term] = a.sum() if pair is None else a[pair]
    return rows


def component_checks(method, g, dr, targets, displaced):
    """Use one adjoint per scalar objective. Check both additive partitions."""
    by_pair = np.zeros_like(g)
    by_term = np.zeros_like(g)
    entries = []
    for pair, term in targets:
        component = method.fragment_kernel(pair, term=term)
        if term == 'reference':
            ref = component
        elif pair is None and term is None:
            corr = component
        elif pair is None:
            by_term += component
        elif term is None:
            by_pair += component
        deriv = float(np.sum(component * dr))
        errors = [row[pair, term]-deriv for row in displaced]
        entries.append(dict(pair=pair, term=term, energy=method.energy,
                            derivative=deriv, errors=errors))
    return dict(entries=entries, from_pairs=float(np.max(abs(ref+by_pair-g))),
                from_terms=float(np.max(abs(ref+by_term-g))),
                from_correlation=float(np.max(abs(ref+corr-g))))


def check(case, kind='rohf', driver='cpu', qro_fock='average', *,
          steps=(8e-4, 4e-4, 2e-4), components=False):
    mol, opts = problem(case)
    opts['qro_fock'] = qro_fock
    settings = dict(kind=kind, driver=driver, ccsd=True)
    parent = solve(mol, opts, **settings)
    s = getattr(parent, 'solver', parent)
    signature = topology(s)
    dense = parent.nuc_grad_method(integral_backend='dense')
    g = dense.kernel()
    gpu = driver != 'cpu'
    local = parent.nuc_grad_method(integral_backend='local', ri_backend='gpu' if gpu else 'cpu',
                                   backend='cupy' if gpu else 'numpy')
    gl = local.kernel()
    dr = direction(mol)
    exact = float(np.sum(g*dr))
    targets = list(_targets(s.fragment_plan)) if components else []
    fd, displaced = [], []
    for h, row in differences(parent, opts, dr, steps, collect=lambda v: _values(v, targets),
                              **settings):
        fd.append(dict(step=h, components={k: row[k] for k in s.e}, error=row['tot']-exact))
        displaced.append(row)
    parts = component_checks(local, g, dr, targets, displaced) if components else None
    if topology(s) != signature:
        raise RuntimeError('The response mutated the parent selection')
    # Include both spin cases. Degeneracy inside one retained space
    # should not create a pole in the physical orbital response.
    gap = min((float(np.min(np.diff(e))) for e in (*s.ea, *s.eb) if len(e) > 1),
              default=None)
    return dict(case=case, kind=kind, driver=driver, qro_fock=qro_fock, ncore=s.ncore,
                nsomo=s.ns, energies={k: float(v) for k, v in s.e.items()},
                fragments=dense.diagnostics['fragments'], spin_links=len(signature['links']),
                virtual_gap=gap, gradient=g.tolist(), projected_derivative=exact,
                max_local_difference=float(np.max(abs(g-gl))),
                fragment_derivatives=parts,
                translation=float(np.max(abs(g.sum(axis=0)))),
                torque=float(np.max(abs(np.cross(mol.atom_coords(), g).sum(axis=0)))),
                finite_differences=fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--kind', choices=('rohf', 'qro'), default='rohf')
    parser.add_argument('--qro-fock', choices=('average', 'spin_blocks'), default='average')
    parser.add_argument('--driver', choices=('cpu', 'gpu', 'gpu-scf'), default='cpu')
    parser.add_argument('--steps', nargs='+', type=float, default=(8e-4, 4e-4, 2e-4))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--components', action='store_true',
                        help='also check individual fragment pairs and energy terms')
    args = parser.parse_args()
    if args.kind == 'rohf' and args.qro_fock != 'average':
        parser.error('--qro-fock spin_blocks requires --kind qro')
    if not all(np.isfinite(x) and x > 0 for x in args.steps):
        parser.error('--steps must be positive and finite')
    record = check(args.case, args.kind, args.driver, args.qro_fock, steps=args.steps,
                   components=args.components)
    text = json.dumps(record, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
