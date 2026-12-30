"""Compare high-spin multi-level CCSD adjoints to fresh displaced solutions."""
import argparse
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


def check(case, kind='rohf', driver='cpu', qro_fock='average', *, steps=(8e-4, 4e-4, 2e-4)):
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
    fd = [dict(step=h, components=d, error=d['tot']-exact)
          for h, d in differences(parent, opts, dr, steps, **settings)]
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
    args = parser.parse_args()
    if args.kind == 'rohf' and args.qro_fock != 'average':
        parser.error('--qro-fock spin_blocks requires --kind qro')
    if not all(np.isfinite(x) and x > 0 for x in args.steps):
        parser.error('--steps must be positive and finite')
    record = check(args.case, args.kind, args.driver, args.qro_fock, steps=args.steps)
    text = json.dumps(record, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
