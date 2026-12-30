"""Separate RI population and pair-density conventions in two RHF trimers.

For the two single changes use the original ordered-density solver,
with either an independent gross-population construction or the equivalent
half-threshold comparison. For both changes together use the public option.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, TAIL, problem, solve
from benchmarks.dlpno_fragment_orca import _run, deck, result
from electrolites.dlpno.reference_cpu import CPUDLPNO


class _GrossOnly(CPUDLPNO):
    def setup(self):
        super().setup()
        c = self.orb.C_lmo
        sc = self.orb.S @ c
        # Independent reference using explicit sums over atomic AO slices.
        self.mkn = np.array([np.sum(c[i:j]*sc[i:j], axis=0)
                             for i, j in self.mol.aoslice_by_atom()[:, 2:]])


def _control(base, *, mixed, gross, unordered):
    factor = .5 if unordered else 1.
    tight = dict(pno='tight', T_CUT_PNO_MP2=factor*1e-9)
    rules = {(0, 0): tight, (0, 1): tight, (2, 2): 'hf', (0, 2): TAIL} if mixed else None
    groups = [np.flatnonzero(base.fragment_plan.atom_fragment == i) for i in range(3)]
    cls = _GrossOnly if gross else CPUDLPNO
    d = cls(base.mf, triples=None, c_lmo=base.orb.C_lmo, fragments=groups, pair_levels=rules,
            frozen_core=False, auxbasis='def2-svp-ri', T_CUT_PNO_MP2=factor*1e-8,
            T_CUT_PNO_DIAG_SCALE=1., T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.,
            T_CUT_PAIRS_MP2=0., MIN_PNOS=1, **CONVERGENCE)
    d.stop_after = 'mp2'
    d.kernel()
    return d


def run(root, executable=None):
    if executable is not None:
        root.mkdir(parents=True, exist_ok=False)
    for system, case in (('h6', 'gross'), ('helium', 'helium')):
        for mode in ('uniform', 'mix'):
            mol, opts = problem(case)
            mixed = mode == 'mix'
            if not mixed:
                opts.update(pair_levels=None)
            text = deck(system, mode).replace('%mp2', '%method Z_Tol 1e-10 end\n%mp2\n ZLoc_Tol 1e-10')
            path = root / f'{system}-{mode}'
            _run(path, executable, text)
            native = result(path)
            if not native['normal'] or 'gradient' not in native:
                raise RuntimeError(f'ORCA failed to return a gradient at {path}')
            base = solve(mol, opts)
            controls = {}
            for gross, unordered in ((False, False), (False, True), (True, False), (True, True)):
                name = ('gross' if gross else 'weighted') + ('_unordered' if unordered else '_ordered')
                s = base if gross and unordered else _control(
                    base, mixed=mixed, gross=gross, unordered=unordered)
                g = s.nuc_grad_method(method='adjoint').kernel()
                ids = [p for p, (i, j) in enumerate(s.pl.pairs) if i <= j]
                controls[name] = dict(
                    energy=float(s.e['tot']), energy_error=float(s.e['tot']-native['energy']),
                    max_gradient_error=float(np.max(abs(g-native['gradient']))),
                    mean_aux=float(np.mean([len(s.ribfs[p]) for p in ids])),
                    mean_pno=float(np.mean([s.X[p].shape[1] for p in ids])))
            yield dict(system=system, mode=mode, native=native, controls=controls)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--orca', type=Path, help='omit to reprocess existing native files')
    args = p.parse_args()
    executable = args.orca.resolve(strict=True) if args.orca else None
    print(json.dumps(list(run(args.root, executable)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
