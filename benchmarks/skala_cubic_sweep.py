"""Field refinement around the high-curvature NH₂ level 1 solution.

E is the SCF energy before the explicit nuclear term -F dot sum_A(Z_A R_A).
The dipole and gradient in p include the nuclear terms.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_cubic_check import (_field_run, _minimum, _property, _scf, MOLECULES,
                                          reference_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', action='store_true')
    opts = parser.parse_args()
    opts.device = 'cpu'
    model = reference_model(opts.checkpoint) if opts.reference else None
    _, atom, spin = next(case for case in MOLECULES if case[0] == 'amidogen')
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)
    mf = _scf(mol, opts, 1, model)
    axis = np.array([2., -2., 1.])/3
    dm0 = mf.make_rdm1()
    steps = [2**p*.001 for p in (-3, -2, -1, 0, -4, -5, -6, -7)] if opts.reference else [
        .000125, .00003125, .001]
    results = []
    for shift in [0., *(s*h for h in steps for s in (1., -1.))]:
        trial = _field_run(mf, axis*shift) if shift else mf
        dm = trial.make_rdm1()
        f = trial.get_fock(vhf=trial.get_veff(mol, dm), dm=dm)
        residual = abs(trial.get_grad(trial.mo_coeff, trial.mo_occ, fock=f)).max()
        values = _property(trial, axis*shift)
        row = dict(F=shift, cycles=trial.cycles, E=trial.e_tot, spin=trial.spin_square()[0],
                   res=residual, ov=_minimum(mf, trial), dp=abs(dm-dm0).max(), p=values)
        if not opts.reference:
            row['alpha'] = trial.polarizability(tol=1.e-8)['dipole_dipole'].tolist()
        print(shift, row['cycles'], row['res'], row['ov'], flush=True)
        results.append(row)
        opts.out.write_text(json.dumps(results, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
