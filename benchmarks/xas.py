"""Core-window X-ray absorption against ORCA 7.0.0 electric dipole spectra."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from electrolites import xas

CASES = json.loads(Path(__file__).with_name('data').joinpath('xas_orca7.json').read_text())['cases']


def reference(name, gpu=False, level=5):
    return build_reference(CASES[name], gpu, level)


def build_reference(case, gpu=False, level=5):
    atoms = case['input'].split('* xyz ')[1].splitlines()[1:-1]
    mol = gto.M(atom=';'.join(atoms), basis='def2-svp', verbose=0)
    hf = case['xc'] == 'rhf'
    mf = scf.RHF(mol) if hf else dft.RKS(mol, xc=case['xc'])
    if gpu:
        mf = mf.to_gpu()
    if not hf:
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    return mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)


def response(mf, case):
    if hasattr(mf.mo_coeff, 'get'):
        from gpu4pyscf import tdscf
    else:
        from pyscf import tdscf
    td = mf.TDA() if case['tda'] else mf.TDHF() if case['xc'] == 'rhf' else tdscf.rks.TDDFT(mf)
    return td.set(nstates=len(case['energy']), singlet=True, conv_tol=1e-9)


def deviations(result, ref):
    errors = {}
    for key in ('energy', 'f_length', 'f_velocity', 'dipole', 'velocity'):
        x, y = np.asarray(result[key]), np.asarray(ref[key])
        if x.shape != y.shape:
            raise ValueError('unmatched states')
        if x.ndim == 1:
            errors[key] = float(abs(x-y).max())
        else:
            # Each comparison permits one global phase per transition vector.
            errors[key] = float(np.minimum(abs(x-y).max(axis=1), abs(x+y).max(axis=1)).max())
    return errors


def run(names, gpu=False, level=5, repeats=1):
    groups = {}
    for name in names:
        case = CASES[name]
        key = (case['input'].split('* xyz ')[1], case['xc'])
        groups.setdefault(key, []).append(name)
    for labels in groups.values():
        start = perf_counter()
        mf = reference(labels[0], gpu, level)
        scf_s = perf_counter()-start
        for name in labels:
            case = CASES[name]
            for rep in range(repeats):
                td = response(mf, case)
                start = perf_counter()
                r = xas.analyze(td, case['window'])
                seconds = perf_counter()-start
                row = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()}
                row.update(name=name, reference=labels[0], rep=rep, nao=mf.mol.nao, level=level,
                           scf_s=scf_s, xas_s=seconds, errors=deviations(r, case))
                print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    run(args.names or CASES, args.gpu, args.level, args.repeats)
