"""RHF CCSD(2)F12 against archived ORCA 7.0.0 energies, in hartree.

    python -m benchmarks.ccsd_f12 [--gpu]
    python -m benchmarks.ccsd_f12 --fitting --basis D
    python -m benchmarks.ccsd_f12 --write-inputs /scratch/d06 --basis D
    python -m benchmarks.ccsd_f12 --check-outputs /scratch/d06 --basis D
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import cc
from pyscf.cc import dfccsd

from benchmarks.mp2_f12 import DATA as MP2_DATA, FITTING, reference
from electrolites.ccsd_f12 import CCSDF12

DATA = MP2_DATA.with_name('ccsd_f12_orca7.json')
METHODS = {'conv': 'F12-CCSD(T)', 'ri': 'F12/RI-CCSD(T)', 'rid': 'CCSD(T)-F12D/RI'}


def orca_input(case, zeta, method):
    xyz = case['atom'].replace('; ', '\n')
    obs = f'cc-pV{zeta}Z-F12'
    aux = {'D': 'cc-pVTZ/C', 'T': 'cc-pVQZ/C'}[zeta]
    return f"""! {METHODS[method]} {obs} {obs}-CABS {aux} VeryTightSCF NoAutoStart
%maxcore 4200
%mdci STol 1e-9 MaxIter 100 end
* xyz 0 1
{xyz}
*
"""


def read_orca(path):
    """Use the unscaled triples line and the high-precision F12 lines."""
    text = path.read_text()
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'{path} did not terminate normally')
    labels = ('Uncorrected 0th order energy', 'Uncorrected correlation energy',
              'F12 correction ', 'Hartree-Fock correction ', 'Triples Correction (T)')
    values = []
    for index, label in enumerate(labels):
        separator = ':' if index in (2, 3) else '...'
        lines = [line for line in text.splitlines()
                 if line.startswith(label) and separator in line]
        if len(lines) != 1:
            raise ValueError(f'{path}: expected one {label!r} line')
        values.append(float(lines[0].split()[-1]))
    return np.array(values)


def coupled(mf, frozen, aux=None, gpu=False):
    if gpu:
        from gpu4pyscf.cc import ccsd_incore

        from electrolites import enable, patch
        from electrolites.dfccsd import DFCCSD
        patch('fastccsd')
        enable('ccsd_t')
        solver = (ccsd_incore.CCSD(mf, frozen=frozen) if aux is None
                  else DFCCSD(mf, frozen=frozen, auxbasis=aux))
    else:
        solver = (cc.CCSD(mf, frozen=frozen) if aux is None else
                  dfccsd.RCCSD(mf, frozen=frozen).density_fit(auxbasis=aux))
    solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 1e-11, 1e-9, 100
    solver.kernel()
    if not solver.converged:
        raise RuntimeError('CCSD not converged')
    return solver


def compare(name, zeta, data, rows, gpu, fitting):
    case = data['cases'][name]
    mf = reference(case, data['basis'][zeta], gpu)
    frozen = case['frozen'] or None
    exact = coupled(mf, frozen, gpu=gpu)
    args = dict(cabs=None if name == 'he' else f'cc-pv{zeta}z-f12-optri',
                gamma=data['gamma'][zeta])
    if fitting:
        # Relative to unfitted ORCA. Vary the F12 fitting set, the Coulomb
        # ladder and the CCSD amplitudes one by one.
        for aux in (FITTING[zeta], FITTING[{'D': 'T', 'T': 'Q'}[zeta]]):
            fitted = coupled(mf, frozen, aux, gpu)
            for solver, ladder in ((exact, 'exact'), (exact, 'df'), (fitted, 'df')):
                f = CCSDF12(solver, auxbasis=aux, ladder=ladder, **args).run()
                ec, ef = rows['conv'][1:3]
                delta = f.e_f12 - ef
                print(f"{name:4} {zeta} {aux:12} {'df' if solver is fitted else 'exact':5} "
                      f"{ladder:5} {delta:12.4e} {delta + f.e_ccsd - ec:12.4e}", flush=True)
        return
    triples = None
    for key, approximation in (('ri', 'C'), ('rid', 'D')):
        f = CCSDF12(exact, auxbasis=FITTING[zeta], approximation=approximation, **args).run()
        if gpu and f.space.xp is np:
            raise RuntimeError('F12 pair contractions did not run on the GPU')
        if triples is None:
            triples = f.ccsd_t()
        energies = np.array([float(mf.e_tot), f.e_ccsd, f.e_f12, f.e_cabs, triples])
        print(f'{name:4} {zeta} {approximation} '
              + ' '.join(f'{x:10.3e}' for x in energies - rows[key])
              + f'  {f.e_f12:14.10f}', flush=True)


def main():
    data = json.loads(MP2_DATA.read_text())
    archive = json.loads(DATA.read_text())['energies']
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--basis', nargs='+', choices=('D', 'T'), default=['D', 'T'])
    p.add_argument('--cases', nargs='+', choices=tuple(archive), default=list(archive))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--write-inputs', type=Path)
    mode.add_argument('--check-outputs', type=Path)
    mode.add_argument('--fitting', action='store_true')
    args = p.parse_args()
    if args.fitting:
        print('case n  aux          CCSD  K        dF12       d(CC+F12) vs unfitted ORCA')
    elif args.check_outputs:
        print('case n key   max |rerun - archive| (Eh)')
    elif not args.write_inputs:
        print('case n B   dHF        dCCSD      dF12       dCABS      d(T)            F12')
    for name in args.cases:
        for zeta in args.basis:
            if args.write_inputs:
                for key in METHODS:
                    folder = args.write_inputs / f'{name}_{zeta}_{key}'
                    folder.mkdir(parents=True, exist_ok=True)
                    text = orca_input(data['cases'][name], zeta, key)
                    (folder / 'calc.inp').write_text(text)
            elif args.check_outputs:
                for key in METHODS:
                    path = args.check_outputs / f'{name}_{zeta}_{key}' / 'calc.out'
                    delta = np.abs(read_orca(path) - archive[name][zeta][key])
                    print(f'{name:4} {zeta} {key:4}  {delta.max():10.3e}')
                    if not np.all(delta <= 1e-8):
                        raise ValueError(f'{path}: rerun differs from archive by {delta}')
            else:
                compare(name, zeta, data, archive[name][zeta], args.gpu, args.fitting)


if __name__ == '__main__':
    main()
