"""Separate partition and core-integral terms in the Microsoft ECP gradient.

Run in the independent CPU reference environment. The first gradient uses
the unmodified package. Each comparison acts on a fresh derivative driver
at precisely the same SCF solution. No classes are replaced globally.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto, lib
from pyscf.grad.rks import grids_response_cc

from benchmarks.skala_check import ECP_MOLECULES, reference_model
from electrolites._ecp_grid import response_grid
from electrolites._scalar_ecp import ScalarECPGrad


def diagnose(mf):
    grad = mf.nuc_grad_method()
    raw = grad.kernel()
    driver = mf.nuc_grad_method()
    driver.grids = response_grid(driver.grids)
    partition = driver.kernel()
    core = lib.set_class(mf.nuc_grad_method(), (ScalarECPGrad, type(grad)))
    core_only = core.kernel()
    core.grids = response_grid(core.grids)
    both = core.kernel()

    def discrepancy(grids):
        weights = np.concatenate([w for _, w, _ in grids_response_cc(grids)])
        return float(np.max(abs(weights-mf.grids.weights)))

    return dict(energy=float(mf.e_tot), raw=raw.tolist(),
                grid_only=partition.tolist(), core_only=core_only.tolist(),
                both=both.tolist(), raw_weight_error=discrepancy(grad.grids),
                adjusted_weight_error=discrepancy(driver.grids))


def main():
    from skala.pyscf.dft import SkalaRKS, SkalaUKS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    opts = p.parse_args()
    model = reference_model(opts.checkpoint)
    records = {}
    for name, atom, spin in ECP_MOLECULES:
        mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0,
                    ecp={atom.split()[0]: 'def2-svp'})
        for level in (0, 1):
            obj = (SkalaUKS if spin else SkalaRKS)(mol, model)
            obj.grids.level = level
            obj.conv_tol, obj.conv_tol_grad = 1.e-8, 1.e-6
            obj.kernel(dm0=obj.get_init_guess(key='atom'))
            if not obj.converged:
                raise RuntimeError(f'{name}, level {level} did not converge')
            records[f'{name}-{level}'] = diagnose(obj)
            print(name, level, records[f'{name}-{level}']['raw_weight_error'])
    packages = ['torch', 'pyscf', 'skala', 'dftd3']
    data = dict(versions={p: version(p) for p in packages}, cases=records)
    opts.out.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
