"""Stress the two neighbouring water singlets with a static electric field.

The diagonal crossing estimate uses the difference of the relaxed
permanent dipoles of roots 2 and 3. At each independent field compare
a match against the zero-field roots to a local match from the previous
step. A change of character need not be a change of adiabatic index.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES
from benchmarks.skala_cubic_check import _field_run, _minimum
from benchmarks.skala_hessian_check import _scf
from benchmarks.skala_tda_check import _det_overlap


def _roots(mf):
    td = mf.TDA()
    td.conv_tol = 3.e-7
    td.chkfile = None
    td.kernel(nstates=5)
    return td


def _vectors(td):
    return np.stack([np.tile(x.ravel(), 2) for x, _ in td.xy])


def _match(td, shifted, state):
    try:
        data = td.follow_state(shifted, state=state, return_info=True)
    except RuntimeError as error:
        if 'ambiguous' not in str(error) and 'degenerate' not in str(error):
            raise
        return dict(error=str(error))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    opts = parser.parse_args()
    opts.reference = False
    _, atom, spin = MOLECULES[0]
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)
    mf = _scf(mol, opts, 0, None)
    td = _roots(mf)
    driver = td.nuc_grad_method()
    dipole = np.stack([driver.relaxed_dipole(state=s) for s in (2, 3)])
    gap = td.e[2]-td.e[1]
    change = dipole[1]-dipole[0]
    crossing = gap*change/(change @ change)
    print('reference', td.e, 'dipoles', dipole, 'field', crossing, flush=True)
    data = dict(versions={k: version(k) for k in ('pyscf', 'torch', 'pyscf-dispersion')},
                device=opts.device, basis='def2-svp', level=0, atom=atom,
                dipole=dipole.tolist(), crossing=crossing.tolist(), energies=td.e.tolist(),
                samples=[])
    previous = td
    for factor in np.arange(.25, 3.01, .25):
        trial = _field_run(mf, factor*crossing)
        shifted = _roots(trial)
        overlap = td.state_overlap(shifted)
        explicit = _vectors(td) @ _det_overlap(mf, trial) @ _vectors(shifted).T
        error = float(abs(overlap-explicit).max())
        if not error < 1.e-10:
            raise RuntimeError(f'Slater determinant overlap error {error}')
        matches = [_match(td, shifted, state) for state in (2, 3)]
        local = [_match(previous, shifted, state) for state in (2, 3)]
        step_ov = previous.state_overlap(shifted)
        prev = previous._scf
        check = _vectors(previous) @ _det_overlap(prev, trial) @ _vectors(shifted).T
        local_error = float(abs(step_ov-check).max())
        if not local_error < 1.e-10:
            raise RuntimeError(f'local determinant overlap error {local_error}')
        data['samples'].append(dict(factor=float(factor), energies=shifted.e.tolist(),
                                    occupied=_minimum(mf, trial), matches=matches,
                                    overlap=overlap.tolist(), error=error, local=local,
                                    local_overlap=step_ov.tolist(), local_error=local_error))
        previous = shifted
        print(factor, shifted.e[1:3], overlap[1:3, 1:3], matches, flush=True)
        opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
