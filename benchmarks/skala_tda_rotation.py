"""NH₂ level 1 rigid rotation test using displaced energies alone."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto
from scipy.linalg import expm

from benchmarks.skala_cubic_check import _geometry, _minimum
from benchmarks.skala_tda_check import MOLECULES, _scf


def _spectrum(mf):
    td = mf.TDA()
    td.conv_tol = 3.e-7
    td.chkfile = None
    td.kernel(nstates=3)
    return td


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    opts = parser.parse_args()
    opts.reference = False
    _, atom, spin = MOLECULES[1]
    mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)
    mf = _scf(mol, opts, 1, None)
    td = _spectrum(mf)
    generator = np.array([[0., 0., 1.], [0., 0., 0.], [-1., 0., 0.]])
    xyz = mol.atom_coords()
    center = xyz.mean(0)
    data = dict(versions={k: version(k) for k in ('pyscf', 'torch', 'pyscf-dispersion')},
                device=opts.device, atom=atom, spin=spin, basis='def2-svp', level=1,
                generator=generator.tolist(), energies=td.e.tolist(), differences=[])

    def sample(angle, moving):
        matrix = expm(angle*generator)
        shifted = center+(xyz-center) @ matrix.T
        trial = _geometry(mf, shifted, matrix if moving else None)
        states = _spectrum(trial)
        order = [td.follow_state(states, i) for i in (1, 2)]
        if order != [1, 2]:
            raise RuntimeError('change of NH2 root order')
        return dict(ground_energy=float(trial.e_tot), energies=states.e.tolist(),
                    overlap=td.state_overlap(states).tolist(), occupied=_minimum(mf, trial),
                    residuals=states.residuals.tolist())

    for h in (.001, .00025, .0000625, .000015625):
        row = dict(step=h)
        for key in ('fixed', 'moving'):
            lo, hi = row[key] = [sample(sign*h, key == 'moving') for sign in (-1., 1.)]
            print(h, key, np.subtract(hi['energies'], lo['energies'])/(2*h), flush=True)
        data['differences'].append(row)
        opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
