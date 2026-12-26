"""Quadrature dependence of NH₂ TDA derivatives with explicit state tracking."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from pyscf import gto

from benchmarks.skala_tda_check import MOLECULES, _analytic_channel, _scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--levels', nargs='+', type=int, default=[0, 1, 2, 3])
    opts = parser.parse_args()
    opts.reference = False
    _, atom, spin = MOLECULES[1]
    mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)
    data = dict(versions={k: version(k) for k in ('pyscf', 'torch', 'pyscf-dispersion')},
                device=opts.device, atom=atom, spin=spin, basis='def2-svp', cases=[])
    previous = None
    for level in opts.levels:
        mf = _scf(mol, opts, level, None)
        td = mf.TDA()
        print('level', level, mf.e_tot, flush=True)
        row = dict(level=level, energy=float(mf.e_tot), ngrid=int(mf.grids.size),
                   spin_square=float(mf.spin_square()[0]), **_analytic_channel(td))
        for state in row['roots']:
            print('  rigid rotation', state['excitation_rotation_gradient'], flush=True)
        if previous is not None:
            row['overlap'] = previous.state_overlap(td).tolist()
            row['matches'] = [previous.follow_state(td, root) for root in (1, 2)]
        data['cases'].append(row)
        opts.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
        previous = td


if __name__ == '__main__':
    main()
