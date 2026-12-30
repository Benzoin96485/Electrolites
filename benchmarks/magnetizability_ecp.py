"""Gauge-path controls for the valence magnetizability of scalar-ECP molecules."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from benchmarks import magnetizability as vacuum
from electrolites import magnetizability as mag

SYSTEMS = {
    'rb': (1, ['Rb'], [[0., 0., 0.]]),
    'rbh': (0, ['Rb', 'H'], [[0., 0., 0.], [0., 0., 4.47]]),
    'hi': (0, ['I', 'H'], [[0., 0., 0.], [.21, -.17, 3.04]]),
    'inh': (0, ['In', 'H'], [[0., 0., 0.], [.2, .31, 3.47]]),
    'rb2': (0, ['Rb', 'Rb'], [[0., 0., -3.95], [0., 0., 3.95]]),
    'teh2': (0, ['Te', 'H', 'H'], [[0., .25, -.4], [.4, 2.5, 1.6], [.32, -2.2, 1.9]]),
}
SHIFT = np.array([2.8, -1.1, 3.7])
DATA = Path(__file__).with_name('data')/'magnetizability_ecp_orca7.json'


def spec(name):
    charge, atoms, pos = SYSTEMS[name.removesuffix('_shift')]
    xyz = np.asarray(pos) + (SHIFT if name.endswith('_shift') else 0.)
    return charge, atoms, xyz


def deck(name):
    charge, atoms, pos = spec(name)
    geom = '\n'.join(f'{s} {x:.8f} {y:.8f} {z:.8f}' for s, (x, y, z) in zip(atoms, pos))
    return f"""! RHF NoRI def2-SVP VeryTightSCF NoAutoStart Bohrs NoSym
%scf Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG 2e-9 MaxIter 200 end
%method Z_Tol 1e-10 end
* xyz {charge} 1
{geom}
*
%eprnmr
Magnetizability true
Tol 1e-10
end
"""


def run(name, gpu=False):
    charge, atoms, geom = spec(name)
    mol = gto.M(atom=list(zip(atoms, geom)), charge=charge, verbose=0, unit='bohr',
                basis='def2-svp', ecp={atoms[0]: 'def2-svp'})
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'SCF did not converge for {name}')
    return mf


def compare(name, ref=None, gpu=False):
    mf = run(name, gpu)
    row = dict(energy=float(mf.e_tot), ncore=int(mf.mol.atom_nelec_core(0)))
    if ref is not None:
        row['scf_error'] = row['energy']-ref['energy']
    for path in ('center', 'straight'):
        result = mag.magnetizability(mf, ecp_path=path)
        row[path] = dict(isotropic=float(result['isotropic']), total=result['total'].tolist(),
                         residual=float(result['magnetic_residual']))
        if ref is not None:
            row[path]['error'] = float(abs(result['total']-ref['magnetizability']).max())
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--write-inputs', type=Path)
    g.add_argument('--collect', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('cases', nargs='*')
    args = p.parse_args()
    names = [k+s for k in SYSTEMS for s in ('', '_shift')]
    if args.write_inputs:
        for name in names:
            path = args.write_inputs/name
            path.mkdir(exist_ok=True, parents=True)
            (path/'calc.inp').write_text(deck(name))
        return
    if args.collect:
        cases = {}
        for name in names:
            row = vacuum.parse(args.collect/name)
            if row['input'] != deck(name):
                raise ValueError(f'unexpected input at {name}')
            cases[name] = row
        DATA.write_text(json.dumps(dict(version='ORCA 7.0.0', cases=cases), indent=1)+'\n')
        return
    rows = json.loads(DATA.read_text())['cases'] if DATA.exists() else {}
    for name in args.cases or names:
        if name not in names:
            p.error(f'unknown case {name}')
        print(name, json.dumps(compare(name, rows.get(name), args.gpu)), flush=True)


if __name__ == '__main__':
    main()
