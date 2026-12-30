"""Directional total derivatives of C-PCM and SMD with charge-dependent radii.

Each displaced energy is a separate SCF calculation with a fresh surface.
No gradient routine supplies data for the reference differences.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.draco_compare import molecule, reference, solve


def check(case, *, gpu=False, standalone=False, basis='def2-svp', seed=19, step=.002):
    """Recompute a fourth-order slope at two steps, in Hartree per bohr."""
    if not np.isfinite(step) or step <= 0.:
        raise ValueError('positive and finite step required')
    mol = molecule(case, basis)
    x = mol.atom_coords()
    v = np.random.default_rng(seed).normal(size=x.shape)
    v -= v.mean(axis=0)
    v /= np.linalg.norm(v)
    options = dict(gpu=gpu, standalone=standalone, matched=True)
    ref = solve(mol, case, **options)
    g = ref.nuc_grad_method().kernel()
    g = g.get() if hasattr(g, 'get') else g
    slope = float(np.sum(g*v))
    # ±2h is shared between the two stencils.
    energies, points = {}, {}
    for i in (-4, -2, -1, 1, 2, 4):
        displaced = mol.set_geom_(x+i*step*v, unit='Bohr', inplace=False)
        mf = solve(displaced, case, **options)
        energies[i] = float(mf.e_tot)
        points[i] = len(mf.with_solvent._host['area'])
    slopes = [(8*(energies[i]-energies[-i]) - (energies[2*i]-energies[-2*i]))/(12*i*step)
              for i in (2, 1)]
    return dict(analytic_or_mixed=slope, fd=slopes, steps=[2*step, step],
                errors=[slope-f for f in slopes], net=float(np.max(abs(g.sum(axis=0)))),
                points=points, energies=energies, direction=v.tolist())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cases', nargs='+', help='example: eeq-smd-water-amino')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--standalone', action='store_true')
    cli.add_argument('--step', type=float, default=.002)
    cli.add_argument('--seed', type=int, default=19)
    cli.add_argument('--output', type=Path)
    opt = cli.parse_args()
    cases = reference('eeq') | reference('ceh') | reference(iodine=True)
    data = {}
    for key in opt.cases:
        if key not in cases:
            cli.error(f'unknown case {key}')
        row = check(cases[key], gpu=opt.gpu, standalone=opt.standalone,
                    seed=opt.seed, step=opt.step)
        print(key, 'errors', *row['errors'], 'net', row['net'], flush=True)
        data[key] = row
    if opt.output:
        opt.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
