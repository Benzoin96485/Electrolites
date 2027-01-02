"""Static equilibrium Raman tensors from independent displaced polarizabilities."""
import argparse
import json

import numpy as np

from electrolites import vibrations as vib
from electrolites._polar_response import susceptibility
from . import vcd_pcm as sol

CASES = sol.CASES
DIRECTION = np.array([[.11, -.23, .42], [.18, -.29, -.11], [-.17, .22, .07]])


def solve(name, *, gpu=False, m=None, seed=None):
    cfg = dict(CASES[name])
    cfg.pop('moving', None)
    label = cfg.pop('label')
    if m is None:
        m = sol._molecule(label)
    return sol.solve(m, **cfg, gpu=gpu, seed=seed)


def alpha(mf):
    """Use the native SCF kernel at each geometry. No field gradients or cached LU."""
    mf.with_solvent.equilibrium_solvation = True
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    return susceptibility(mf, r, np, 1.e-11, 100)[0]


def check(name, *, step=.004, h=.001, gpu=False):
    reference = solve(name)
    mf = solve(name, gpu=True) if gpu else reference
    m = reference.mol
    dm = reference.make_rdm1()
    da = vib.raman_derivative(mf, step=step)
    projected = np.einsum('ax,axij->ij', DIRECTION, da)
    values = {}
    for k in (1., -1., .5, -.5):
        moved = m.set_geom_(m.atom_coords()+k*h*DIRECTION, unit='Bohr', inplace=False)
        values[k] = alpha(solve(name, m=moved, seed=dm))
    coarse = (values[1.]-values[-1.])/(2*h)
    fine = (values[.5]-values[-.5])/h
    ref = (4*fine-coarse)/3
    return dict(case=name, step=step, gpu=gpu, displacement=h,
                derivative=float(abs(projected-ref).max()),
                truncation=float(abs(coarse-fine).max()),
                translation=float(abs(da.sum(0)).max()),
                asymmetry=float(abs(da-da.swapaxes(-1, -2)).max()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', choices=CASES)
    cli.add_argument('--step', type=float, default=.004)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    for name in [args.case] if args.case else CASES:
        print(json.dumps(check(name, step=args.step, gpu=args.gpu), allow_nan=False), flush=True)
