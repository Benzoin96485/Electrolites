"""Compare spinor NH2 derivatives with archived ORCA 7 UHF in the large-c limit."""
import argparse
import json

import numpy as np
from pyscf import gto, scf

from electrolites import efg_hfc, x2c_spinor
from .efg_hfc_grad import COORDS, DIRECTION, ELEMENTS, REFERENCE, STEPS, TightDIIS


def reference():
    d = json.loads(REFERENCE.read_text())
    if not (np.array_equal(d['geometry_bohr'], COORDS) and np.array_equal(d['direction'], DIRECTION)):
        raise ValueError('changed NH2 reference')
    rows = d['methods']['UHF']
    if not np.array_equal([r['step'] for r in rows], STEPS):
        raise ValueError('unexpected reference stencil')

    def diff(row, key):
        return (np.array(row['plus'][key])-row['minus'][key])/(2*row['step'])

    return {k: (4*diff(rows[-1], k)-diff(rows[-2], k))/3 for k in ('V', 'rho0')}


def compare(speed=None, gpu=False):
    target = reference()
    mol = gto.M(atom=list(zip(ELEMENTS, COORDS)), unit='Bohr', spin=1,
                basis='def2-svp', verbose=0)
    uhf = scf.UHF(mol)
    uhf.DIIS = TightDIIS
    uhf.direct_scf = False
    uhf.run(conv_tol=1.e-13, conv_tol_grad=1.e-11, max_cycle=180, diis_space=16)
    if not uhf.converged:
        raise ArithmeticError('UHF convergence')
    raw = efg_hfc.efg_grad(uhf, directions=DIRECTION, tol=1.e-11)
    ref = x2c_spinor.solve(mol, light_speed=speed, gpu=gpu,
                           dm0=uhf.make_rdm1(), max_cycle=160,
                           conv_tol=1.e-13, conv_tol_grad=8.e-10)
    grad = ref.efg_grad(directions=DIRECTION)
    result = dict(c=ref._system.c, energy=ref.e_tot, gpu=gpu, residual=grad[0]['response_residual'])
    for key in target:
        dhf = np.array([a['d'+key][0] for a in grad])
        nr = np.array([a['d'+key][0] for a in raw])
        result[key] = dhf.tolist()
        for name, diff in [('nr', dhf-nr), ('orca', dhf-target[key]), ('direct', nr-target[key])]:
            result[key+'_'+name] = float(np.max(abs(diff)))
    return result


def extrapolate(rows):
    """Remove the first two even powers in 1/c on unrounded tensors."""
    speeds = np.array([r['c'] for r in rows])
    if len(rows) != 3 or len(set(speeds)) != 3:
        raise ValueError('three distinct speeds required')
    z = (speeds.min()/speeds)**2
    a = np.linalg.solve(np.array([np.ones(3), z, z*z]), [1., 0., 0.])
    target = reference()
    return {k: float(np.max(abs(sum(w*np.asarray(r[k]) for w, r in zip(a, rows, strict=True))
                                - target[k]))) for k in target}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--speed', type=float)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--extrapolate', type=argparse.FileType('r'), nargs=3)
    args = p.parse_args()
    if args.extrapolate:
        print(json.dumps(extrapolate([json.load(r) for r in args.extrapolate])))
    else:
        print(json.dumps(compare(args.speed, args.gpu)))
