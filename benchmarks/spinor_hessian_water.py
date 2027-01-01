"""Match the nonrelativistic limit with the archived gas-phase ORCA 7 Raman test."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from pyscf import scf

from electrolites import spinor_raman, x2c_spinor
from .vibrations import cartesian, inputs


def compare(gpu=False, speed=None, output=None):
    f = Path(__file__).with_name('data')/'vibrations_orca7.json'
    row = json.loads(f.read_text())['cases']['h2o-rhf-gas']
    mol, h0, mass = inputs(row)
    hf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-11)
    hf.conv_tol_cpscf = 1.e-12
    py = hf.Hessian().kernel()
    t0 = time.perf_counter()
    state = x2c_spinor.solve(mol, gpu=gpu, light_speed=speed,
                             conv_tol=1.e-12, conv_tol_grad=2.e-9)
    t1 = time.perf_counter()
    res = state.hessian(components=True)
    h = res.total
    t2 = time.perf_counter()
    r = state.raman()
    t3 = time.perf_counter()
    a = spinor_raman.activities(mol, h, r.polarizability, mass=mass)
    flat = h.transpose(0, 2, 1, 3).reshape(h0.shape)
    if output:
        np.savez(output, hessian=flat, polar=r.polarizability, apt=r.dipole,
                 energy=state.e_tot, rhf=py, origin=h0, c=state._system.c)
    return dict(gpu=gpu, c=state._system.c, seconds=[t1-t0, t2-t1, t3-t2],
                density_error=res.response.idempotency_error, asymmetry=res.asymmetry,
                residual=res.response.residual, reciprocal=float(np.max(abs(r.dipole-res.response.dipole))),
                rhf=float(np.max(abs(h-py))), orca=float(np.max(abs(flat-h0))),
                derivative=float(np.max(abs(r.polarizability-cartesian(row)))),
                frequency=float(np.max(abs(a['frequency']-row['frequency'][-3:]))),
                activity=float(np.max(abs(a['activity']-row['activity']))),
                depolarization=float(np.max(abs(a['depolarization']-row['depolarization']))))


def extrapolate(paths):
    """Remove leading c^-2 and c^-4 terms from the Cartesian tensors."""
    data = [np.load(p) for p in paths]
    speeds = np.asarray([float(r['c']) for r in data])
    if len(speeds) != 3 or len(set(speeds)) != 3:
        raise ValueError('provide three distinct light speeds')
    f = Path(__file__).with_name('data')/'vibrations_orca7.json'
    row = json.loads(f.read_text())['cases']['h2o-rhf-gas']
    mol, h0, mass = inputs(row)
    if not all(np.array_equal(d['origin'], h0) and d['polar'].shape == (3, 3, 3, 3)
               for d in data):
        raise ValueError('unexpected water geometry or tensor')
    x = (min(speeds)/speeds)**2
    coef = np.linalg.solve(np.array([np.ones(3), x, x*x]), [1., 0., 0.])
    h = sum(a*d['hessian'] for a, d in zip(coef, data, strict=True))
    polar = sum(a*d['polar'] for a, d in zip(coef, data, strict=True))
    py = data[0]['rhf'].transpose(0, 2, 1, 3).reshape(h.shape)
    modes = spinor_raman.activities(mol, h, polar, mass=mass)
    for r in data:
        r.close()
    return dict(speeds=speeds.tolist(), orca=float(np.max(abs(h-h0))),
                rhf=float(np.max(abs(h-py))), direct=float(np.max(abs(py-h0))),
                derivative=float(np.max(abs(polar-cartesian(row)))),
                activity=float(np.max(abs(modes['activity']-row['activity']))),
                frequency=float(np.max(abs(modes['frequency']-row['frequency'][-3:]))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--speed', type=float)
    p.add_argument('--output')
    p.add_argument('--extrapolate', nargs=3)
    args = p.parse_args()
    if args.extrapolate:
        print(json.dumps(extrapolate(args.extrapolate)))
    else:
        print(json.dumps(compare(args.gpu, args.speed, args.output)))
