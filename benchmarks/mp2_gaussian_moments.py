"""Compare MP2 electric and magnetic responses with independent real-space energies."""
import argparse
import json

import numpy as np
from pyscf import dft
from scipy.special import gammainc

from . import mp2_efg, mp2_spin_ssc
from .mp2_ssc import AXIS, MODELS, SPIN, UNIT, _integrals, mp2_ssc, orbital_slopes, ri, system

WIDTHS = (2.5, 1.2)


def grid(m, level, order):
    g = dft.gen_grid.Grids(m)
    g.level = level
    # Retain angular resolution close to each nucleus for Cartesian d shells.
    g.prune = None
    g.build()
    take = g.weights != 0
    xyz = g.coords[take]
    return xyz, g.weights[take], dft.numint.eval_ao(m, xyz, deriv=order)


def gaussian(u, zeta, axis):
    """Normalized contact, axial traceless Hessian and the vector potential."""
    r = np.linalg.norm(u, axis=1)
    n = u/np.where(r == 0., 1., r)[:, None]
    rho = (zeta/np.pi)**1.5*np.exp(-zeta*r**2)
    f = np.divide(gammainc(1.5, zeta*r**2), r**3, out=4*np.pi*rho/3, where=r != 0)
    h = (3*f-4*np.pi*rho)[:, None]*((n @ axis)[:, None]*n-axis/3)
    return rho, h, np.cross(axis, u*f[:, None])


def electric(m, atom, level):
    xyz, weight, ao = grid(m, level, 0)
    rho, h, _ = gaussian(xyz-m.atom_coord(atom), WIDTHS[0], SPIN)
    v = ao.T @ (-(weight*(h @ AXIS))[:, None]*ao)
    contact = ao.T @ ((weight*rho)[:, None]*ao)
    return v, contact, mp2_efg.point_nuclei(m, atom)


def magnetic(m, level):
    xyz, w, ao = grid(m, level, 1)
    a = ao[0]

    def integrate(op):
        return (a.T*w) @ (a*op[..., None])

    def at(k, axis):
        rho, h, potential = gaussian(xyz-m.atom_coord(k), WIDTHS[k], axis)
        fc = integrate(4*np.pi/3*rho)
        sd = integrate(.5*h.T)
        p = np.einsum('gx,xgi->gi', potential, ao[1:])
        orbital = (a.T*w) @ p
        return fc, sd, -.5j*(orbital-orbital.T), potential

    fa, sa, ha, va = at(0, SPIN)
    fb, sb, hb, vb = at(1, AXIS)
    mixed = integrate(np.einsum('gx,gx->g', va, vb))
    return (ha, hb, mixed), (fa, sa, fb, sb)


def check(model='scs', label='water', frozen=1, *, level=4, step=.004, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    out = mp2_efg.check(model, label, frozen, probe=.003, gpu=gpu, width=WIDTHS[0],
                        integrals=lambda m, k: electric(m, k, level))
    out.update(widths=WIDTHS, level=level, spin_step=step)
    m = system(label)
    mf = ri.solve(m, method=method)
    options = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss,
                   magnetization=dict(enumerate(WIDTHS)))
    x = mp2_ssc.kernel(mf.to_gpu() if gpu else mf, [(0, 1)], **options)
    integrals = _integrals(mf, auxbasis)
    orb, spin = magnetic(m, level)
    numerical = orbital_slopes(mf, integrals, frozen, step, *orb)
    numerical.update(mp2_spin_ssc.spin_slopes(mf, integrals, frozen, step, *spin))
    for term, values in numerical.items():
        for key, raw in [('scf', values[0]), ('corr', os*values[1]+ss*values[2])]:
            out[term+'_'+key+'_value'] = float(UNIT*raw)
            if term in x[key]['K']:
                got = x[key]['K'][term][0]
                out[term+'_'+key] = float(abs(SPIN @ got @ AXIS-UNIT*raw))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=MODELS, default='scs')
    cli.add_argument('--label', default='water')
    cli.add_argument('--frozen', type=int, default=1)
    cli.add_argument('--level', type=int, default=4)
    cli.add_argument('--step', type=float, default=.004)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    print(json.dumps(check(**vars(args)), allow_nan=False))
