"""Component checks for stationary, spin-free X2C Coulomb gradients.

    python -m benchmarks.x2c_gradient [--gpu]
    python -m benchmarks.x2c_gradient --label ph2 [--gpu] [--directional]
"""
import argparse
import json
import time

import numpy as np
from pyscf import gto, lib

from electrolites import x2c_coulomb as pc
from electrolites._population import host
from . import magnetic_pc, x2c_coulomb as ref


def system(label):
    if label == 'cluster':
        return ref.cluster()
    if label == 'lih':
        return gto.M(atom='Li 0 0 0; H .3 -.1 1.65', basis='sto-3g', verbose=0)
    if label == 'oh':
        return gto.M(atom='O .1 .2 .3; H .34 -.21 1.16', basis='6-31g*', spin=1, verbose=0)
    if label == 'water':
        return gto.M(atom='O .01 .15 -.21; H .04 1.55 .82; H .0 -1.34 .93',
                     basis='6-31g*', cart=True, unit='Bohr', verbose=0)
    xyz = [(s, coord) for s, *coord in magnetic_pc.SYSTEMS[label]]
    return gto.M(atom=xyz, unit='Bohr', spin=1, basis=magnetic_pc._basis(label), verbose=0,
                 nucmod=gto.mole.dyall_nuc_mod)


def _max(a):
    return float(np.max(abs(a)))


def displaced(mol, offset):
    return mol.set_geom_(mol.atom_coords()+offset, unit='Bohr', inplace=False)


def check(label, *, gpu=False, directional=False, step=.001, field=False, contracted=False):
    """Compare fixed-density core, interaction, nuclear and relaxed total slopes."""
    mol = system(label)
    c = 12. if label == 'cluster' else lib.param.LIGHT_SPEED
    if label in ('nh2', 'ph2'):
        c = magnetic_pc.C_ORCA
    options = dict(light_speed=c, origin=ref.ORIGIN, gpu=gpu, uncontract=not contracted,
                   conv_tol=1.e-12, conv_tol_grad=2.e-9, max_cycle=90, newton_cycles=10,
                   field=ref.DIRECTION*(.01 if field else 0.))

    def solve(mol, dm=None):
        return pc.solve(mol, dm0=dm, **options)

    state = solve(mol)
    t = time.perf_counter()
    g = state.gradient(components=True)
    elapsed = time.perf_counter()-t
    exact = np.array([g.one, g.interaction+g.projection, g.nuclear, g.total])
    xyz = mol.atom_coords()
    if directional:
        dirs = np.random.default_rng(237).normal(size=(1, mol.natm, 3))
        dirs /= np.linalg.norm(dirs)
    else:
        dirs = np.eye(xyz.size).reshape(-1, *xyz.shape)
    projected = np.einsum('kax,dax->dk', exact, dirs)
    residual, extra = [], [state.newton_steps]
    density = state.density

    def energy(offset):
        result = solve(displaced(mol, offset), density)
        residual.append(result.residual)
        extra.append(result.newton_steps)
        e1, e2 = result.integrals.energy(density)
        return np.array([e1, e2, result.e_nuclear, result.e_tot])

    def slope(h):
        return np.array([(energy(h*x)-energy(-h*x))/(2*h) for x in dirs])

    coarse, fine = slope(step), slope(step/2.)
    fd = (4*fine-coarse)/3
    errors = abs(fd-projected).max(axis=0)
    f = options['field']
    force = g.total.sum(axis=0)+mol.charge*f
    torque = (np.cross(xyz-ref.ORIGIN, g.total).sum(axis=0)
              + np.cross(state.dipole().total, f))
    info = dict(label=label, c=c, gpu=gpu, contracted=contracted,
                field=field, nao=mol.nao, primitive=state.integrals.xmol.nao,
                energy=state.e_tot, grad=g.total.tolist(),
                projection=_max(g.projection), interaction=_max(g.interaction),
                torque=_max(torque), translation=_max(force), error=errors.tolist(),
                residual=max([state.residual, *residual]), coarse=_max(coarse-projected),
                fine=_max(fine-projected), nfd=len(residual), newton=sum(extra), seconds=elapsed)
    if not (_max(errors) < 2.e-6 and _max(force) < 1.e-7 and _max(torque) < 2.e-6):
        raise AssertionError(info)
    return info


def split(mol, *, gpu=False, step=2.e-4):
    """Split the derivative against full four-component tensors at frozen D."""
    c = 12.
    state = pc.solve(mol, light_speed=c, gpu=gpu, block_size=1, conv_tol_grad=5.e-9)
    g = state.gradient(components=True)
    d = host(state.density)
    ref0 = ref.RKB(mol, c)
    p0 = ref0.states(ref0.h4)
    directions = np.eye(mol.natm*3).reshape(-1, mol.natm, 3)

    def energy(g4, p):
        d4 = p @ d @ p.T
        total = d4.sum(axis=0)
        j = np.einsum('ijkl,ij,kl', g4, total, total, optimize=True)
        k = np.einsum('ijkl,xjk,xil', g4, d4, d4, optimize=True)
        return .5*(j-k)

    def evaluate(offset):
        r = ref.RKB(displaced(mol, offset), c)
        return np.array([energy(ref0.g4, r.states(r.h4)), energy(r.g4, p0)])

    def slope(h):
        val = [(evaluate(x*h)-evaluate(-x*h))/(2*h) for x in directions]
        return np.array(val).T.reshape(2, mol.natm, 3)

    m, bare = (4*slope(.5*step)-slope(step))/3
    return dict(gpu=gpu, label='split', nfd=4*len(directions),
                projection_error=_max(g.projection-m), explicit_error=_max(g.interaction-bare),
                projection=_max(g.projection), interaction=_max(g.interaction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'directional', 'contracted', 'field'):
        parser.add_argument('--'+key, action='store_true')
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--label', choices=['cluster', 'lih', 'oh', 'water', 'nh2', 'ph2'])
    opts = vars(parser.parse_args())
    label = opts.pop('label')
    if label is None:
        info = split(ref.cluster(), gpu=opts['gpu'])
        print(json.dumps(info, allow_nan=False), flush=True)
        if max(info['projection_error'], info['explicit_error']) > 1.e-8:
            raise AssertionError(info)
    for key in ([label] if label else ['cluster', 'lih', 'oh', 'water']):
        print(json.dumps(check(key, **opts), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
