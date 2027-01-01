"""Validate MP2 fourth derivatives by independent energy, gradient and beta paths."""
import argparse
import json

import numpy as np

from benchmarks.mp2_raman import field_reference, finite
from benchmarks.mp2_raman_orca import CASES
from benchmarks.mp2_vcd import reference, solve
from electrolites import mp2_hyper_raman as hr, mp2_raman


def check(mf, frozen, h, gpu=False):
    mol = mf.mol
    d = np.array([-.37, .82, .33])
    d /= np.linalg.norm(d)
    u = np.random.default_rng(840).normal(size=(mol.natm, 3))
    u /= np.linalg.norm(u)
    a = hr.tensors(mf.to_gpu() if gpu else mf, frozen=frozen)
    e, g = finite(mf, frozen, d, h, radius=5, order=4)
    field = np.einsum('i,ijkm->jkm', d, a['gamma'])
    nuclear = np.einsum('ai,aixyz->xyz', u, a['derivative'])

    def diff(field_shift):
        step = h/3 if field_shift else h
        result = np.zeros((3, 3, 3))
        for k, w in [(-3, -1), (-2, 9), (-1, -45), (1, 45), (2, -9), (3, 1)]:
            shift = k*step
            if field_shift:
                state = field_reference(mf, shift*d)
            else:
                state = solve(mol.set_geom_(mol.atom_coords()+shift*u, unit='Bohr', inplace=False))
            result += w*mp2_raman.electric(state, frozen=frozen)['beta']
        return result/(60*step)

    return dict(step=h, gpu=gpu,
                energy=float(abs(e[-1]-np.einsum('ijk,i,j,k', field, d, d, d))),
                gradient=float(abs(g-np.einsum('aixyz,x,y,z->ai', a['derivative'], d, d, d)).max()),
                beta_field=float(abs(field-diff(True)).max()),
                beta_displacement=float(abs(nuclear-diff(False)).max()),
                translation=float(abs(a['derivative'].sum(axis=0)).max()),
                permutation=a['gamma_asymmetry'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--step', type=float, nargs='+', default=[.003])
    parser.add_argument('--case', choices=CASES, nargs='+', default=list(CASES))
    args = parser.parse_args()
    for name in args.case:
        xyz, basis, frozen = CASES[name]
        mf = reference(xyz, basis)
        for step in args.step:
            print(json.dumps(dict(name=name, **check(mf, frozen, step, args.gpu))), flush=True)


if __name__ == '__main__':
    main()
