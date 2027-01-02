"""Contracted PT2 spin interaction against independent all-electron field operators."""

import argparse
from functools import partial

import numpy as np

from benchmarks import fic_mrci_transitions as ci
from benchmarks.mrpt2_spin import OPTIONS, states
from electrolites import mrpt2_spin as spin
from electrolites import somf


def check(name, fitted, model, backend='cpu', *, probe=False):
    roots, refs = states(name, fitted, model, backend, OPTIONS[model])
    mf = roots[0].mc._scf
    if probe:
        z = np.random.default_rng(47).normal(size=(3, mf.mol.nao, mf.mol.nao))
        z = (z-z.swapaxes(1, 2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    kind = 'sc' if model == 'sc' else 'fic'
    energies = np.array([refs[i].energy for i in (0, 2)])
    shifts = [.0001, energies[0]-energies[1]+.0003]
    so, errors = ci.soc_test(mf, refs[0].state, refs[2].state, [roots[0], roots[2]], z,
                             solve=partial(spin.state_interaction, kind=kind),
                             shifts=shifts, energies=energies)
    return roots, refs, z, so, errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=ci.CASES, action='append')
    parser.add_argument('--model', choices=OPTIONS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    for name in args.case or ci.CASES:
        for model in args.model or OPTIONS:
            _, _, _, so, errors = check(name, args.fit, model, 'gpu' if args.gpu else 'cpu',
                                        probe=args.probe)
            print(name, model, 'errors', *errors, 'levels', *so.levels_cm)
