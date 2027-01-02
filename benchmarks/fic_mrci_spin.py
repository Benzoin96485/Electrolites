"""Contracted FIC spin transitions versus SVD roots and occupation operators."""

import argparse
from functools import partial

import numpy as np
from pyscf import gto, mcscf, scf

from benchmarks import fic_mrci_transitions as det
from electrolites import fic_mrci_spin as spin
from electrolites import somf
from electrolites.fic_mrci import fic_mrci


def check(controls, method, backend='cpu', *, probe=False, davidson=False):
    mf = controls[0].mc._scf
    c = mf.mo_coeff
    ref = [det._state(p, method, davidson=davidson) for p in controls]
    roots = [p.solve(method, backend) for p in controls]
    energy = max(abs(r.e_tot+(r.e_davidson if davidson else 0.)-e)
                 for r, (e, _) in zip(roots, ref))
    targets = []
    for i, j in np.ndindex(3, 3):
        tr = spin.transition(roots[i], roots[j])
        ov, g = det.blocks(ref[i][1], ref[j][1], len(c))
        targets.append([abs(ov-tr.overlap), np.max(abs(c@g@c.T-tr.spin_blocks(True)))])
    if probe:
        a = np.random.default_rng(235).normal(size=(3, len(c), len(c)))
        z = (a-a.swapaxes(-1, -2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    pair = [roots[0], roots[2]]
    energies = [ref[0][0], ref[2][0]]
    so, errors = det.soc_test(mf, ref[0][1], ref[2][1], pair, z, energies=energies,
                              solve=partial(spin.state_interaction, davidson=davidson))
    return roots, so, z, np.r_[energy, np.max(targets, axis=0), errors]


def larger(backend='cpu'):
    """A 13-orbital check with a small additional workspace allowance."""
    from benchmarks.fic_nevpt_field import H2O
    mol = gto.M(atom=H2O, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    roots = []
    errors = []
    for ne in ((1, 1), (2, 0)):
        mc = mcscf.CASCI(mf, 2, ne)
        mc.canonicalization = False
        mc.kernel()
        r = fic_mrci(mc, nfrozen=1, conv_tol=1.e-8, max_cycle=160, backend=backend)
        tr = spin.transition(r, r, max_memory=16)
        errors.append(np.max(abs(tr.make_rdm1(True)-r.make_rdm1(True))))
        roots.append(r)
    try:
        roots[0].transition(roots[1], max_memory=16)
    except MemoryError:
        pass
    else:
        raise ArithmeticError('expected the full determinant workspace guard')
    tr = spin.transition(*roots, max_memory=16)
    z = np.random.default_rng(27).normal(size=(3, mol.nao, mol.nao))
    z = (z-z.swapaxes(1, 2))*1.e-4
    so = spin.state_interaction(roots, z, max_memory=16)
    direct = tr.one_body(1j*z, ao_repr=True, spin=True)
    return max(errors), np.max(abs(tr.spin_blocks(True))), abs(direct-so.soc[0, 1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=det.CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--large', action='store_true', help='13-orbital water only')
    args = parser.parse_args()
    if args.large:
        print('density error, max transition, SOC error', *larger('gpu' if args.gpu else 'cpu'))
        raise SystemExit
    for name in args.case or det.CASES:
        inputs = det.references(name, args.fit, rotated=False)
        for method, q in [('mrci', False), ('mrci', True), ('ddci3', False)]:
            roots, so, _, errors = check(inputs, method, 'gpu' if args.gpu else 'cpu',
                                          probe=args.probe, davidson=q)
            print(name, method+('+Q' if q else ''), 'errors', *errors,
                  'max_soc', np.max(abs(so.soc)),
                  'overlap', spin.transition(*roots[:2]).overlap)
