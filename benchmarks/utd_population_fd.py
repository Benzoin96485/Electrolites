"""Differentiate UHF and UKS excited-state energies in local one-electron fields."""
import argparse
import json

import numpy as np
from pyscf import dft, scf

from benchmarks.triplet_grad import _polish
from benchmarks.utd_population import DATA, dense, molecule
from electrolites import excited_population as ep


def _solve(mol, xc, tda, frozen, level, field=0):
    mf = scf.UHF(mol) if xc == 'uhf' else dft.UKS(mol, xc=xc)
    h = mf.get_hcore()+field
    mf.get_hcore = lambda *args: h
    if xc != 'uhf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0
        if h.ndim == 3:
            # PySCF UKS normally sums the spin densities before tracing h.
            def energy_elec(dm=None, h1e=None, vhf=None):
                if dm is None:
                    dm = mf.make_rdm1()
                if vhf is None:
                    vhf = mf.get_veff(mol, dm)
                e2 = vhf.ecoul+vhf.exc
                return np.sum(h*dm)+e2, e2
            mf.energy_elec = energy_elec
    mf.set(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=180).kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    _polish(mf, tol=2e-12)
    return dense(mf, tda, frozen)


def check(mol, xc, tda, frozen=None, *, state=1, level=0, spin_method='lowdin',
          steps=(4e-4, 2e-4)):
    """Trace a common Mulliken field and opposite spin fields on the first atom."""
    td = _solve(mol, xc, tda, frozen, level)
    pop = ep.analyze(td, state, relaxed=True)
    mf = td._scf
    s = mf.get_ovlp()
    p = np.diag(np.arange(mol.nao) < mol.aoslice_by_atom()[0, 3]).astype(float)
    mulliken = (s@p+p@s)/2
    spin = mulliken
    if spin_method == 'lowdin':
        e, c = np.linalg.eigh(s)
        root = (c*np.sqrt(e)) @ c.T
        spin = root@p@root
    elif spin_method != 'mulliken':
        raise ValueError('expected an AO partition')
    fields = [('electrons', mulliken, mol.atom_charge(0)-pop['mulliken']['charges'][0]),
              ('spin', np.array([1., -1.])[:, None, None]*spin, pop[spin_method]['spin'][0])]

    def transition(root):
        t = ep.densities(root, state)['transition']
        return t/np.sqrt(np.sum(t*(s@t@s)))

    metric = s@transition(td)@s
    results = []
    for observable, field, value in fields:
        for step in steps:
            energies, overlaps = [], []
            for sign in (-1, 1):
                trial = _solve(mol, xc, tda, frozen, level, step*sign*field)
                overlap = float(abs(np.sum(metric*transition(trial))))
                if overlap < .99:
                    raise ValueError(f'root changed, overlap {overlap}')
                overlaps.append(overlap)
                energies.append(trial._scf.e_tot+trial.e[state-1])
            derivative = (energies[1]-energies[0])/(2*step)
            results.append(dict(observable=observable, analytic=float(value), step=step,
                                fd=float(derivative), error=float(abs(derivative-value)),
                                min_overlap=min(overlaps)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['ch2-tpss-tda', 'ch2-tpss-rpa'])
    parser.add_argument('--steps', type=float, nargs='+', default=[2e-5, 1e-5, 5e-6])
    args = parser.parse_args()
    with np.load(DATA) as data:
        ref = json.loads(str(data['cases']))[args.name]
    checks = check(molecule(ref['input']), 'tpss', args.name.endswith('-tda'),
                   state=ref['state'], level=4, spin_method='mulliken', steps=args.steps)
    print('RESULT', json.dumps(checks, allow_nan=False))
