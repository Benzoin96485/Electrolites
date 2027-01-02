"""Repeat local fragment energies with fixed discrete selections at each displacement."""
import argparse
import json

import numpy as np
from pyscf import scf

from benchmarks import dlpno_fragment_field as field
from benchmarks import dlpno_fragment_gradient as rhf
from benchmarks import dlpno_fragment_triples as triples
from electrolites import dlpno_field


def selection(parent):
    s = field.solver(parent)
    signature = rhf.topology(s)
    maps = s.local_integrals.maps
    for name, atoms in maps.atoms.items():
        signature['atoms_'+name] = tuple(map(tuple, atoms))
    return signature


def check(case, level, *, driver='local_cpu', cut=.025, step=1.e-5, ri_backend='cpu'):
    """Check one nuclear slope, an off-diagonal AO slope and its (0, 1) pair part."""
    if not (np.isfinite(cut) and cut >= 0 and np.isfinite(step) and step > 0):
        raise ValueError('Require finite nonnegative cutoff and positive step')
    order = level if level.startswith('t') else None
    mol, options = (triples if order else rhf).problem(case)
    options.update(lmo_cut=cut, pao_cut=cut, ri_backend=ri_backend)
    targets = [('total', None), ('pairs', (0, 1))]

    def solve(molecule, previous=None, potential=None):
        mf = scf.RHF(molecule)
        if potential is not None:
            h = mf.get_hcore()+potential
            mf.get_hcore = lambda *args: h
        mf.set(conv_tol=2.e-14, conv_tol_grad=1.e-10, max_cycle=240)
        mf.kernel(dm0=None if previous is None else previous.mf.make_rdm1())
        return rhf.from_scf(mf, options, reference=previous, driver=driver,
                            ccsd=level != 'mp2', triples=order)

    parent = solve(mol)
    s = field.solver(parent)
    signature = selection(parent)
    dropped = {name: sum(mol.natm-len(a) for a in atoms)
               for name, atoms in s.local_integrals.maps.atoms.items()}
    result = dict(case=case, level=level, driver=driver, dropped=dropped,
                  energy=parent.e['tot'], cut=cut, step=step)
    dr = triples.direction(mol)
    v, _, _ = field.perturbation(mol, 'ao')
    adjoint = parent.nuc_grad_method().kernel()
    ao = [dlpno_field.kernel(parent, pair=p).contract(v) for _, p in targets]
    for mode, analytic in [('geometry', [np.sum(adjoint*dr)]), ('ao', ao)]:
        rows = []
        for sign in (1, -1):
            t = sign*step
            if mode == 'geometry':
                displaced = mol.copy().set_geom_(mol.atom_coords()+t*dr, unit='Bohr')
                trial = solve(displaced, s)
            else:
                trial = solve(mol, s, t*v)
            changed = [k for k, value in selection(trial).items() if signature[k] != value]
            if changed:
                raise RuntimeError(f'{mode} step {t} changed {changed}')
            rows.append(field.energies(trial, targets)[:len(analytic)])
        fd = (rows[0]-rows[1])/(2*step)
        result[mode] = dict(analytic=analytic, finite=fd.tolist(), error=abs(fd-analytic).tolist())
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case')
    p.add_argument('level', choices=('mp2', 'ccsd', 't0', 't1'))
    p.add_argument('--driver', choices=('local_cpu', 'local_gpu'), default='local_cpu')
    p.add_argument('--ri-backend', choices=('cpu', 'gpu'), default='cpu')
    p.add_argument('--cut', type=float, default=.025)
    p.add_argument('--step', type=float, default=1.e-5)
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
