"""Fixed-domain CIM-CC analytic response versus reconverged energies.

    python -m benchmarks.cim_cc_grad --gpu --json /scratch/cim_cc_grad.json

The displaced runs use the ordinary host energy API. The complete-domain
control instead uses standalone PySCF CC calculations on displaced SCFs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto

from benchmarks.cim_grad import WATER, _scf, cases, run
from electrolites.cim import CIM


def canonical():
    """Independent four-center energy and gradient, including frozen core."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = _scf(mol, False)
    r = CIM(mf, 'ccsd', threshold=0., integrals='exact', frozen=1).response()

    def solve(reference):
        solver = cc.CCSD(reference, frozen=1)
        solver.diis, solver.max_cycle = False, 180
        solver.conv_tol, solver.conv_tol_normt = 1e-13, 1e-11
        solver.kernel()
        if not solver.converged:
            raise RuntimeError('unconverged PySCF CC')
        return solver

    xyz = np.random.default_rng(27).normal(size=(mol.natm, 3))
    xyz /= np.linalg.norm(xyz)

    def energy(h):
        m = mol.set_geom_(mol.atom_coords()+h*xyz, unit='bohr', inplace=False)
        return solve(_scf(m, False, mf.make_rdm1())).e_tot

    solver = solve(mf)
    grad = r.gradient()
    derivative = float((xyz*grad).sum())
    steps = [4e-4, 2e-4, 1e-4]
    fd = [(energy(h)-energy(-h))/(2*h) for h in steps]
    return dict(name='water-He', energy=r.result.e_tot, analytic=derivative,
                ccsd_error=r.result.e_tot-solver.e_tot, steps=steps, pyscf_fd=fd,
                pyscf_gradient_difference=float(np.max(abs(grad-solver.nuc_grad_method().kernel()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    data = dict(canonical=canonical(), truncated=[])
    print(json.dumps(data['canonical']), flush=True)
    for name, atom, basis, fitted, kw in cases():
        if name == 'chain' and kw['integrals'] == 'ri':
            kw.update(ao_cut=.42, virtual_threshold=.075)
        row = run(name, atom, basis, fitted, dict(kw, method='ccsd'), gpu=args.gpu)
        data['truncated'].append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(data, indent=2)+'\n')
    if any(r['changes'] for r in data['truncated']):
        raise RuntimeError('discrete selection changed, inspect the affected displacements')


if __name__ == '__main__':
    main()
