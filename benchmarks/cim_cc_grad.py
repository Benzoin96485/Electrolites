"""Fixed-domain CIM-CC analytic response versus reconverged energies.

    python -m benchmarks.cim_cc_grad --gpu --json /scratch/cim_cc_grad.json
    python -m benchmarks.cim_cc_grad --gpu --unrestricted --json /scratch/ucim_cc_grad.json
    python -m benchmarks.cim_cc_grad --gpu --triples --json /scratch/cim_triples_grad.json
    python -m benchmarks.cim_cc_grad --gpu --triples --unrestricted --json /scratch/ucim_triples_grad.json
    python -m benchmarks.cim_cc_grad --cphf --json /scratch/cim_cc_cphf.json
    python -m benchmarks.cim_cc_grad --native --json /scratch/cim_cc_native.json

The displaced runs use the ordinary host energy API. The complete-domain
control instead uses standalone PySCF CC calculations on displaced SCFs.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyscf import cc, gto

from benchmarks.cim_grad import RADICAL, WATER, _scf, cases, run, u_cases
from electrolites.cim import CIM
from electrolites.ucim import UCIM


def _cphf(solver, grad):
    """Change only the external (U)CPHF linear solve on this small system."""
    import pyscf
    from pyscf import lib
    default = lib.krylov
    rows = []
    solver.solve_lambda()
    if not solver.converged_lambda:
        raise RuntimeError('unconverged PySCF CC Lambda')

    def krylov(aop, b, **kw):
        if cutoff == 'dense':
            matrix = np.eye(b.size)+np.column_stack([aop(x[None]).ravel() for x in np.eye(b.size)])
            x = np.linalg.solve(matrix, b.ravel()).reshape(b.shape)
        else:
            if cutoff is not None:
                kw.update(lindep=cutoff, tol=1e-12)
            x = default(aop, b, **kw)
        row['residual'] = float(abs(x+aop(x)-b).max())
        return x

    for cutoff in (None, 1e-17, 1e-22, 'dense'):
        row = dict(lindep=cutoff)
        with patch.object(lib, 'krylov', krylov):
            g = solver.nuc_grad_method().kernel()
        row['gradient_difference'] = float(abs(g-grad).max())
        rows.append(row)
    return dict(pyscf=pyscf.__version__, cphf=rows)


def native():
    """Use two separately converged determinants, no host-to-GPU conversion."""
    from gpu4pyscf import scf
    for name, atom, cls, spin in (('water-He', WATER, CIM, 0), ('NH2-He', RADICAL, UCIM, 1)):
        mol = gto.M(atom=atom, basis='6-31g', spin=spin, verbose=0)
        mf = _scf(mol, False)
        device = (scf.UHF(mol) if spin else scf.RHF(mol))
        device.run(conv_tol=1e-11, conv_tol_grad=4e-8, max_cycle=160)
        if not device.converged:
            raise RuntimeError('unconverged GPU SCF')
        for method in ('ccsd', 'ccsd(t)'):
            for integrals in ('ri', 'exact'):
                kw = dict(distance=1.95, virtual_threshold=.03, distant='dipole', integrals=integrals)
                if spin:
                    kw['dipole_min_distance'] = .55
                a, b = cls(mf, method, **kw).response(), cls(device, method, **kw).response()
                if (a.diagnostics['virtual_ranks'] != b.diagnostics['virtual_ranks']
                        or b.diagnostics['backend'] != 'cupy'):
                    raise RuntimeError('mismatched GPU graph or backend')
                yield dict(system=name, method=b.result.method, model=kw,
                           scf_residual=b.diagnostics['scf_residual'],
                           energy_difference=b.result.e_tot-a.result.e_tot,
                           gradient=float(abs(a.gradient()-b.gradient()).max()),
                           density=float(abs(a.make_rdm1()-b.make_rdm1()).max()))


def canonical(unrestricted=False, cphf=False, triples=False):
    """Independent four-center energy and gradient, including frozen core."""
    cls = UCIM if unrestricted else CIM
    mol = gto.M(atom=RADICAL if unrestricted else WATER, basis='6-31g',
                spin=int(unrestricted), verbose=0)
    mf = _scf(mol, False)
    method = 'ccsd(t)' if triples else 'ccsd'
    r = cls(mf, method, threshold=0., integrals='exact', frozen=1).response()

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
        solver = solve(_scf(m, False, mf.make_rdm1()))
        return solver.e_tot+(solver.ccsd_t() if triples else 0.)

    solver = solve(mf)
    grad = r.gradient()
    if cphf:
        return _cphf(solver, grad)
    derivative = float((xyz*grad).sum())
    steps = [4e-4, 2e-4, 1e-4]
    fd = [(energy(h)-energy(-h))/(2*h) for h in steps]
    if triples:
        t = solver.ccsd_t()
        return dict(name='NH2-He' if unrestricted else 'water-He', energy=r.result.e_tot,
                    analytic=derivative, steps=steps, pyscf_fd=fd,
                    ccsd_t_error=r.result.e_tot-(solver.e_tot+t), t_error=r.result.parts['t']-t)
    return dict(name='NH2-He' if unrestricted else 'water-He', energy=r.result.e_tot, analytic=derivative,
                ccsd_error=r.result.e_tot-solver.e_tot, steps=steps, pyscf_fd=fd,
                pyscf_gradient_difference=float(np.max(abs(grad-solver.nuc_grad_method().kernel()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--unrestricted', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cphf', action='store_true')
    mode.add_argument('--native', action='store_true')
    mode.add_argument('--triples', action='store_true')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.cphf or args.native:
        data = list(native()) if args.native else dict(rhf=canonical(cphf=True), uhf=canonical(True, cphf=True))
        print(json.dumps(data), flush=True)
        if args.json:
            args.json.write_text(json.dumps(data, indent=2)+'\n')
        return
    data = dict(canonical=canonical(args.unrestricted, triples=args.triples), truncated=[])
    print(json.dumps(data['canonical']), flush=True)
    for name, atom, basis, fitted, kw, *spin in u_cases() if args.unrestricted else cases():
        if name == 'chain' and kw['integrals'] == 'ri':
            kw.update(ao_cut=.42, virtual_threshold=.075)
        method = ('uccsd' if spin else 'ccsd')+('(t)' if args.triples else '')
        row = run(name, atom, basis, fitted, dict(kw, method=method), *spin, gpu=args.gpu)
        data['truncated'].append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(data, indent=2)+'\n')
    if any(r['changes'] for r in data['truncated']):
        raise RuntimeError('discrete selection changed, inspect the affected displacements')


if __name__ == '__main__':
    main()
