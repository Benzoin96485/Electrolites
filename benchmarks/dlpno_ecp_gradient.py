"""Check scalar effective cores in DLPNO gradients and response checkpoints."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import gto

from benchmarks.dlpno_gradient_check import STRESS, topology, tracked_driver
from benchmarks.mp2_ecp_nuclear import molecule, reference, AUX
from electrolites.dlpno.local import LocalDLPNO, LocalGradients
from electrolites.dlpno.reference_cpu import CPUDLPNO, stationary_boys, boys_curvature, orbitals


def system(name):
    if name == 'sih2':
        return gto.M(atom='Si .05 .04 .1; H .05 1.14 .96; H .11 -1.11 .91',
                     basis={'Si': 'lanl2dz', 'H': 'sto-3g'}, ecp={'Si': 'lanl2dz'}, verbose=0)
    return molecule(name)


def solve(mf, triples, local=False, lmo=None, *, fragments=None, minimum=True):
    cls = tracked_driver(LocalDLPNO if local else CPUDLPNO)
    if lmo is None and not local and minimum:
        lmo = orbitals(mf.mol, mf.get_ovlp(), mf.get_fock(), mf.mo_coeff, mf.mol.nelectron//2,
                       0, mf=mf, ensure_minimum=True).C_lmo
    d = cls(mf, triples=triples, c_lmo=lmo, auxbasis=AUX, frozen_core=False, verbose=0,
            fragments=fragments, **STRESS, E_CONVERGENCE=1.e-11,
            R_CONVERGENCE=1.e-10, MAXITER=150, T_CUT_ITER=0.)
    d.kernel()
    return d


def project(mf, old):
    c = mf.mo_coeff[:, mf.mo_occ > 0]
    u, _, vt = np.linalg.svd(c.T @ mf.get_ovlp() @ old)
    return stationary_boys(mf.mol, c @ (u @ vt))


def check(name, fit, triples, *, step=.001, direct=False, gpu=False, fragments=None):
    mol = system(name)
    mf = reference(mol, fit)
    d = solve(mf, triples, fragments=fragments)
    initial = d.orb.C_lmo.copy()
    v = np.random.default_rng(31).normal(size=(mol.natm, 3))*.25

    def value(t):
        m = mol.copy().set_geom_(mol.atom_coords()+t*v, unit='bohr')
        x = reference(m, fit, dm=mf.make_rdm1())
        s = solve(x, triples, lmo=project(x, initial), fragments=fragments)
        if topology(d, True) != topology(s, True):
            left, right = topology(d, True), topology(s, True)
            diff = [key for key, value in left.items() if value != right[key]]
            raise ValueError(f'changed local spaces {diff} at {t}')
        return np.array([x.e_tot, s.e['ccsd'], s.e.get('t', 0.)])

    p, m, q, r = [value(step*k) for k in (1, -1, 2, -2)]
    deriv = (8*(p-m)-q+r)/(12*step)
    print(name, fit, triples, 'slope', deriv, 'E(T)', d.e.get('t', 0.), flush=True)
    local = (solve(mf, triples, local=True, lmo=initial) if fragments is None
             else solve(mf, triples, lmo=initial, fragments=fragments))
    dense = d.nuc_grad_method(method='adjoint')
    g = dense.kernel()
    errors = dict(energy=abs(d.e['tot']-local.e['tot']),
                  slope=abs(np.sum(g*v)-sum(deriv)), translation=abs(g.sum(axis=0)).max())
    if direct:
        errors['direct'] = np.max(abs(d.nuc_grad_method(method='direct').kernel()-g))
    opts = dict(backend='cupy', ri_backend='gpu', response_backend='gpu') if gpu else {}
    with TemporaryDirectory() as folder:
        path = Path(folder)/'response.npz'
        method = local.nuc_grad_method(method='adjoint', response_checkpoint=path, **opts)
        z = method.kernel()
        manifest = json.loads(Path(str(path)+'.json').read_text())
        other = LocalGradients.from_response_checkpoint(path, response_backend='cpu',
                                                        expected_sha256=manifest['sha256'])
        restart = other.kernel()
        assert other.base.mol.atom_nelec_core(0) == mol.atom_nelec_core(0)
        errors['adjoint'] = abs(g-z).max()
        errors['restart'] = abs(restart-z).max()
    errors = {key: float(error) for key, error in errors.items()}
    print(name, fit, triples, 'gpu', gpu, 'errors', errors, flush=True)
    return errors


def reference_control():
    """Raw and corrected device reference gradients and signed linear actions."""
    from types import SimpleNamespace
    from electrolites._population import host
    from electrolites.dlpno.gpu_response import GPUReferenceBackend
    from electrolites.dlpno.orbital_adjoint import _jk_quadratic_force

    for name in ['water', 'mgh2', 'teh2']:
        mol = (system(name) if name != 'water' else
               gto.M(atom='O 0 0 0; H 0 .8 .62; H .07 -.82 .6', basis='sto-3g', verbose=0))
        for fit in (None, 'J', 'JK'):
            mf = reference(mol, fit)
            gpu = GPUReferenceBackend(SimpleNamespace(mf=mf))
            grad = mf.nuc_grad_method()
            expected = grad.kernel()
            raw = gpu.mf.nuc_grad_method().kernel()
            error = abs(gpu.hf_gradient()-expected).max()
            signed = np.random.default_rng(2027).normal(size=(mol.nao, mol.nao))
            rows = []
            for dm in [mf.make_rdm1(), (signed+signed.T)*.5]:
                j = abs(mf.get_veff(mol, dm)-gpu.potential(dm)).max()
                force = abs(_jk_quadratic_force(grad, dm)-gpu.quadratic_force(dm)).max()
                rows.append((j, force))
            print(name, fit, 'raw, matched', abs(host(raw)-expected).max(), error,
                  'potential, force', np.max(rows, axis=0), flush=True)


def branch():
    """Compare dense and local default stationary solutions and common orbitals."""
    mf = reference(system('teh2'))
    base = solve(mf, None, minimum=False)
    for method in (base, solve(mf, None, local=True), solve(mf, None, local=True, lmo=base.orb.C_lmo)):
        print(type(method).__mro__[1].__name__, boys_curvature(mf.mol, method.orb.C_lmo)[0],
              method.e['tot'], method.nuc_grad_method(method='adjoint').kernel()[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--step', type=float)
    parser.add_argument('--direct', action='store_true')
    parser.add_argument('--branch', action='store_true')
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--systems', nargs='+', default=['mgh2', 'sih2', 'teh2'])
    args = parser.parse_args()
    if args.reference:
        reference_control()
    elif args.branch:
        branch()
    else:
        for name in args.systems:
            for fit, triples in [(None, None), ('J', 't0'), ('JK', 't1')]:
                h = .00005 if name == 'teh2' and fit == 'JK' else .001
                check(name, fit, triples, gpu=args.gpu, direct=args.direct, step=args.step or h)
