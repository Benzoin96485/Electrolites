"""QD densities against all-electron determinant wavefunctions and ORCA chains."""

import argparse
import json

import numpy as np
from pyscf import fci

from benchmarks import dmrg_density as chain
from benchmarks import qd_nevpt_bloch as native
from benchmarks import qd_nevpt_core as core
from benchmarks.caspt2k_orbitals import reference
from electrolites.mrpt2_multistate import QDNEVPT2

ORDERS = ('reference', 'first', 'expanded', 'full')


def _vectors(pt):
    """Construct independent all-electron columns and the Hermitian mixing angles."""
    mc = pt.mc
    eri = native._integrals(mc)
    zero, one, images = [], [], []
    for j in range(len(mc.ci)):
        r, _ = reference(mc, dict(root=j, nfrozen=0), eri)
        t, *_ = core._column(mc, r, eri, j, pt.nfrozen, pt.contraction,
                             core_orbitals=pt.core_orbitals)
        zero.append(r.c0.ravel())
        one.append(t.ravel())
        images.append(r.full_space().apply_2e(r.h1, r.eri, r.c0).ravel())
    zero, one = np.array(zero), np.array(one)
    b = np.array(images) @ one.T
    h = np.diag(mc.e_tot)+(b+b.T)/2
    e, u = np.linalg.eigh(h)
    if np.min(np.diff(e)) < 1.e-7:
        raise ArithmeticError('the control needs isolated roots')
    u *= np.sign(np.einsum('ij,ij->j', pt.si, u))
    return zero, one, e, u, r.nelec


def _all_orders(zero, one, u, c, ne):
    """Determine coefficients of the quartic density polynomial by interpolation."""
    n = c.shape[1]

    def rdm(v):
        states = np.ascontiguousarray(u.T @ v)
        d = np.array([[fci.direct_spin1.trans_rdm1(a, b, n, ne)
                       for b in states] for a in states])
        return c @ d @ c.T

    gram = one @ one.T
    # Through order two, the vector is Z+tX-t^2 GZ/2. Evaluating its
    # exact density at five points determines all coefficients.
    x = np.arange(-2., 3.)
    vals = np.array([rdm(zero+t*one-.5*t*t*(gram @ zero)) for t in x])
    coeffs = np.linalg.solve(np.vander(x, increasing=True),
                             vals.reshape(5, -1)).reshape(vals.shape)
    # Polar factor of the rectangular coefficient matrix of all roots.
    left, _, right = np.linalg.svd(zero+one, full_matrices=False)
    return dict(reference=vals[2], first=coeffs[:2].sum(axis=0),
                expanded=coeffs[:3].sum(axis=0), full=rdm(left @ right))


def check(name, kind, *, fitted=False, backend='cpu', core_orbitals='state'):
    mc = native.reference(name, native.archived(name), fitted)
    pt = QDNEVPT2(mc, nfrozen=native.CASES[name][3], contraction=kind, backend=backend,
                  core_orbitals=core_orbitals, h_class='store')
    pt.kernel()
    zero, one, e, u, ne = _vectors(pt)
    ref = _all_orders(zero, one, u, mc.mo_coeff, ne)
    gram = one @ one.T
    pos = mc.mol.intor_symmetric('int1e_r', comp=3)
    nuclear = mc.mol.atom_charges() @ mc.mol.atom_coords()
    errors, results = [], {}
    for order, target in ref.items():
        d = results[order] = pt.state_densities(order)
        dip = np.eye(len(e))[:, :, None]*nuclear-np.einsum('ijqp,xpq->ijx', target, pos)
        errors.append([np.max(abs(d.e_tot-e)),
                       np.max(abs(d.gram-gram)) if d.gram is not None else 0.,
                       np.max(abs(d.dm1_ao-target)), np.max(abs(d.dipole()-dip))])
    return pt, results, np.array(errors)


def orca(k, backend='cpu'):
    """SC reference densities on fixed 6-31G hydrogen chain orbitals."""
    row = json.loads(chain.DATA.read_text())['cases'][f'h{k}']
    mc = chain.base.reference(k, full_ci=True, nroots=2)
    pt = QDNEVPT2(mc, contraction='sc', backend=backend, h_class='blocks', h_block_size=1)
    pt.kernel()
    d = pt.state_densities()
    ref = row['qd']
    dip = d.dipole()
    occ = np.array([d.natural_orbitals(i)[0][mc.ncore:mc.ncore+4] for i in range(2)])
    return np.array([
        abs(mc._scf.e_tot-row['scf']), np.max(abs(d.e_tot-ref['energies'])),
        np.max(abs(occ-ref['occupations'])), np.max(abs(dip[[0, 1], [0, 1]]-ref['dipoles'])),
        min(np.max(abs(sign*dip[0, 1]-ref['transition'])) for sign in (-1., 1.)),
    ])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=native.CONTROLS, action='append')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--fixed', action='store_true')
    p.add_argument('--orca', action='store_true')
    args = p.parse_args()
    backend = 'gpu' if args.gpu else 'cpu'
    if args.orca:
        for k in chain.CHAINS:
            print('orca', k, *orca(k, backend))
    else:
        for name in args.case or (core.CASES if args.fixed else native.CONTROLS):
            for kind in ('sc', 'fic'):
                _, out, err = check(name, kind, fitted=args.fit, backend=backend,
                                    core_orbitals='fixed' if args.fixed else 'state')
                print(name, kind, 'errors', *err.max(axis=0),
                      'gram', *out['full'].gram[0], 'dipole', *out['full'].dipole()[0, 1])
